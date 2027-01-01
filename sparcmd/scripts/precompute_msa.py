"""Batch-precompute MSAs for protein chains that miss the local PDB MSA index.

SPARC-MD's MSA featurizer never searches: a chain whose sequence is not in
``seq_to_pdb_index.json`` only gets an MSA from ``msa_cache_path``
(``<cache>/<pdb_id>_<md5(seq)[:16]>/0/{non_pairing,pairing}.a3m``). This script
builds the same datasets as the embedding dump, collects every protein sequence
with neither a local MSA nor a cache entry, submits them to the MMseqs2 server
(``MMSEQS_SERVICE_HOST_URL``) in batches, one queue wait per batch, and copies
each result into every system's cache dir, so the dump that follows finds a warm
cache. Failed searches are not cached, so a re-run retries them.

"""

import os
import shutil
import tempfile
from collections import defaultdict
from os.path import exists as opexists, join as opjoin

BATCH_SIZE = int(os.environ.get("MSA_BATCH_SIZE", "64"))


def has_local_msa(mgr, sequence: str, pdb_id: str, p_dbs, np_dbs) -> bool:
    """Mirror MSASourceManager.fetch_msas' protein lookup, checking that the
    a3m files exist instead of reading them."""
    for p_db, np_db, path, method, m_key in zip(p_dbs, np_dbs, mgr.raw_paths, mgr.methods, mgr.mappings):
        key = sequence if method == "sequence" else str(pdb_id)
        mapping = mgr.mappings[m_key]
        if key not in mapping:
            continue
        names = [f"{p_db}.a3m"] if p_db else []
        names += [f"{db}.a3m" for db in np_db.split("-")] if np_db else []
        if any(opexists(opjoin(path, str(mapping[key]), name)) for name in names):
            return True
    return False


def collect_missing(datasets) -> dict[str, set[str]]:
    """Map each protein sequence that has neither a local MSA nor a cache entry
    to the cache dirs (one per system) that need it."""
    missing = defaultdict(set)
    for ds in datasets:
        featurizer = ds.msa_featurizer
        mgr = featurizer.prot_mgr
        if not mgr.msa_cache_path:
            raise ValueError(f"[{ds.name}] msa_cache_path is not set")
        n_chains, n_local, n_cached = 0, 0, 0
        for traj_name in ds.traj_name_list:
            bio = ds._get_bioassembly(traj_name)["bioassembly_dict"]
            for eid, seq in bio["sequences"].items():
                if bio["entity_poly_type"].get(eid) != "polypeptide(L)":
                    continue
                n_chains += 1
                if has_local_msa(mgr, seq, traj_name, featurizer.prot_p_dbs, featurizer.prot_np_dbs):
                    n_local += 1
                    continue
                cache_dir = mgr.cache_dir(seq, traj_name)
                if opexists(opjoin(cache_dir, "non_pairing.a3m")):
                    n_cached += 1
                    continue
                missing[seq].add(cache_dir)
        print(
            f"[precompute_msa] {ds.name}: {len(ds.traj_name_list)} systems, {n_chains} protein entities | "
            f"local MSA {n_local} | already cached {n_cached} | missing {n_chains - n_local - n_cached}"
        )
    return missing


def submit_and_fanout(missing: dict[str, set[str]]) -> None:
    """Search the missing sequences in batches and copy each result into every cache dir that needs it."""
    from protenix.web_service.colab_request_parser import RequestParser

    sequences = sorted(missing)
    n_failed = 0
    print(f"[precompute_msa] {len(sequences)} unique sequences to search, batches of {BATCH_SIZE}")
    with tempfile.TemporaryDirectory(prefix="msa_precompute_") as scratch:
        for start in range(0, len(sequences), BATCH_SIZE):
            batch = sequences[start : start + BATCH_SIZE]
            batch_dir = opjoin(scratch, f"batch_{start}")
            os.makedirs(batch_dir)
            print(f"[precompute_msa] searching {start}-{start + len(batch)} of {len(sequences)}")
            RequestParser.msa_search(
                seqs_pending_msa=batch,
                tmp_fasta_fpath=opjoin(batch_dir, "query.fasta"),
                msa_res_dir=batch_dir,
                mode="protenix",
            )
            RequestParser.msa_postprocess(seqs_pending_msa=batch, msa_res_dir=batch_dir)
            for i, seq in enumerate(batch):
                # msa_postprocess writes a query-only placeholder when the search
                # failed; skip those so the cache does not hide the failure.
                if not opexists(opjoin(batch_dir, f"{i}.a3m")):
                    n_failed += 1
                    continue
                for dst in missing[seq]:
                    os.makedirs(dst, exist_ok=True)
                    for fname in ("non_pairing.a3m", "pairing.a3m"):
                        shutil.copy2(opjoin(batch_dir, str(i), fname), opjoin(dst, fname))
    print(f"[precompute_msa] done: {len(sequences) - n_failed} searched, {n_failed} failed (re-run to retry)")
