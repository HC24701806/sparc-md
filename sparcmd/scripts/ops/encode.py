"""Restartable single-GPU embedding preparation using this fork's data/model code.

Runs the same ten-cycle BF16 trunk used by prepare_data.sh. Records every
requested system, requires MSA coverage, and commits only validated tensors.
"""
import argparse
from collections.abc import Mapping
from copy import deepcopy
import csv
from contextlib import ExitStack
import fcntl
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import time
import traceback

import torch

from configs.configs_base import configs as base_configs
from configs.configs_data import data_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.pipeline.dataset import get_datasets
from protenix.model.protenix import Protenix, update_input_feature_dict
from protenix.utils.torch_utils import to_device
from protenix.utils.seed import seed_everything
from scripts.precompute_msa import collect_missing, submit_and_fanout
from work_queue import WorkQueue
from encode_parallel import atlas_root

ROOT = Path(os.environ["ROOT"])
CHECKPOINT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"


def update(d, u):
    for key, value in u.items():
        if isinstance(value, Mapping) and key in d and isinstance(d[key], Mapping):
            update(d[key], value)
        else:
            d[key] = value


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def valid_embedding(path):
    emb = torch.load(path, map_location="cpu", weights_only=True)
    n = len(emb["token_index"])
    if n == 0 or emb["s_inputs"].shape[0] != n or emb["s"].shape[0] != n:
        raise ValueError(f"Inconsistent embedding token counts in {path}")
    if emb["z"].shape != (n, n, 256):
        raise ValueError(f"Invalid pair embedding shape in {path}")
    if not all(torch.isfinite(emb[k]).all() for k in ("s_inputs", "s", "z")):
        raise ValueError(f"Non-finite tensor in {path}")
    return n


def load_model(cfg, report_path):
    seed_everything(seed=42, deterministic=True)
    model = Protenix(cfg).eval()
    checkpoint = torch.load(ROOT / "protenix-v2.pt", map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    target = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
    missing = [k for k in target if k not in compatible]
    trunk_missing = [k for k in missing if not k.startswith("diffusion_module.")]
    atomic_json(report_path, {"checkpoint_sha256": CHECKPOINT_SHA, "matched": len(compatible), "missing": missing, "trunk_missing": trunk_missing, "torch": torch.__version__, "cuda": torch.version.cuda, "deterministic": True})
    if trunk_missing:
        raise RuntimeError(f"Checkpoint does not cover the full trunk: {trunk_missing[:20]}")
    model.load_state_dict(compatible, strict=False)
    del checkpoint, state, compatible
    return model.to("cuda")


def search_msas(missing):
    # The upstream service client can poll forever. A stalled batch must not
    # prevent the remaining systems from being processed overnight.
    def expired(signum, frame):
        raise TimeoutError("MSA batch exceeded 45 minutes")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(45 * 60)
    try:
        submit_and_fanout(missing)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def main():
    with ExitStack() as resources:
        run_encoder(resources)


def run_encoder(resources):
    def stop(signum, frame):
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("atlas",))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-systems", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--memory-fraction", type=float, default=0)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--async-msa", action="store_true")
    args = parser.parse_args()
    if args.queue and (not args.work_dir or not args.control):
        parser.error("Queue workers require --work-dir and --control")
    if args.async_msa and not args.queue:
        parser.error("Asynchronous MSA searches require a work queue")
    if args.systems and not args.smoke:
        parser.error("--systems is only for isolated smoke validation")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source = args.source
    data_root = atlas_root(ROOT)
    work = args.work_dir or ROOT / "state" / (source + ("_smoke" if args.smoke else "_encode"))
    work.mkdir(parents=True, exist_ok=True)
    lock = resources.enter_context((work / "encode.lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (work / "complete").unlink(missing_ok=True)
    out_dir = args.output_dir or ((work / "embeddings") if args.smoke else data_root / "embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)
    msa_dir = (work / "msa") if args.smoke else data_root / "msa"
    rows = {}
    splits = {}
    for split in ("train", "eval", "test"):
        with (data_root / f"atlas_{split}.csv").open() as f:
            entries = list(csv.DictReader(f))
        rows.update({row["name"]: row for row in entries})
        splits[split] = [row["name"] for row in entries]
    expected = sorted(set().union(*map(set, splits.values())))
    expected.sort(key=lambda name: (len(rows[name]["seqres"]), name))
    if args.systems:
        unknown = set(args.systems) - set(expected)
        if unknown:
            raise ValueError(f"Unknown systems: {unknown}")
        expected = [name for name in expected if name in args.systems]
    if args.smoke or args.available_only:
        expected = [name for name in expected if (data_root / "downloads/ATLAS" / name / "protein/.complete").exists()]
    if args.limit:
        expected = expected[:args.limit]
    if args.manifest:
        requested = json.loads(args.manifest.read_text())
        if len(requested) != len(set(requested)) or set(requested) - set(expected):
            raise ValueError("Manifest must contain unique, known system names")
        expected = requested
    if not expected:
        raise RuntimeError("No requested systems available")
    if args.memory_fraction:
        if not 0 < args.memory_fraction <= 1:
            parser.error("--memory-fraction must be in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)

    config = deepcopy({**base_configs, "data": data_configs})
    update(config, deepcopy(model_configs["protenix-v2"]))
    cfg = parse_configs(config, arg_str="--model_name protenix-v2 --dump_embeddings true --dtype bf16 --train_crop_size 4096 --eval_crop_size 4096 --use_wandb false --model.N_cycle 10", fill_required_with_null=True)
    dataset_name = "atlas-train"
    with cfg.unlocked():
        cfg.triangle_attention = os.environ.get("TRIANGLE_ATTENTION", "cuequivariance")
        cfg.triangle_multiplicative = os.environ.get("TRIANGLE_MULTIPLICATIVE", "cuequivariance")
        cfg.data.train_sets = []
        cfg.data.train_sampler.train_sample_weights = []
        cfg.data.test_sets = [dataset_name]
        cfg.data[dataset_name].msa_cache_path = str(msa_dir)
        cfg.data[dataset_name].base_info.embeddings_dir = str(out_dir)
        cfg.data[dataset_name].base_info.random_sample_if_failed = False
        cfg.data[dataset_name].cropping_configs.crop_size = -1
        if args.smoke:
            cfg.data.msa.prot_seq_or_filename_to_msadir_jsons = []
            cfg.data.msa.prot_msadir_raw_paths = []
            cfg.data.msa.prot_indexing_methods = []
            cfg.data.msa.prot_pairing_dbs = []
            cfg.data.msa.prot_non_pairing_dbs = []

    model = load_model(cfg, work / "checkpoint_compatibility.json")
    atomic_json(work / "config.json", cfg.to_dict())
    results = {}
    if (work / "report.json").exists():
        results = json.loads((work / "report.json").read_text()).get("systems", {})
    pending = []
    queue = WorkQueue(args.queue) if args.queue else None
    owner = work.name
    if queue:
        resources.callback(queue.close)
        expected = []
    for name in expected:
        path = out_dir / f"{name}.pt"
        if path.exists():
            try:
                n = valid_embedding(path)
                results[name] = {**results.get(name, {}), "status": "ready", "tokens": n}
                continue
            except Exception:
                quarantine = work / "corrupt"
                quarantine.mkdir(exist_ok=True)
                path.rename(quarantine / f"{name}.{int(time.time())}.pt")
        results[name] = {"status": "pending"}
        pending.append(name)

    published = {}
    phase = "ready"
    def report():
        counts = {}
        for name in expected:
            status = results.get(name, {}).get("status", "pending")
            counts[status] = counts.get(status, 0) + 1
        if queue:
            for name, result in results.items():
                if result["status"] in {"ready", "failed", "excluded"} and published.get(name) != result:
                    queue.finish(owner, name, result)
                    published[name] = dict(result)
        atomic_json(work / "report.json", {"source": source, "expected": len(expected), "counts": counts, "updated": time.time(), "checkpoint_sha256": CHECKPOINT_SHA, "phase": phase, "gpu_reserved_bytes": torch.cuda.memory_reserved(), "gpu_allocated_bytes": torch.cuda.memory_allocated(), "systems": results})

    def budget():
        nonlocal phase
        if not queue:
            return
        previous_phase = phase
        while True:
            control = json.loads(args.control.read_text())
            if control.get("stop") or (work / "retire").exists():
                raise SystemExit(0)
            if not control.get("pause"):
                break
            torch.cuda.empty_cache()
            phase = "memory_wait"
            report()
            time.sleep(1)
        phase = previous_phase
        fraction = control["memory_fraction"]
        if fraction < torch.cuda.get_per_process_memory_fraction() * 0.98:
            torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(fraction)

    retries = {}
    def batches():
        nonlocal phase, retries
        if not queue:
            for start in range(0, len(pending), args.batch_systems):
                yield pending[start:start + args.batch_systems]
            return
        while True:
            budget()
            retries = queue.claim(owner, args.batch_systems)
            if not retries:
                phase = "idle"
                report()
                time.sleep(2)
                continue
            batch = []
            for name in retries:
                if name not in expected:
                    expected.append(name)
                path = out_dir / f"{name}.pt"
                if path.exists():
                    try:
                        results[name] = {"status": "ready", "tokens": valid_embedding(path)}
                        continue
                    except Exception:
                        quarantine = work / "corrupt"
                        quarantine.mkdir(exist_ok=True)
                        path.rename(quarantine / f"{name}.{int(time.time())}.pt")
                results[name] = {"status": "pending"}
                batch.append(name)
            phase = "preparing"
            report()
            if batch:
                yield batch

    report()
    for batch in batches():
        index = work / "batch.csv"
        with index.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[batch[0]]), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows[name] for name in batch)
        with cfg.unlocked():
            cfg.data[dataset_name].base_info.indices_fpath = str(index)
            cfg.data[dataset_name].base_info.pdb_list = ""
        try:
            _, datasets = get_datasets(cfg, error_dir=str(work / "errors"))
            ds = datasets[dataset_name]
            missing = collect_missing([ds])
            remaining = missing
            missing_cache_dirs = set().union(*remaining.values()) if remaining else set()
            trajectories = {}
            for traj in ds.traj_name_list:
                trajectories.setdefault(ds._get_system_name(traj), traj)
            needs_msa = set()
            for name in batch:
                if name in trajectories:
                    traj = trajectories[name]
                    bio = ds._get_bioassembly(traj)["bioassembly_dict"]
                    if any(ds.msa_featurizer.prot_mgr.cache_dir(seq, traj) in missing_cache_dirs for eid, seq in bio["sequences"].items() if bio["entity_poly_type"].get(eid) == "polypeptide(L)"):
                        needs_msa.add(name)
            # Finish ready inputs before a remote search can block this worker.
            batch.sort(key=lambda name: name in needs_msa)
            msa_searched = False
        except Exception:
            error = traceback.format_exc()
            logging.error("Batch failed: %s", error)
            for name in batch:
                results[name] = {"status": "failed", "error": error}
            report()
            continue
        for name in batch:
            budget()
            if name in needs_msa and args.async_msa:
                traj = trajectories[name]
                bio = ds._get_bioassembly(traj)["bioassembly_dict"]
                requirements = {}
                for eid, seq in bio["sequences"].items():
                    if bio["entity_poly_type"].get(eid) != "polypeptide(L)":
                        continue
                    dst = ds.msa_featurizer.prot_mgr.cache_dir(seq, traj)
                    if dst in missing_cache_dirs:
                        requirements.setdefault(seq, set()).add(dst)
                queue.defer_msa(owner, name, requirements)
                results[name] = {"status": "waiting_msa"}
                report()
                continue
            if name in needs_msa and not msa_searched:
                phase = "msa_search"
                report()
                try:
                    search_msas(missing)
                except Exception:
                    logging.exception("MSA search failed; incomplete systems will be reported")
                remaining = collect_missing([ds])
                missing_cache_dirs = set().union(*remaining.values()) if remaining else set()
                msa_searched = True
            if name not in trajectories:
                results[name] = {"status": "excluded" if name == "16pk_A" else "failed", "error": "No trajectory resolved by the repository data loader"}
                report()
                continue
            traj = trajectories[name]
            features = data = emb = s_inputs = s = z = None
            phase = "encoding"
            report()
            chunk_size = 32 if retries.get(name, 0) >= 2 else None
            oom = False
            try:
                bio = ds._get_bioassembly(traj)["bioassembly_dict"]
                if any(ds.msa_featurizer.prot_mgr.cache_dir(seq, traj) in missing_cache_dirs for eid, seq in bio["sequences"].items() if bio["entity_poly_type"].get(eid) == "polypeptide(L)"):
                    raise RuntimeError("MSA search incomplete; embedding deferred")
                if shutil.disk_usage(out_dir).free < int(os.environ.get("ENCODE_RESERVE_GIB", "150")) * 2**30:
                    raise OSError("Disk reserve reached; refusing additional embeddings")
                seed_everything(seed=42, deterministic=True)
                before = time.monotonic()
                started = time.time()
                data = ds.process_one(ds._traj_to_rowidx[traj])
                feature_seconds = time.monotonic() - before
                features = to_device(data["input_feature_dict"], "cuda")
                features = model.relative_position_encoding.generate_relp(features)
                features = update_input_feature_dict(features)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                gpu_start = time.monotonic()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    s_inputs, s, z = model.get_pairformer_output(features, N_cycle=10, inplace_safe=True, chunk_size=chunk_size)
                torch.cuda.synchronize()
                gpu_seconds = time.monotonic() - gpu_start
                emb = {"s_inputs": s_inputs.cpu(), "s": s.cpu(), "z": z.cpu(), "token_index": features["token_index"].cpu()}
                path = out_dir / f"{name}.pt"
                tmp = out_dir / f"{name}.pt.tmp"
                torch.save(emb, tmp)
                tokens = valid_embedding(tmp)
                tmp.replace(path)
                results[name] = {"status": "ready", "tokens": tokens, "seconds": time.monotonic() - before, "started": started, "finished": time.time(), "feature_seconds": feature_seconds, "gpu_seconds": gpu_seconds, "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "msa_source": "local_index_or_cached_search", "deterministic": True, "chunk_size": chunk_size}
                logging.info("Encoded %s: %s", name, results[name])
            except Exception:
                results[name] = {"status": "failed", "error": traceback.format_exc()}
                oom = "out of memory" in results[name]["error"].lower() or "OutOfMemoryError" in results[name]["error"]
                logging.exception("Failed %s", name)
            finally:
                del features, data, emb, s_inputs, s, z
                gc.collect()
                if results[name]["status"] == "failed":
                    torch.cuda.empty_cache()
                report()
            if queue and oom:
                raise SystemExit(75)
        del ds, datasets
        gc.collect()
        torch.cuda.empty_cache()
        report()
    report()
    failures = [name for name in expected if results.get(name, {}).get("status") not in {"ready", "excluded"}]
    if failures:
        raise SystemExit(f"{len(failures)} systems need attention; see {work / 'report.json'}")
    if not args.available_only and (not args.limit or args.smoke):
        (work / "complete").touch()


if __name__ == "__main__":
    main()
