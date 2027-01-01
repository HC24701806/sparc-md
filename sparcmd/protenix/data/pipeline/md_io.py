"""Direct readers for raw MD data: trajectories, topologies, and the
topology -> in-memory mmCIF bridge used to build AF3 bioassembly dicts.

Replaces the offline ``atlas_xtc_to_cif.py`` / ``prepare_training_data.py``
preprocessing: coordinates come straight from the raw trajectory (via mdtraj)
and the bioassembly is built once per trajectory from an in-memory mmCIF string
synthesized from the topology.

Supported sources:
    - atlas:    <chain>.pdb topology + <chain>_prod_<rep>_fit.xtc trajectory
"""

import io
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdb import PDBFile

from protenix.data.constants import (
    DNA_STD_RESIDUES,
    PRO_STD_RESIDUES,
    RNA_STD_RESIDUES,
)


# ---------------------------------------------------------------------------
# Topology -> mmCIF string bridge (moved from scripts/atlas_xtc_to_cif.py)
# ---------------------------------------------------------------------------
def _infer_entity_poly_type(res_names: list[str]) -> Optional[str]:
    counts = defaultdict(int)
    for res_name in res_names:
        if res_name in PRO_STD_RESIDUES:
            counts["protein"] += 1
        elif res_name in DNA_STD_RESIDUES:
            counts["dna"] += 1
        elif res_name in RNA_STD_RESIDUES:
            counts["rna"] += 1
        else:
            counts["other"] += 1

    if counts["protein"] >= 2 and counts["dna"] == 0 and counts["rna"] == 0:
        return "polypeptide(L)"
    if counts["dna"] >= 2 and counts["rna"] == 0 and counts["protein"] == 0:
        return "polydeoxyribonucleotide"
    if counts["rna"] >= 2 and counts["dna"] == 0 and counts["protein"] == 0:
        return "polyribonucleotide"
    return None


def add_mmcif_metadata(template: AtomArray) -> tuple[AtomArray, dict[str, str]]:
    chain_starts = struc.get_chain_starts(template, add_exclusive_stop=True)
    label_entity_id = np.empty(len(template), dtype="<U8")
    label_seq_id = np.empty(len(template), dtype=np.int32)
    auth_seq_id = template.res_id.copy()
    seq_to_entity_id = {}
    entity_poly_type = {}

    for c_start, c_stop in zip(chain_starts[:-1], chain_starts[1:]):
        chain = template[c_start:c_stop]
        residue_starts = struc.get_residue_starts(chain, add_exclusive_stop=True)
        res_names = [chain.res_name[start] for start in residue_starts[:-1]]
        seq_key = "_".join(res_names)
        if seq_key not in seq_to_entity_id:
            entity_id = str(len(seq_to_entity_id) + 1)
            seq_to_entity_id[seq_key] = entity_id
            poly_type = _infer_entity_poly_type(res_names)
            if poly_type is not None:
                entity_poly_type[entity_id] = poly_type
        else:
            entity_id = seq_to_entity_id[seq_key]

        label_entity_id[c_start:c_stop] = entity_id
        for res_i, (r_start, r_stop) in enumerate(
            zip(residue_starts[:-1], residue_starts[1:]), start=1
        ):
            label_seq_id[c_start + r_start : c_start + r_stop] = res_i

    template.set_annotation("label_entity_id", label_entity_id)
    template.set_annotation("label_atom_id", template.atom_name)
    template.set_annotation("label_asym_id", template.chain_id)
    template.set_annotation("auth_asym_id", template.chain_id)
    template.set_annotation("label_seq_id", label_seq_id)
    template.set_annotation("auth_seq_id", auth_seq_id)
    template.set_annotation("label_alt_id", np.full(len(template), ".", dtype="<U1"))
    template.set_annotation("occupancy", np.ones(len(template), dtype=float))
    if "b_factor" not in template.get_annotation_categories():
        template.set_annotation("b_factor", np.zeros(len(template), dtype=float))
    if "charge" not in template.get_annotation_categories():
        template.set_annotation("charge", np.zeros(len(template), dtype=int))

    return template, entity_poly_type


def _get_entity_block(frame, entity_poly_type: dict[str, str]) -> pdbx.CIFCategory:
    entity_ids = np.sort(np.unique(frame.label_entity_id))
    entity = defaultdict(list)
    for entity_id in entity_ids:
        entity["id"].append(entity_id)
        entity["type"].append(
            "polymer" if entity_id in entity_poly_type else "non-polymer"
        )
        entity["pdbx_description"].append(".")
        entity["pdbx_number_of_molecules"].append(
            len(np.unique(frame.label_asym_id[frame.label_entity_id == entity_id]))
        )
    return pdbx.CIFCategory(entity)


def _get_entity_poly_blocks(frame, entity_poly_type: dict[str, str]) -> dict:
    entity_poly = defaultdict(list)
    entity_poly_seq = defaultdict(list)
    for entity_id, poly_type in entity_poly_type.items():
        label_asym_ids = np.unique(
            frame.label_asym_id[frame.label_entity_id == entity_id]
        )
        if len(label_asym_ids) == 0:
            continue

        entity_poly["entity_id"].append(entity_id)
        entity_poly["type"].append(poly_type)
        entity_poly["pdbx_strand_id"].append(",".join(label_asym_ids))

        first_chain = frame[frame.label_asym_id == label_asym_ids[0]]
        residue_starts = struc.get_residue_starts(first_chain, add_exclusive_stop=False)
        entity_poly_seq["entity_id"].extend(first_chain.label_entity_id[residue_starts])
        entity_poly_seq["num"].extend(first_chain.label_seq_id[residue_starts])
        entity_poly_seq["mon_id"].extend(first_chain.res_name[residue_starts])
        entity_poly_seq["hetero"].extend(
            ["y" if het else "n" for het in first_chain.hetero[residue_starts]]
        )

    if not entity_poly:
        return {}
    return {
        "entity_poly": pdbx.CIFCategory(entity_poly),
        "entity_poly_seq": pdbx.CIFCategory(entity_poly_seq),
    }


def atom_array_to_mmcif_string(atom_array: AtomArray, entry_id: str) -> str:
    """Serialize a topology AtomArray (with mmCIF metadata annotations already
    set by ``add_mmcif_metadata``) into an in-memory mmCIF string.

    ``_entry.id`` is set to ``entry_id`` because the parser derives ``pdb_id``
    from it (see ``MMCIFParser.pdb_id``).
    """
    _, entity_poly_type = add_mmcif_metadata(atom_array)
    block_dict = {
        "entry": pdbx.CIFCategory({"id": entry_id}),
        "entity": _get_entity_block(atom_array, entity_poly_type),
    }
    block_dict.update(_get_entity_poly_blocks(atom_array, entity_poly_type))
    cif = pdbx.CIFFile({entry_id: pdbx.CIFBlock(block_dict)})
    pdbx.set_structure(cif, atom_array)
    atom_site = cif.block.get("atom_site")
    if atom_site.get("occupancy") is None:
        atom_site["occupancy"] = np.ones(len(atom_array), dtype=float)
    if atom_site.get("label_alt_id") is None:
        atom_site["label_alt_id"] = np.full(len(atom_array), ".", dtype="<U1")
    atom_site["label_entity_id"] = atom_array.label_entity_id
    atom_site["label_asym_id"] = atom_array.label_asym_id
    atom_site["auth_asym_id"] = atom_array.auth_asym_id
    atom_site["label_seq_id"] = atom_array.label_seq_id
    atom_site["auth_seq_id"] = atom_array.auth_seq_id

    buf = io.StringIO()
    cif.write(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Topology readers (one-time bioassembly build only)
# ---------------------------------------------------------------------------
def read_topology_pdb(path: Union[str, Path], chain_id: Optional[str] = None) -> AtomArray:
    """Read a PDB topology as a biotite AtomArray (model 1).

    ATLAS topology PDBs are GROMACS output with blank chain IDs; pass
    ``chain_id`` to assign a non-empty chain letter (single-chain systems).

    Atom names are canonicalized to standard PDB/CCD nomenclature via mdtraj
    before the CCD-based bioassembly parser sees them. GROMACS PDBs use
    non-standard names for some atoms (e.g. C-terminal "OT1"/"OT2" instead of
    "O"/"OXT", or Ile's delta carbon as bare "CD" instead of "CD1"); mdtraj's
    PDB reader normalizes these on load, while biotite's does not. Names that
    never reach the CCD reference atom list fail to match during
    ``build_coord_index_map`` and get silently masked out of
    ``coordinate_mask`` for lack of a raw-trajectory column to bind to.
    """
    template = PDBFile.read(str(path)).get_structure(model=1)
    if chain_id is not None:
        template.chain_id[:] = chain_id

    import mdtraj

    mdtraj_names = [atom.name for atom in mdtraj.load(str(path)).topology.atoms]
    if len(mdtraj_names) != len(template):
        raise ValueError(
            f"[{path}] mdtraj parsed {len(mdtraj_names)} atoms but biotite parsed "
            f"{len(template)}; cannot canonicalize atom names positionally."
        )
    template.atom_name = np.array(mdtraj_names)

    return template


# ---------------------------------------------------------------------------
# Trajectory readers -> np.ndarray [n_frames, n_atoms_raw, 3] in Angstrom
# ---------------------------------------------------------------------------
def read_traj_xtc(path: Union[str, Path], top_path: Union[str, Path]) -> np.ndarray:
    import mdtraj

    traj = mdtraj.load(str(path), top=str(top_path))
    return (traj.xyz * 10.0).astype(np.float32)  # nm -> Angstrom


# ---------------------------------------------------------------------------
# Atom-identity remap: raw topology order -> parsed bioassembly order
# ---------------------------------------------------------------------------
def raw_atom_keys(atom_array: AtomArray) -> list[tuple]:
    """Per-atom identity keys ``(chain_id, res_id, atom_name)`` in array order."""
    return list(
        zip(
            atom_array.chain_id.tolist(),
            atom_array.res_id.tolist(),
            atom_array.atom_name.tolist(),
        )
    )


def build_coord_index_map(
    raw_keys: list[tuple], parsed_atom_array: AtomArray
) -> np.ndarray:
    """Map each parsed atom to its index in the raw topology by atom identity.

    Parser-added atoms (absent from the raw topology) map to ``-1``; callers
    zero those rows (their ``coordinate_mask`` is already 0 via ``is_resolved``).
    """
    raw_lookup = {}
    for i, k in enumerate(raw_keys):
        # first occurrence wins (identities are unique in practice)
        raw_lookup.setdefault(k, i)
    parsed_keys = raw_atom_keys(parsed_atom_array)
    index_map = np.fromiter(
        (raw_lookup.get(k, -1) for k in parsed_keys),
        dtype=np.int64,
        count=len(parsed_keys),
    )
    return index_map


def build_coord_index_map_auth(
    raw_keys: list[tuple], parsed_atom_array: AtomArray
) -> np.ndarray:
    """Like build_coord_index_map but uses auth_asym_id + auth_seq_id for matching.

    unique_chain_and_add_ids renames chain_id "A" -> "A0", so the standard
    (chain_id, res_id, atom_name) lookup yields all -1 for atlas topologies.
    auth_asym_id and auth_seq_id retain the original PDB values and match
    raw_keys built from the template before parsing.
    """
    raw_lookup = {}
    for i, k in enumerate(raw_keys):
        raw_lookup.setdefault(k, i)
    parsed_keys = list(
        zip(
            parsed_atom_array.auth_asym_id.tolist(),
            [int(x) for x in parsed_atom_array.auth_seq_id.tolist()],
            parsed_atom_array.atom_name.tolist(),
        )
    )
    return np.fromiter(
        (raw_lookup.get(k, -1) for k in parsed_keys),
        dtype=np.int64,
        count=len(parsed_keys),
    )


def coords_to_parsed_order(
    raw_coords: np.ndarray, index_map: np.ndarray
) -> np.ndarray:
    """Reindex ``[F, n_raw, 3]`` raw coords to ``[F, n_parsed, 3]`` parsed order,
    zeroing atoms with ``index_map == -1``."""
    safe_idx = np.where(index_map < 0, 0, index_map)
    out = raw_coords[:, safe_idx, :]
    out[:, index_map < 0, :] = 0.0
    return out
