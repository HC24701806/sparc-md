import copy
import os
import random
import traceback
from typing import Any, Callable, Dict, Optional

import mdtraj as md
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from tqdm import tqdm

from protenix.data.constants import STD_RESIDUES_WITH_GAP_ID_TO_NAME
from protenix.utils.torch_utils import to_device
from protenix.utils.distributed import DIST_WRAPPER

from eval.analyze_ensemble import NUM_WORKERS, run_analysis
from eval.aggregate_analysis import aggregate, aggregate_distribution_metrics
from protenix.utils.seed import seed_everything


SHUFFLE_SEED = 66
N_ENSEMBLE_FRAMES = 300


def _decode_atom_names(ref_atom_name_chars: torch.Tensor) -> list[str]:
    """Atom name strings decoded from the AF3 ref_atom_name_chars encoding."""
    char_idx = ref_atom_name_chars.argmax(dim=-1).cpu().numpy()  # [N_atom, 4]
    return ["".join(chr(c + 32) for c in row).strip() for row in char_idx]


def _decode_restype(restype: torch.Tensor) -> list[str]:
    """3-letter residue names decoded from the AF3 restype one-hot encoding."""
    idx = restype.argmax(dim=-1).cpu().numpy()
    return [STD_RESIDUES_WITH_GAP_ID_TO_NAME.get(int(i), "UNK") for i in idx]


def _atlas_pdb_path(atlas_dir: str, name: str) -> str:
    """ATLAS topology PDB for a system, matching eval/analyze_ensemble's layout."""
    name = name[:-1] + name[-1].upper()
    return os.path.join(atlas_dir, name, "protein", f"{name}.pdb")


def _build_topology(
    pdb_path: str,
    input_feature_dict: Dict[str, torch.Tensor],
    atom_mask_np: np.ndarray,
) -> tuple[md.Topology, np.ndarray]:
    """Topology for the generated ensemble, taken from the ATLAS PDB rather than
    rebuilt from AF3 features, so elements/bonds/naming match the reference exactly.

    Returns the PDB topology restricted to atoms the model actually predicts, plus
    the permutation reordering the masked model atoms into that topology's order.
    """
    ref_top = md.load_topology(pdb_path)

    atom_to_token = input_feature_dict["atom_to_token_idx"].cpu().numpy()
    atom_names = _decode_atom_names(input_feature_dict["ref_atom_name_chars"])
    token_res_idx = input_feature_dict["residue_index"].cpu().numpy()
    token_resname = _decode_restype(input_feature_dict["restype"])

    # Key on (resSeq, resname, atom name) -- the same identity align_tops matches on.
    model_index: dict = {}
    for slot, atom_i in enumerate(np.nonzero(atom_mask_np)[0]):
        tok = int(atom_to_token[atom_i])
        key = (int(token_res_idx[tok]), token_resname[tok], atom_names[atom_i])
        if key in model_index:
            raise ValueError(f"duplicate atom identity {key} in {pdb_path}")
        model_index[key] = slot

    pdb_indices, perm = [], []
    for atom in ref_top.atoms:
        slot = model_index.get((atom.residue.resSeq, atom.residue.name, atom.name))
        if slot is not None:
            pdb_indices.append(atom.index)
            perm.append(slot)

    if not pdb_indices:
        raise ValueError(
            f"no atoms matched between model output and {pdb_path}; "
            "residue numbering or naming is inconsistent"
        )
    return ref_top.subset(pdb_indices), np.asarray(perm, dtype=int)


def _protein_stem(traj_name: str) -> str:
    """Strip the trailing replicate token (_r1/_r2/_r3) to get the ATLAS protein id."""
    parts = traj_name.split("_")
    for i, p in enumerate(parts):
        if p.lower().startswith("r") and p[1:].isdigit():
            return "_".join(parts[:i])
    return traj_name


def _simulate_one(
    model_forward_fn: Callable,
    data: dict,
    configs: Any,
    device: torch.device,
    n_sample: int = 1,
    cache_key: Optional[str] = None,
) -> np.ndarray:
    """N_sample rollouts of a dataset item -> coordinates [N_sample, N_frame, N_atom, 3]
    (Angstrom), all drawn from a single pairformer trunk computation.

    Trajectory length and temporal spacing come from the dataset item (in val
    mode: the entire trajectory at 1 ns), seeded from the item's frame 0.

    cache_key: passed through to model_forward_fn so replicate rollouts of the
    same protein can share one cached pairformer trunk computation (see
    AF3Trainer._infer_forward) instead of recomputing it per replicate.
    """
    total_len = int(data["label_dict"]["traj_len"])
    time_interval = float(data["input_feature_dict"]["time_interval"])

    ifd = copy.copy(data["input_feature_dict"])
    ifd["frame0_coordinate"] = data["label_dict"]["coordinate_0"]
    ifd["frame0_coordinate_mask"] = data["label_dict"]["coordinate_mask"]
    ifd = to_device(ifd, device)

    with configs.unlocked():
        configs.total_len = total_len
        configs.time_interval = time_interval
        original_n_sample = configs.sample_diffusion.N_sample
        configs.sample_diffusion.N_sample = n_sample
    try:
        with torch.no_grad():
            pred = model_forward_fn(ifd, mode="inference", cache_key=cache_key)
    finally:
        with configs.unlocked():
            configs.sample_diffusion.N_sample = original_n_sample
    coords = pred["coordinate"].float().detach().cpu().numpy()  # [T, N_sample, N_atom, 3]
    return coords.transpose(1, 0, 2, 3)  # -> [N_sample, T, N_atom, 3]


def _build_generated_traj(
    per_run_coords: list,
    atom_mask_np: np.ndarray,
    topology: md.Topology,
    perm: np.ndarray,
) -> md.Trajectory:
    """Concat the replicate rollouts, drop the seed frame, shuffle (seed 66) and
    keep the first 300 frames, wrapped as an in-memory mdtraj Trajectory
    (Angstrom->nm). `perm` reorders the masked model atoms into `topology` order.
    """
    # Drop the seed structure at frame 0 from each run.
    frames = np.concatenate(
        [c[1:, atom_mask_np, :] for c in per_run_coords], axis=0
    )
    order = list(range(len(frames)))
    random.Random(SHUFFLE_SEED).shuffle(order)
    frames = frames[order[:N_ENSEMBLE_FRAMES]]
    return md.Trajectory(frames[:, perm, :] / 10.0, topology)


def run_md_eval(
    model_forward_fn: Callable,
    datasets: dict,
    atlas_dir: str,
    configs: Any,
    device: torch.device,
    eval_limit: Optional[int] = None,
    sample_size: Optional[int] = None,
    distribution_metrics_only: bool = False,
    print_fn: Callable = print,
    eval_group=None,
) -> Optional[pd.DataFrame]:
    """Simulate + score every eval protein; return the aggregate metrics DataFrame.

    Featurization/frame selection go through the val dataset(s) (entire trajectory
    at 1 ns spacing). The per-replicate trajectories are grouped by protein; each
    protein's replicate rollouts are concatenated, shuffled and truncated to 300
    frames to form the generated ensemble, scored against the pooled ATLAS
    reference. If sample_size is provided, a deterministic sample of that many
    proteins is evaluated. distribution_metrics_only selects the lightweight
    train-evaluation path. Each rank scores its shard and sends metrics to rank 0. Returns the DataFrame on rank 0,
    else None.
    """
    from collections import defaultdict

    # Reseed for deterministic evaluation across runs/epochs without perturbing
    # the training RNG stream: save it here, restore it once eval is done.
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    seed_everything(seed=configs.seed, deterministic=configs.deterministic)

    try:
        # protein id -> list of (dataset, index) over all its replicate trajectories
        protein_to_entries: dict = defaultdict(list)
        for ds in datasets.values():
            for idx, traj_name in enumerate(ds.traj_name_list):
                protein_to_entries[_protein_stem(traj_name)].append((ds, idx))

        proteins = sorted(protein_to_entries)
        if eval_limit is not None:
            proteins = proteins[:eval_limit]
        if sample_size is not None and len(proteins) > sample_size:
            proteins = sorted(
                random.Random(configs.seed).sample(proteins, sample_size)
            )

        local_proteins = proteins[DIST_WRAPPER.rank :: DIST_WRAPPER.world_size]
        name_to_traj: dict = {}
        name_to_rollouts: dict = {}
        for protein in tqdm(local_proteins, desc="md_eval"):
            print(f"[md_eval][rank {DIST_WRAPPER.rank}] starting {protein}", flush=True)
            try:
                entries = protein_to_entries[protein]
                ds, idx = entries[0]
                ref_data = ds[idx]
                coords = _simulate_one(
                    model_forward_fn, ref_data, configs, device,
                    n_sample=len(entries),
                    cache_key=protein,
                )
                per_run = list(coords)  # N_sample replicate rollouts, each [T, N_atom, 3]
                atom_mask_np = ref_data["label_dict"]["coordinate_mask"].bool().cpu().numpy()
                pdb_path = _atlas_pdb_path(atlas_dir, protein)
                topology, perm = _build_topology(pdb_path, ref_data["input_feature_dict"], atom_mask_np)
                ensemble = _build_generated_traj(per_run, atom_mask_np, topology, perm)
                if not distribution_metrics_only:
                    name_to_rollouts[protein] = [
                        md.Trajectory(c[:, atom_mask_np][:, perm] / 10.0, topology) for c in per_run
                    ]
                name_to_traj[protein] = ensemble
            except Exception as e:  # noqa: BLE001 - one bad protein must not kill eval
                # print_fn (self.print) only logs on rank 0, which would silently hide
                # failures on other ranks; use plain print so every rank's errors surface.
                print(f"[md_eval][rank {DIST_WRAPPER.rank}] {protein} failed to simulate: {e}")
                traceback.print_exc()
            torch.cuda.empty_cache()

        out = run_analysis(
            name_to_traj, atlas_dir, distribution_metrics_only=distribution_metrics_only,
            name_to_rollouts=name_to_rollouts,
            workers=max(1, NUM_WORKERS // DIST_WRAPPER.local_world_size),
        )
        if DIST_WRAPPER.world_size > 1:
            gathered = [None] * DIST_WRAPPER.world_size if DIST_WRAPPER.rank == 0 else None
            dist.gather_object(out, gathered, dst=0, group=eval_group)
            if DIST_WRAPPER.rank != 0:
                return None
            out = {name: metrics for shard in gathered for name, metrics in shard.items()}
        missing = sorted(set(proteins) - out.keys())
        if missing:
            print_fn(f"MD evaluation scored {len(out)}/{len(proteins)} systems. Failed: {missing}")
        if distribution_metrics_only:
            return aggregate_distribution_metrics(out)
        return aggregate(out)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
