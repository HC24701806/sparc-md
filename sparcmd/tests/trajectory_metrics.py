"""Per-system trajectory diagnostics.

Rolls out a checkpoint on a chosen list of ATLAS systems (three rollouts
from each system’s R1 starting structure) and writes plots plus
<system>/<system>_data.pkl.gz (gzip-compressed pickle), holding every array the diagnostics are computed
from (RMSD matrices, RMSD over time, RMSF, the PCA basis and per-frame
projections, contact probabilities, per-residue SASA, exposure MI) for all 3
generated trajectories (G1/G2/G3) and all 3 MD replicates (R1/R2/R3)
individually, so the two can be compared frame-for-frame rather than only
through eval.sh's pooled/median metrics.

Not a pytest file: name does not match test_*.py, so it is not collected.
"""

import glob
import gzip
import hashlib
import json
import logging
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import mdtraj
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args
from protenix.utils.seed import seed_everything

from eval.analyze_ensemble import (
    align_tops,
    condense_sidechain_sasas,
    get_pca,
    get_rmsds,
    sasa_mi,
)
from runner.evaluator import (
    _build_topology,
    _protein_stem,
    _simulate_one,
)
from runner.train import AF3Trainer

DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent.parent / "metrics"

N_FRAMES = 101
N_PC_BINS = 20
CONTACT_CUTOFF_NM = 0.8
SASA_THRESH_NM2 = 0.02
SASA_PROBE_NM = 0.28
REPLICATES = ("R1", "R2", "R3")
GENERATED = ("G1", "G2", "G3")
TRAJ_ORDER = GENERATED + REPLICATES

ATLAS_SPLIT_FILES = (
    "atlas_train.csv",
    "atlas_eval.csv",
    "atlas_test.csv",
)


# ---------------------------------------------------------------------------
# CLI plumbing (mirrors runner/eval_script.py's argv-popping pattern, since
# --systems/--out_dir/--force_rollout/--dump_trajs are not
# configs.* fields)
# ---------------------------------------------------------------------------


def _pop_arg(name: str) -> Optional[str]:
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == f"--{name}" and i + 1 < len(sys.argv):
            value = sys.argv.pop(i + 1)
            sys.argv.pop(i)
            return value
        if arg.startswith(f"--{name}="):
            sys.argv.pop(i)
            return arg.split("=", 1)[1]
    return None


def _pop_flag(name: str) -> bool:
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == f"--{name}":
            sys.argv.pop(i)
            return True
    return False


def _deep_update(d: dict, u: Mapping) -> dict:
    for k, v in u.items():
        if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


# ---------------------------------------------------------------------------
# ATLAS path helpers (same naming convention as eval/analyze_ensemble.py and
# runner/evaluator.py: directory names use an uppercased trailing chain id).
# ---------------------------------------------------------------------------


def _atlas_name(system: str) -> str:
    return system[:-1] + system[-1].upper()


def _atlas_pdb_path(atlas_dir: str, system: str) -> str:
    name = _atlas_name(system)
    return os.path.join(atlas_dir, name, "protein", f"{name}.pdb")


def _atlas_xtc_path(atlas_dir: str, system: str, rep: str) -> str:
    name = _atlas_name(system)
    return os.path.join(atlas_dir, name, "protein", f"{name}_prod_{rep}_fit.xtc")


# ---------------------------------------------------------------------------
# System selection: build a filtered one-row-per-system indices CSV so any
# requested system can be evaluated regardless of which split it lives in.
# ---------------------------------------------------------------------------


def _lookup_systems(atlas_split_root: str, systems: list[str]) -> pd.DataFrame:
    found: dict[str, pd.Series] = {}
    for fname in ATLAS_SPLIT_FILES:
        fpath = os.path.join(atlas_split_root, fname)
        if not os.path.isfile(fpath):
            continue
        df = pd.read_csv(fpath)
        if "name" not in df.columns:
            continue
        for s in systems:
            if s in found:
                continue
            match = df[df["name"] == s]
            if len(match):
                found[s] = match.iloc[0]
    missing = [s for s in systems if s not in found]
    if missing:
        raise ValueError(
            f"ATLAS systems not found in any split CSV under {atlas_split_root}: "
            f"{missing}"
        )
    return pd.DataFrame([found[s] for s in systems])


def _check_required_inputs(
    atlas_data_root: str, embeddings_dir: str, systems: list[str]
) -> None:
    """Fail loudly (rather than have preprocess_indices_list silently drop the
    system) if raw trajectories or precomputed embeddings are missing."""
    problems = []
    for system in systems:
        name = _atlas_name(system)
        protein_dir = os.path.join(atlas_data_root, name, "protein")
        pdb_path = os.path.join(protein_dir, f"{name}.pdb")
        if not os.path.isfile(pdb_path):
            problems.append(f"{system}: missing topology {pdb_path}")
            continue
        xtcs = sorted(glob.glob(os.path.join(protein_dir, f"{name}_prod_*_fit.xtc")))
        if len(xtcs) < 3:
            problems.append(
                f"{system}: expected >=3 replicate xtc files under {protein_dir}, "
                f"found {len(xtcs)}"
            )
        emb_path = os.path.join(embeddings_dir, f"{system}.pt")
        if not os.path.isfile(emb_path):
            problems.append(f"{system}: missing precomputed embedding {emb_path}")
    if problems:
        raise ValueError("Missing required inputs:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# JSON output helper
# ---------------------------------------------------------------------------


def _to_jsonable(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v, ndigits) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist(), ndigits)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return round(f, ndigits) if np.isfinite(f) else None
    return obj


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w") as f:
        json.dump(_to_jsonable(data), f)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _save_heatmap_grid(path: Path, matrices: dict, suptitle: str, xlabel: str, ylabel: str,
                       vmin: float, vmax: float, cmap: str = "viridis") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (name, mat) in zip(axes.flat, matrices.items()):
        sns.heatmap(mat, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, square=True, cbar=True)
        ax.set_title(name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_line_chart(path: Path, x, series: dict, xlabel: str, ylabel: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, y in series.items():
        ax.plot(x, y, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_contacts_plots(sys_out_dir: Path, contacts: dict) -> None:
    vmax = max(mat.max() for mat in contacts.values())
    _save_heatmap_grid(
        sys_out_dir / "contacts.png", contacts,
        suptitle="Contact probability", xlabel="residue", ylabel="residue",
        vmin=0.0, vmax=max(vmax, 1e-8),
    )


def save_exposure_plots(sys_out_dir: Path, exposure: dict) -> None:
    mats = {name: v["mi_mat"] for name, v in exposure.items()}
    vmax = max(mat.max() for mat in mats.values())
    _save_heatmap_grid(
        sys_out_dir / "exposure.png", mats,
        suptitle="Exposure MI", xlabel="residue", ylabel="residue",
        vmin=0.0, vmax=max(vmax, 1e-8),
    )


def save_rmsd_matrix_plots(sys_out_dir: Path, rmsd_matrix: dict) -> None:
    vmax = max(mat.max() for mat in rmsd_matrix.values())
    _save_heatmap_grid(
        sys_out_dir / "rmsd_matrix.png", rmsd_matrix,
        suptitle="Pairwise CA RMSD (Angstrom)", xlabel="frame", ylabel="frame",
        vmin=0.0, vmax=max(vmax, 1e-8),
    )


def _pc_limits(pc_map: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    edges = pc_map["bin_edges"]
    return (edges["pc1"][0], edges["pc1"][-1]), (edges["pc2"][0], edges["pc2"][-1])


def _reference_pcs(trajectories: dict) -> tuple[np.ndarray, np.ndarray]:
    pc1 = np.concatenate([trajectories[name]["pc1"] for name in REPLICATES])
    pc2 = np.concatenate([trajectories[name]["pc2"] for name in REPLICATES])
    return pc1, pc2


def _plot_pc_base(ax, pc1: np.ndarray, pc2: np.ndarray) -> None:
    sns.kdeplot(x=pc1, y=pc2, ax=ax, fill=True, levels=19, color="gray", alpha=0.3, thresh=0.05)


def _plot_pc_trajectory(ax, pc1: np.ndarray, pc2: np.ndarray) -> None:
    sns.scatterplot(x=pc1, y=pc2, ax=ax, color="tab:blue", s=25, alpha=0.9)
    sns.kdeplot(x=pc1, y=pc2, ax=ax, fill=True, levels=19, color="blue", alpha=0.5, thresh=0.05)


def save_pc_map_plots(sys_out_dir: Path, pc_map: dict) -> None:
    trajectories = pc_map["trajectories"]
    reference_pc1, reference_pc2 = _reference_pcs(trajectories)
    xlim, ylim = _pc_limits(pc_map)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (name, values) in zip(axes.flat, trajectories.items()):
        _plot_pc_base(ax, reference_pc1, reference_pc2)
        _plot_pc_trajectory(ax, values["pc1"], values["pc2"])
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle("PC coverage")
    fig.tight_layout()
    fig.savefig(sys_out_dir / "pc_map.png", dpi=150)
    plt.close(fig)


def save_pc_map_videos(sys_out_dir: Path, pc_map: dict) -> None:
    trajectories = pc_map["trajectories"]
    reference_pc1, reference_pc2 = _reference_pcs(trajectories)
    xlim, ylim = _pc_limits(pc_map)

    for traj_num, name in enumerate(GENERATED, start=1):
        values = trajectories[name]
        fig, ax = plt.subplots(figsize=(7, 5))
        _plot_pc_base(ax, reference_pc1, reference_pc2)
        point, = ax.plot([], [], "o", color="red", markersize=8)
        title = ax.set_title("")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

        def update(frame: int):
            point.set_data([values["pc1"][frame]], [values["pc2"][frame]])
            title.set_text(f"Generated trajectory {traj_num}, frame {frame}")
            return point, title

        animation = FuncAnimation(fig, update, frames=len(values["pc1"]), blit=True)
        with matplotlib.rc_context({"animation.ffmpeg_path": imageio_ffmpeg.get_ffmpeg_exe()}):
            animation.save(sys_out_dir / f"generated_{traj_num}_pca.mp4", writer="ffmpeg", fps=10)
        plt.close(fig)


def save_rmsd_time_plots(sys_out_dir: Path, rmsd_time: dict) -> None:
    for kind in ("ca", "all_atom"):
        x = list(range(len(rmsd_time[TRAJ_ORDER[0]][kind])))
        series = {name: rmsd_time[name][kind] for name in TRAJ_ORDER}
        _save_line_chart(
            sys_out_dir / f"rmsd_time_{kind}.png", x, series,
            xlabel="frame", ylabel="RMSD to crystal reference (Angstrom)", title=f"RMSD to reference over time ({kind})",
        )


def save_rmsf_plots(sys_out_dir: Path, rmsf: dict) -> None:
    for kind in ("ca", "all_atom"):
        x = list(range(len(rmsf[TRAJ_ORDER[0]][kind])))
        series = {name: rmsf[name][kind] for name in TRAJ_ORDER}
        _save_line_chart(
            sys_out_dir / f"rmsf_{kind}.png", x, series,
            xlabel=f"{kind} atom index", ylabel="RMSF (Angstrom)", title=f"RMSF ({kind})",
        )


# ---------------------------------------------------------------------------
# Section A -- rollout
# ---------------------------------------------------------------------------


def build_trainer() -> AF3Trainer:
    """Config bootstrap mirroring runner/eval_script.py, plus a --systems
    override applied after the two-pass config parse."""
    systems_arg = _pop_arg("systems")
    if not systems_arg:
        raise ValueError("--systems is required (comma-separated ATLAS system names)")
    systems = [s.strip() for s in systems_arg.split(",") if s.strip()]

    out_dir = _pop_arg("out_dir") or str(DEFAULT_OUT_DIR)
    force_rollout = _pop_flag("force_rollout")
    dump_trajs = _pop_flag("dump_trajs")

    log_format = (
        "%(asctime)s,%(msecs)-3d %(levelname)-8s "
        "[%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    )
    logging.basicConfig(
        format=log_format, level=logging.INFO, datefmt="%Y-%m-%d %H:%M:%S", filemode="w"
    )
    configs_base["triangle_attention"] = os.environ.get(
        "TRIANGLE_ATTENTION", "cuequivariance"
    )
    configs_base["triangle_multiplicative"] = os.environ.get(
        "TRIANGLE_MULTIPLICATIVE", "cuequivariance"
    )
    arg_str = parse_sys_args()
    configs = {**configs_base, **{"data": data_configs}}
    configs = parse_configs(configs, arg_str=arg_str, fill_required_with_null=True)
    model_name = configs.model_name

    base_configs = {**configs_base, **{"data": data_configs}}
    _deep_update(base_configs, model_configs[model_name])
    configs = parse_configs(
        configs=base_configs, arg_str=arg_str, fill_required_with_null=True
    )

    test_set_names = list(configs.data.test_sets)
    if len(test_set_names) != 1:
        raise ValueError(
            f"--data.test_sets must name exactly one ATLAS dataset, got {test_set_names}"
        )
    test_set_name = test_set_names[0]
    base_info = getattr(configs.data, test_set_name).base_info

    atlas_split_root = os.path.dirname(base_info.indices_fpath)
    rows = _lookup_systems(atlas_split_root, systems)
    _check_required_inputs(base_info.data_root, base_info.embeddings_dir, systems)

    ckpt = Path(configs.load_checkpoint_path)
    out_root = Path(out_dir) / (f"{ckpt.parent.parent.name}_{ckpt.stem}" if ckpt.parent.name == "checkpoints" else ckpt.stem)

    csv_file = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    try:
        rows.to_csv(csv_file.name, index=False)
        csv_file.close()

        with configs.data.unlocked():
            getattr(configs.data, test_set_name).base_info.indices_fpath = csv_file.name

        with configs.unlocked():
            configs.eval_only = True

        trainer = AF3Trainer(configs)
    finally:
        os.unlink(csv_file.name)
    trainer.model.eval()

    trainer.md_systems = systems
    trainer.md_test_set_name = test_set_name
    trainer.md_out_root = out_root
    trainer.md_force_rollout = force_rollout
    trainer.md_dump_trajs = dump_trajs
    return trainer


def _raw_stride(ds) -> int:
    """Raw-xtc frame stride that reproduces the dataset's own 1 ns sampling
    (frame_stride to get to the stored 0.1 ns resolution, times get_spacing's
    further subsample to 1 ns). Computed via the dataset's own method rather
    than hardcoded, so a config change would be caught, not silently ignored.
    """
    spacing = ds.get_spacing("_unused", traj_length=0)
    return ds.frame_stride * spacing


def cached_rollouts(trainer, data, directory, labels, frames, interval, force, generate):
    """Reuse a complete set of coordinates from the same model and input layout."""
    config = trainer.configs
    if not hasattr(trainer, "checkpoint_digest"):
        with open(config.load_checkpoint_path, "rb") as checkpoint:
            trainer.checkpoint_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    settings = config.to_dict()
    options = {key: settings[key] for key in (
        "seed", "model", "sample_diffusion", "W_H", "block_size", "ctx_noise", "block_p", "dtype"
    )}
    digest = hashlib.sha256(json.dumps(options, sort_keys=True, default=str).encode())
    digest.update(trainer.checkpoint_digest.encode())
    digest.update(str((frames, interval, labels)).encode())
    features = data["input_feature_dict"]
    for key in ("atom_to_token_idx", "ref_atom_name_chars", "residue_index", "restype"):
        digest.update(features[key].cpu().numpy().tobytes())
    for key in ("coordinate_mask", "coordinate_0"):
        digest.update(data["label_dict"][key].cpu().numpy().tobytes())
    marker = directory / "rollout.sha256"
    paths = {label: directory / f"coords_{label}.npy" for label in labels}
    expected = (frames, len(features["atom_to_token_idx"]), 3)
    if not force and marker.exists() and marker.read_text() == digest.hexdigest():
        try:
            cached = {label: np.load(path) for label, path in paths.items()}
            if all(coords.shape == expected for coords in cached.values()):
                return cached
        except (OSError, ValueError, EOFError):
            pass
    values = generate()
    if values.shape != (len(labels), *expected):
        raise ValueError(f"Unexpected rollout dimensions {values.shape}")
    marker.unlink(missing_ok=True)
    for path, coords in zip(paths.values(), values):
        np.save(path, coords)
    marker.write_text(digest.hexdigest())
    return dict(zip(labels, values))


def rollout_system(trainer: AF3Trainer, ds, system: str, sys_out_dir: Path):
    """Roll out (or load cached) coordinates for all 3 replicate seeds of one
    system in a single N_sample batch. Returns (coords: {rep: [T, N_atom, 3] Angstrom}, ref_data: one
    dataset item, used for topology/atom-mask; always (re)computed since
    featurization is cheap relative to the GPU rollout)."""
    replicate_entries: dict[str, int] = {}
    for idx, traj_name in enumerate(ds.traj_name_list):
        if _protein_stem(traj_name) != system:
            continue
        rep = traj_name[len(system) + 1 :]
        replicate_entries[rep] = idx

    missing = [r for r in REPLICATES if r not in replicate_entries]
    if missing:
        raise ValueError(
            f"{system}: missing replicate trajector{'y' if len(missing)==1 else 'ies'} "
            f"{missing} in dataset '{trainer.md_test_set_name}'"
        )

    ref_data = ds[replicate_entries["R1"]]

    if int(ref_data["label_dict"]["traj_len"]) != N_FRAMES:
        raise ValueError(f"{system}: expected {N_FRAMES} generated frames including the seed")

    def generate():
        return _simulate_one(trainer._infer_forward, ref_data, trainer.configs, trainer.device,
                             n_sample=len(REPLICATES), cache_key=system)

    coords = cached_rollouts(trainer, ref_data, sys_out_dir, REPLICATES, N_FRAMES,
                             float(ref_data["input_feature_dict"]["time_interval"]),
                             trainer.md_force_rollout, generate)
    torch.cuda.empty_cache()
    return coords, ref_data


# ---------------------------------------------------------------------------
# Section B -- analysis
# ---------------------------------------------------------------------------


def _strip_hydrogens(traj: mdtraj.Trajectory) -> mdtraj.Trajectory:
    traj.atom_slice(
        [a.index for a in traj.top.atoms if a.element.symbol != "H"], True
    )
    return traj


def prepare_trajectories(
    atlas_dir: str,
    system: str,
    ds,
    coords: dict,
    ref_data: dict,
):
    """Build the 6 (G1, G2, G3, R1, R2, R3) all-atom + CA-only trajectories at
    100 frames / 1 ns spacing, superposed onto the crystal reference exactly
    as eval/analyze_ensemble.analyze_one does. Frame 0 is kept (it is the
    shared seed structure).
    """
    atom_mask_np = ref_data["label_dict"]["coordinate_mask"].bool().cpu().numpy()
    pdb_path = _atlas_pdb_path(atlas_dir, system)
    topology, perm = _build_topology(pdb_path, ref_data["input_feature_dict"], atom_mask_np)

    gen_aa = {}
    for g_label, rep in zip(GENERATED, REPLICATES):
        gen_frames = coords[rep][:, atom_mask_np, :][:, perm, :] / 10.0
        gen_aa[g_label] = mdtraj.Trajectory(gen_frames, topology)

    ref_aa = mdtraj.load(pdb_path)

    raw_stride = _raw_stride(ds)
    rep_aa = {}
    for rep in REPLICATES:
        xtc_path = _atlas_xtc_path(atlas_dir, system, rep)
        t = mdtraj.load(xtc_path, top=pdb_path, stride=raw_stride)
        rep_aa[rep] = t[:N_FRAMES]
        if rep_aa[rep].n_frames < N_FRAMES:
            raise ValueError(
                f"{system} {rep}: only {rep_aa[rep].n_frames} frames at stride "
                f"{raw_stride}, expected {N_FRAMES}"
            )

    _strip_hydrogens(ref_aa)
    for g_label in GENERATED:
        _strip_hydrogens(gen_aa[g_label])
    for rep in REPLICATES:
        _strip_hydrogens(rep_aa[rep])

    refmask, afmask = align_tops(rep_aa["R1"].top, gen_aa["G1"].top)
    ref_aa.atom_slice(refmask, True)
    for rep in REPLICATES:
        rep_aa[rep].atom_slice(refmask, True)
    for g_label in GENERATED:
        gen_aa[g_label].atom_slice(afmask, True)

    for rep in REPLICATES:
        rep_aa[rep].superpose(ref_aa)
    for g_label in GENERATED:
        gen_aa[g_label].superpose(ref_aa)

    ca_mask = [a.index for a in ref_aa.top.atoms if a.name == "CA"]
    ref_ca = ref_aa.atom_slice(ca_mask, False)
    rep_ca = {rep: rep_aa[rep].atom_slice(ca_mask, False) for rep in REPLICATES}
    gen_ca = {g_label: gen_aa[g_label].atom_slice(ca_mask, False) for g_label in GENERATED}

    for rep in REPLICATES:
        rep_ca[rep].superpose(ref_ca)
    for g_label in GENERATED:
        gen_ca[g_label].superpose(ref_ca)

    aa = {**gen_aa, **rep_aa}
    ca = {**gen_ca, **rep_ca}
    return aa, ca, ref_aa, ref_ca


def _pairwise_distmat(xyz: np.ndarray) -> np.ndarray:
    """Per-frame pairwise Euclidean distance matrix, [T, L, L] (nm in, nm out)."""
    return np.linalg.norm(xyz[:, None, :] - xyz[:, :, None], axis=-1)


def compute_rmsd_matrix(ca: dict) -> dict:
    return {name: get_rmsds(t.xyz, t.xyz, broadcast=True) for name, t in ca.items()}


def compute_rmsf(aa: dict, ca: dict, ref_aa: mdtraj.Trajectory, ref_ca: mdtraj.Trajectory) -> dict:
    out = {}
    for name in TRAJ_ORDER:
        out[name] = {
            "ca": mdtraj.rmsf(ca[name], ref_ca) * 10.0,
            "all_atom": mdtraj.rmsf(aa[name], ref_aa) * 10.0,
        }
    return out


def compute_rmsd_time(aa: dict, ca: dict, ref_aa: mdtraj.Trajectory, ref_ca: mdtraj.Trajectory) -> dict:
    """Per-frame analogue of compute_rmsf: for each frame, the RMS deviation
    from the crystal reference averaged over atoms (compute_rmsf instead
    averages over frames, per atom) -- i.e. per-frame RMSD to the crystal
    structure. Reuses get_rmsds's broadcast mode, which is exactly a
    per-frame RMSD to a fixed single-frame reference."""
    out = {}
    for name in TRAJ_ORDER:
        out[name] = {
            "ca": get_rmsds(ca[name].xyz, ref_ca.xyz, broadcast=True)[:, 0],
            "all_atom": get_rmsds(aa[name].xyz, ref_aa.xyz, broadcast=True)[:, 0],
        }
    return out


def compute_contacts(ca: dict) -> dict:
    out = {}
    for name, t in ca.items():
        distmat = _pairwise_distmat(t.xyz)  # [T, L, L] nm
        out[name] = (distmat < CONTACT_CUTOFF_NM).mean(0)
    return out


def compute_exposure(aa: dict) -> dict:
    out = {}
    for name, t in aa.items():
        sasa = mdtraj.shrake_rupley(t, probe_radius=SASA_PROBE_NM)
        sasa = condense_sidechain_sasas(sasa, t.top)
        sa_bool = sasa > SASA_THRESH_NM2
        out[name] = {
            "residue_sasa": sasa,
            "sa_prob": sa_bool.mean(0),
            "mi_mat": sasa_mi(sa_bool),
        }
    return out


def compute_pc_map(ca: dict) -> dict:
    pooled = np.concatenate([ca["R1"].xyz, ca["R2"].xyz, ca["R3"].xyz], axis=0)
    pc_basis, _ = get_pca(pooled)

    full_proj = {
        name: pc_basis.transform(t.xyz.reshape(t.n_frames, -1)) for name, t in ca.items()
    }
    proj = {name: p[:, :2] for name, p in full_proj.items()}
    all_pc1 = np.concatenate([p[:, 0] for p in proj.values()])
    all_pc2 = np.concatenate([p[:, 1] for p in proj.values()])
    _, edges_x, edges_y = np.histogram2d(all_pc1, all_pc2, bins=N_PC_BINS)

    trajectories = {}
    for name, p in proj.items():
        hist, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=[edges_x, edges_y])
        trajectories[name] = {
            "histogram": hist,
            "pc1": p[:, 0],
            "pc2": p[:, 1],
            "projection": full_proj[name],
        }
    basis = {
        "fit_on": list(REPLICATES),
        "mean": pc_basis.mean_,
        "components": pc_basis.components_,
        "explained_variance": pc_basis.explained_variance_,
        "explained_variance_ratio": pc_basis.explained_variance_ratio_,
    }
    return {
        "basis": basis,
        "bin_edges": {"pc1": edges_x, "pc2": edges_y},
        "trajectories": trajectories,
    }


def dump_generated_trajectories(sys_out_dir: Path, aa: dict, ref_aa: mdtraj.Trajectory) -> None:
    """Dump one shared topology PDB and the three generated trajectories."""
    ref_aa[0].save_pdb(sys_out_dir / "trajectory.pdb")
    for name in GENERATED:
        aa[name].save_xtc(sys_out_dir / f"trajectory_{name}.xtc")


def save_system_data(
    path: Path, ref_ca: mdtraj.Trajectory, rmsd_matrix: dict, rmsd_time: dict,
    rmsf: dict, pc_map: dict, contacts: dict, exposure: dict,
) -> None:
    """Write every array the per-system metrics and plots are computed from, as a
    gzip-compressed pickle of plain dicts/lists and full-precision numpy arrays.
    Load with: pickle.load(gzip.open(path, "rb")).

    Per-frame pairwise CA distance tensors ([T, L, L] per trajectory) are not
    stored: contacts are derived from them, and they are recomputable from the
    cached coordinates (coords_R*.npy) and the ATLAS xtc files.
    """
    data = {
        "trajectories": list(TRAJ_ORDER),
        "residues": [f"{r.name}{r.resSeq}" for r in ref_ca.top.residues],
        "units": {
            "rmsd_matrix": "Angstrom, CA, frame x frame",
            "rmsd_time": "Angstrom to crystal reference, per frame",
            "rmsf": "Angstrom, per atom",
            "pca": "fit on pooled R1-R3 CA coordinates (nm); projection is frame x component",
            "contacts": f"probability CA-CA distance < {CONTACT_CUTOFF_NM} nm, residue x residue",
            "residue_sasa": "nm^2 side-chain SASA, frame x residue",
            "sa_prob": f"probability residue_sasa > {SASA_THRESH_NM2} nm^2",
            "mi_mat": "exposure mutual information, residue x residue",
        },
        "parameters": {
            "contact_cutoff_nm": CONTACT_CUTOFF_NM,
            "sasa_threshold_nm2": SASA_THRESH_NM2,
            "sasa_probe_nm": SASA_PROBE_NM,
            "n_pc_bins": N_PC_BINS,
        },
        "rmsd_matrix": rmsd_matrix,
        "rmsd_time": rmsd_time,
        "rmsf": rmsf,
        "pca": pc_map,
        "contacts": contacts,
        "exposure": exposure,
    }
    with gzip.open(path, "wb", compresslevel=6) as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info("wrote %s", path)


def analyze_system(
    trainer: AF3Trainer, ds, system: str, sys_out_dir: Path
) -> None:
    coords, ref_data = rollout_system(trainer, ds, system, sys_out_dir)

    aa, ca, ref_aa, ref_ca = prepare_trajectories(
        trainer.atlas_dir, system, ds, coords, ref_data
    )
    if trainer.md_dump_trajs:
        dump_generated_trajectories(sys_out_dir, aa, ref_aa)

    rmsd_matrix = compute_rmsd_matrix(ca)
    save_rmsd_matrix_plots(sys_out_dir, rmsd_matrix)

    rmsd_time = compute_rmsd_time(aa, ca, ref_aa, ref_ca)
    save_rmsd_time_plots(sys_out_dir, rmsd_time)

    rmsf = compute_rmsf(aa, ca, ref_aa, ref_ca)
    save_rmsf_plots(sys_out_dir, rmsf)

    pc_map = compute_pc_map(ca)
    save_pc_map_plots(sys_out_dir, pc_map)
    save_pc_map_videos(sys_out_dir, pc_map)

    contacts = compute_contacts(ca)
    save_contacts_plots(sys_out_dir, contacts)

    exposure = compute_exposure(aa)
    save_exposure_plots(sys_out_dir, exposure)

    save_system_data(
        sys_out_dir / f"{system}_data.pkl.gz", ref_ca,
        rmsd_matrix, rmsd_time, rmsf, pc_map, contacts, exposure,
    )


def main() -> None:
    trainer = build_trainer()
    eval_datasets = trainer.eval_datasets
    if len(eval_datasets) != 1:
        raise ValueError(
            f"Expected exactly one eval dataset (data.test_sets), got {list(eval_datasets)}"
        )
    ds = next(iter(eval_datasets.values()))

    seed_everything(seed=trainer.configs.seed, deterministic=trainer.configs.deterministic)

    failures = []
    for system in trainer.md_systems:
        sys_out_dir = trainer.md_out_root / system
        sys_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[trajectory_metrics] {system}: starting")
        try:
            analyze_system(trainer, ds, system, sys_out_dir)
            print(f"[trajectory_metrics] {system}: wrote outputs to {sys_out_dir}")
        except Exception as e:  # noqa: BLE001 - one bad system must not kill the run
            import traceback

            traceback.print_exc()
            failures.append((system, str(e)))

    if failures:
        print("[trajectory_metrics] failures:")
        for system, msg in failures:
            print(f"  {system}: {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
