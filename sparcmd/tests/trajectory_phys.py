"""Per-system CHARMM36m + GBSW potential energy and MolProbity clashscore along trajectories (pyCHARMM, CPU).

Without a checkpoint, scores the raw ATLAS MD replicates (R1/R2/R3), subsampled to 1 ns, written to atlas/. With
--load_checkpoint_path, rolls out the checkpoint N_ROLLOUTS times, batched as N_sample, for ROLLOUT_LENGTH_NS at 1 ns
spacing (G1-G3); rollouts are cached as coords_<label>.npy and reused. Frame 0 (the shared ATLAS start) is not scored.
Energy: each frame's hydrogens are discarded and rebuilt with HBUILD, relaxed for H_MIN_STEPS of ABNR with heavy atoms
fixed and X-H bonds SHAKE-constrained, then scored. MolProbity: the raw heavy atoms are protonated with reduce and scored
for steric clashes. State validity (val_all) is the percentage of frames without heavy-atom clashes or bond breaks.
Thermal bond length outliers count heavy-atom bond lengths more than four thermal standard deviations from crystal.
Frames are scored in chunks across NUM_WORKERS processes. Energy stability uses each trajectory's HAMPEL_WINDOW-frame Hampel median x': its MAD is
MAD_SCALE * median |x - x'|, and outlier frames have |x - x'| > OUTLIER_N_MAD * MAD. The reported energy_mad_kJ is
instead the raw median |x - median(x)| about each trajectory's overall median, averaged over trajectories. Per-frame results go to
phys/<atlas|run_ckpt>/<system>/energy.json (run_ckpt is <run>_<ckpt> for <run>/checkpoints/<ckpt>.pt, else <ckpt>)
and per-system metrics with their mean go to metrics.csv.
"""

import copy
import csv
import glob
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.request import urlopen


import mdtraj
import numpy as np
import openmm.app as app
import pandas as pd
import pycharmm
import pycharmm.coor as coor
import pycharmm.energy as energy
import pycharmm.lingo as lingo
import pycharmm.psf as psf
import pycharmm.read as read
import pycharmm.settings as settings
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from tqdm import tqdm

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from runner.evaluator import _decode_atom_names, _decode_restype, _protein_stem
from runner.train import AF3Trainer
from trajectory_metrics import (
    REPLICATES,
    _atlas_pdb_path,
    _atlas_xtc_path,
    _pop_arg,
    _pop_flag,
    _write_json,
    cached_rollouts,
)


DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent.parent / "phys"
FRAME_SPACING_PS = 1000.0
CHARMM_TOPPAR = Path(pycharmm.loader.get_lib_path()).parent.parent / "toppar"
ENERGY_TERMS = ("BOND", "ANGL", "UREY", "DIHE", "IMPR", "CMAP", "VDW", "ELEC", "GBEN", "ASP")
KCAL_TO_KJ = 4.184
H_MIN_STEPS = 100
DISULFIDE_SG_CUTOFF_NM = 0.25
SEQUENCE_CHUNK = 500
NUM_WORKERS = os.cpu_count() or 1
TASK_TIMEOUT = 3600
MAX_RETRIES = 2
HAMPEL_WINDOW = 11
MAD_SCALE = 1.4826
OUTLIER_N_MAD = 4.0
ENERGY_DELTA_FRAMES = 10
HIS_VARIANTS = {(True, False): "HSD", (False, True): "HSE", (True, True): "HSP"}
N_ROLLOUTS = 3
ROLLOUT_LENGTH_NS = 100
TIME_INTERVAL_NS = 1.0
GENERATED = tuple(f"G{i + 1}" for i in range(N_ROLLOUTS))
MOLPROBITY_ROOT = Path(os.environ.get("MOLPROBITY_ROOT") or Path(os.environ.get("ROOT", Path.home())) / "molprobity")
REDUCE_BIN = MOLPROBITY_ROOT / "build" / "bin" / "phenix.reduce"
MMTBX_PYTHON = MOLPROBITY_ROOT / "build" / "bin" / "mmtbx.python"
CLASH_TOLERANCE = 0.9
BOND_TOLERANCE = 0.45
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
COVALENT_RADII = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}


def charmm_resnames(top: mdtraj.Topology) -> list:
    """CHARMM residue names of an ATLAS topology, with HIS mapped to HSD/HSE/HSP by its protonated nitrogens."""
    out = []
    for res in top.residues:
        names = {a.name for a in res.atoms}
        out.append(HIS_VARIANTS[("HD1" in names, "HE2" in names)] if res.name == "HIS" else res.name)
    return out


def charmm_atom_name(atom: mdtraj.core.topology.Atom) -> str:
    """CHARMM name of a raw ATLAS PDB atom: PDB-style 1HG2 -> HG21, and GROMACS N-terminal H1-3 -> HT1-3 (HN1-2 on PRO)."""
    name = atom.name
    if name[0].isdigit():
        name = name[1:] + name[0]
    if atom.residue.index == 0 and name in ("H1", "H2", "H3"):
        name = ("HN" if atom.residue.name == "PRO" else "HT") + name[1]
    return name


def disulfides(pdb: mdtraj.Trajectory) -> list:
    """1-based residue index pairs of cysteines whose SG atoms are bonded in the reference frame."""
    sg = [a.index for a in pdb.topology.atoms if a.residue.name == "CYS" and a.name == "SG"]
    dist = np.linalg.norm(pdb.xyz[0][sg][:, None] - pdb.xyz[0][sg][None], axis=-1)
    pairs = zip(*np.nonzero(np.triu(dist < DISULFIDE_SG_CUTOFF_NM, 1)))
    return [(pdb.topology.atom(sg[i]).residue.index + 1, pdb.topology.atom(sg[j]).residue.index + 1) for i, j in pairs]


class AtlasScorer:
    """CHARMM36m + GBSW energy of one ATLAS system in pyCHARMM; CHARMM is a per-process singleton, so build one per process.

    The PSF is generated natively from the ATLAS PDB sequence (HIS protonation and disulfides read from the PDB) and
    matched to the PDB atom order.
    """

    def __init__(self, pdb_path: str):
        pdb = mdtraj.load_pdb(pdb_path, standard_names=False)
        top = pdb.topology
        settings.set_verbosity(0)
        settings.set_warn_level(0)
        lingo.charmm_script(f"read rtf card name {CHARMM_TOPPAR}/top_all36_prot.rtf")
        lingo.charmm_script(f"read param card flex name {CHARMM_TOPPAR}/par_all36m_prot.prm")
        resnames = charmm_resnames(top)
        # read_sequence_string keeps only ~5000 characters per call; successive calls append.
        for start in range(0, len(resnames), SEQUENCE_CHUNK):
            read.sequence_string(" ".join(resnames[start : start + SEQUENCE_CHUNK]))
        lingo.charmm_script("generate PROA setup warn")
        for i, j in disulfides(pdb):
            lingo.charmm_script(f"patch DISU PROA {i} PROA {j} setup warn")
        lingo.charmm_script("autogenerate angles dihedrals")
        if psf.get_natom() != top.n_atoms:
            raise ValueError(f"{pdb_path}: PSF has {psf.get_natom()} atoms, PDB has {top.n_atoms}")
        ibase = psf.get_ibase()
        atype = psf.get_atype()
        psf_index = {(r, atype[k].strip()): k for r in range(psf.get_nres()) for k in range(ibase[r], ibase[r + 1])}
        self.order = np.array([psf_index[(a.residue.index, charmm_atom_name(a))] for a in top.atoms])
        self.src = np.argsort(self.order)
        self._set_positions(pdb.xyz[0] * 10.0)
        lingo.charmm_script("scalar wmain set 0.0 select all end")
        lingo.charmm_script(f"stream {CHARMM_TOPPAR}/gbsw/radii_prot_na.str")
        lingo.charmm_script(f"stream {CHARMM_TOPPAR}/gbsw/radius_gbsw.str")
        lingo.charmm_script("scalar wmain set 1.9 select resn HSE .and. type NE2 end")
        lingo.charmm_script("nbond atom switch cdie vdw vfswitch ctonnb 10 ctofnb 12 cutnb 14")
        lingo.charmm_script("gbsw sgamma 0.005 nang 50 conc 0.15")

    def score(self, frames: np.ndarray) -> list[dict]:
        """Total and per-term energy (kJ/mol) of frames given as PDB-order Angstrom coordinates.

        Any given hydrogens are discarded and rebuilt with HBUILD, then relaxed for H_MIN_STEPS of ABNR with heavy atoms
        fixed and X-H bonds SHAKE-constrained; both are released before scoring, since CHARMM skips fixed-fixed interactions.
        """
        out = []
        for xyz in frames:
            self._set_positions(xyz)
            lingo.charmm_script("coor init select hydrogen end")
            lingo.charmm_script("hbuild select hydrogen end")
            lingo.charmm_script("cons fix select .not. hydrogen end")
            lingo.charmm_script("shake bonh param")
            lingo.charmm_script(f"mini abnr nstep {H_MIN_STEPS}")
            lingo.charmm_script("shake off")
            lingo.charmm_script("cons fix select none end")
            lingo.charmm_script("energy")
            terms = {term: energy.get_term_by_name(term) * KCAL_TO_KJ for term in ENERGY_TERMS}
            out.append({"total": energy.get_total() * KCAL_TO_KJ, **terms})
        return out

    def _set_positions(self, xyz: np.ndarray) -> None:
        coor.set_positions(pd.DataFrame(xyz[self.src], columns=["x", "y", "z"]))


def molprobity_clashscores(frames: np.ndarray, top: mdtraj.Topology) -> list[float]:
    """Protonate heavy-atom frames in angstroms and score one chunk per mmtbx process."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        reduced = []
        for i, xyz in enumerate(frames):
            raw_path = Path(tmp_dir) / f"frame_{i:03d}.pdb"
            reduced.append(str(Path(tmp_dir) / f"reduced_{i:03d}.pdb"))
            mdtraj.Trajectory(xyz / 10.0, top).save_pdb(str(raw_path))
            with open(reduced[-1], "w") as f:
                subprocess.run([str(REDUCE_BIN), "-Quiet", "-FLIP", str(raw_path)], stdout=f, stderr=subprocess.DEVNULL, check=True)
        # MolProbity runs in its own Python environment.
        score_pdbs = """
import sys
from io import StringIO

import iotbx.pdb
from mmtbx.validation.clashscore import clashscore

for path in sys.argv[1:]:
    hierarchy = iotbx.pdb.input(file_name=path).construct_hierarchy()
    result = clashscore(
        pdb_hierarchy=hierarchy, keep_hydrogens=True, b_factor_cutoff=40, out=StringIO()
    )
    print(result.get_clashscore())
"""
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        out = subprocess.run(
            [str(MMTBX_PYTHON), "-c", score_pdbs, *reduced],
            capture_output=True, text=True, check=True, env=env,
        ).stdout
    scores = [float(line) for line in out.splitlines()]
    if len(scores) != len(frames):
        raise ValueError(f"Expected {len(frames)} clashscores, got {len(scores)}")
    return scores


def thermal_bond_outliers(pdb_path: str, top: mdtraj.Topology, trajs: dict) -> dict:
    """Per-frame percentages of heavy-atom bond lengths more than 5 thermal sigmas from crystal."""
    def _force_field_parameters():
        """Read CHARMM36m atom types and harmonic GROMACS force constants from the bundled force field."""
        ff = Path(__file__).resolve().parents[2] / "data/ATLAS/charmm36m.ff"
        atom_types = {}
        constants = {}
        # Residue templates identify the force-field atom type for each atom name.
        section = ""
        residue = None
        for line in (ff / "merged.rtp").read_text().splitlines():
            line = line.partition(";")[0].strip()
            if line.startswith("["):
                section = line.strip("[] ")
                if section.isupper():
                    residue = section
            elif line and section == "atoms":
                atom, atom_type = line.split()[:2]
                atom_types[residue, atom] = atom_type
        # Function type 1 is harmonic. Store both orders because bonds are undirected.
        for line in (ff / "ffbonded.itp").read_text().splitlines():
            line = line.partition(";")[0].strip()
            if line.startswith("["):
                section = line.strip("[] ")
            elif line and section == "bondtypes":
                left, right, function, _, force = line.split()[:5]
                if function == "1":
                    constants[left, right] = constants[right, left] = float(force)
        return atom_types, constants


    def _crystal_coordinates(pdb_path: Path, top: mdtraj.Topology) -> np.ndarray:
        """Map first-model experimental ATOM coordinates to ATLAS indices, leaving gaps as NaN."""
        accession, chain = pdb_path.stem.split("_")
        # ATLAS residue numbering differs from the experimental PDB numbering.
        mapping = next(pdb_path.parent.parent.rglob(f"{pdb_path.stem}_corresp.tsv"), None)
        if mapping is None:
            raise FileNotFoundError(f"Missing {pdb_path.stem}_corresp.tsv under {pdb_path.parent.parent}")
        with mapping.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        if len(rows) != top.n_residues or any(r.code != row["UnP_seq"] for r, row in zip(top.residues, rows)):
            raise ValueError(f"ATLAS sequence mismatch in {mapping}")

        cache = Path(os.environ.get("ATLAS_CRYSTAL_DIR", DEFAULT_OUT_DIR / "crystals"))
        crystal = cache / f"{accession.upper()}.pdb"
        if not crystal.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with urlopen(f"https://files.rcsb.org/download/{crystal.name}", timeout=30) as response:
                data = response.read()
            if b"\nATOM  " not in data:
                raise ValueError(f"Invalid RCSB response for {crystal.name}")
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, crystal)

        # For alternate locations, use the coordinates with the highest positive occupancy.
        sites = {}
        for line in crystal.read_text().splitlines():
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM  ") or line[21] != chain:
                continue
            key = (line[22:27].strip(), line[12:16].strip())
            occupancy = float(line[54:60])
            if occupancy > 0 and (key not in sites or occupancy > sites[key][0]):
                sites[key] = (occupancy, line[17:20], [float(line[i:i+8]) for i in (30, 38, 46)])
        xyz = np.full((top.n_atoms, 3), np.nan)
        for atom in top.atoms:
            row = rows[atom.residue.index]
            site = sites.get((row["PDB_num"], atom.name))
            if row["gap"] == "0" and site and site[1] == atom.residue.name:
                xyz[atom.index] = site[2]
        return xyz


    crystal = _crystal_coordinates(Path(pdb_path), top)
    atom_types, constants = _force_field_parameters()
    residues = charmm_resnames(top)
    for a, b in top.bonds:
        if a.name == b.name == "SG":
            residues[a.residue.index] = residues[b.residue.index] = "CYS2"

    def atom_type(atom):
        index = atom.residue.index
        residue = residues[index]
        name = atom.name
        if index == 0 and name == "N":
            return "NP" if residue == "PRO" else "NH3"
        if index == top.n_residues - 1 and name in ("C", "O", "OXT"):
            return "CC" if name == "C" else "OC"
        if residue == "ILE" and name == "CD1":
            name = "CD"
        return atom_types[residue, name]

    # Use only topology bonds whose two heavy atoms resolve in the crystal.
    eligible = set(top.select("not element H")) & set(np.flatnonzero(np.isfinite(crystal).all(axis=1)))
    bonds = [(a, b) for a, b in top.bonds if a.index in eligible and b.index in eligible]
    if not bonds:
        raise ValueError(f"No crystal-matched heavy bonds for {pdb_path}")
    left, right = np.array([(a.index, b.index) for a, b in bonds]).T
    reference = np.linalg.norm(crystal[left] - crystal[right], axis=1)
    force = np.array([constants[atom_type(a), atom_type(b)] for a, b in bonds])
    GAS_CONSTANT_KJ_PER_MOL_K = 0.00831446261815324
    TEMPERATURE_K = 300
    # With k in kJ/mol/nm², sqrt(RT/k) is in nm. Convert to Å before scoring.
    sigma_angstrom = 10 * np.sqrt(GAS_CONSTANT_KJ_PER_MOL_K * TEMPERATURE_K / force)
    cutoff = 5 * sigma_angstrom
    rates = {}
    for label, frames in trajs.items():
        delta = np.subtract(frames[:, left], frames[:, right], dtype=np.float64)
        lengths = np.linalg.norm(delta, axis=-1)
        length_rate = 100 * (np.abs(lengths - reference) > cutoff).mean(axis=1)
        # A frame with missing bond lengths has an undefined outlier percentage.
        length_rate[~np.isfinite(lengths).all(axis=1)] = np.nan
        rates[label] = {"thermal_bond_length_outliers_pct": length_rate}
    return rates


def all_valid(frames: np.ndarray, top: mdtraj.Topology) -> np.ndarray:
    """Per-frame heavy-atom validity for PDB-order coordinates in Å using Bondi van der Waals radii.

    The reference topology must include disulfide bonds.
    """
    heavy = top.select("not element H")
    elements = [top.atom(int(i)).element.symbol for i in heavy]
    vdw = np.array([VDW_RADII[element] for element in elements])
    cov = np.array([COVALENT_RADII[element] for element in elements])
    index = {atom: i for i, atom in enumerate(heavy)}
    bonds = [(index[a.index], index[b.index]) for a, b in top.bonds if a.index in index and b.index in index]
    a, b = np.asarray(bonds, dtype=int).reshape(-1, 2).T
    n = len(heavy)
    adjacency = csr_matrix((np.ones(len(bonds)), (a, b)), shape=(n, n))
    excluded = dijkstra(adjacency, directed=False, unweighted=True, limit=3) <= 3
    max_bond = cov[a] + cov[b] + BOND_TOLERANCE
    radius = 2 * vdw.max(initial=0.0)
    valid = np.zeros(len(frames), dtype=bool)
    for t, frame in enumerate(frames):
        xyz = frame[heavy]
        if not np.isfinite(xyz).all() or np.any(np.linalg.norm(xyz[a] - xyz[b], axis=1) > max_bond):
            continue
        i, j = cKDTree(xyz).query_pairs(radius, output_type="ndarray").T
        check = ~excluded[i, j]
        i, j = i[check], j[check]
        gap = np.linalg.norm(xyz[i] - xyz[j], axis=1) - vdw[i] - vdw[j]
        valid[t] = gap.min(initial=0.0) >= -CLASH_TOLERANCE
    return valid


def _stack(frames: list[dict]) -> dict:
    return {key: np.array([f[key] for f in frames]) for key in frames[0]}


def _score_worker(result_q, idx, attempt, pdb_path, frames_path):
    """Score one chunk of frames (loaded from frames_path) in its own process and send (idx, attempt, scores) back to the parent."""
    frames = np.load(frames_path)
    scores = AtlasScorer(pdb_path).score(frames)
    top = mdtraj.load_topology(pdb_path)
    heavy = top.select("not element H")
    for frame_scores, clash in zip(scores, molprobity_clashscores(frames[:, heavy], top.subset(heavy))):
        frame_scores["clashscore"] = clash
    result_q.put((idx, attempt, scores))


def score_trajectories(pdb_path: str, trajs: dict) -> dict:
    """Scores of {label: [T, N_pdb_atom, 3] Angstrom} frames, computed in chunks across NUM_WORKERS processes, plus each
    frame's heavy-atom validity (all_valid).

    Each chunk runs in its own spawn process. A chunk whose process dies (CHARMM aborts the process on fatal errors) or
    runs past TASK_TIMEOUT is killed and requeued, up to MAX_RETRIES times, after which scoring fails. Chunks are
    handed over as temporary .npy files: spawn pickles Process args into a pipe the child only drains after re-importing
    __main__, so passing large arrays directly blocks every proc.start() and serializes the workers. Chunks hold
    ceil(total frames / NUM_WORKERS) frames, so every worker is busy at once.
    """
    if not trajs or any(len(xyz) == 0 for xyz in trajs.values()):
        raise ValueError("Expected at least one non-seed frame per trajectory")
    chunk = -(-sum(len(xyz) for xyz in trajs.values()) // NUM_WORKERS)
    tasks = [(label, start) for label, xyz in trajs.items() for start in range(0, len(xyz), chunk)]
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    res = [None] * len(tasks)
    pending = list(range(len(tasks)))
    running = {}
    received = set()
    retries = [0] * len(tasks)
    pbar = tqdm(total=len(tasks), desc=f"{Path(pdb_path).stem} chunks")
    with tempfile.TemporaryDirectory() as tmp_dir:
        args = []
        for idx, (label, start) in enumerate(tasks):
            frames_path = os.path.join(tmp_dir, f"{idx}.npy")
            np.save(frames_path, trajs[label][start : start + chunk])
            args.append((pdb_path, frames_path))
        while pending or running:
            while pending and len(running) < NUM_WORKERS:
                idx = pending.pop(0)
                proc = ctx.Process(target=_score_worker, args=(result_q, idx, retries[idx], *args[idx]))
                proc.start()
                running[idx] = (proc, time.monotonic())
            try:
                idx, attempt, out = result_q.get(timeout=1)
                if attempt == retries[idx]:
                    res[idx] = out
                    received.add(idx)
            except queue.Empty:
                pass
            for idx, (proc, start) in list(running.items()):
                if idx in received:
                    proc.join()
                    del running[idx]
                    pbar.update(1)
                    continue
                if proc.exitcode not in (None, 0):
                    reason = f"worker died with exit code {proc.exitcode}"
                elif time.monotonic() - start > TASK_TIMEOUT:
                    reason = f"timed out after {TASK_TIMEOUT}s"
                    proc.kill()
                    proc.join()
                else:
                    continue
                del running[idx]
                label, frame = tasks[idx]
                if retries[idx] < MAX_RETRIES:
                    retries[idx] += 1
                    print(f"[trajectory_phys] {label} frames {frame}+: {reason}; retry {retries[idx]}/{MAX_RETRIES}")
                    pending.append(idx)
                else:
                    print(f"[trajectory_phys] {label} frames {frame}+: {reason}; giving up")
                    pbar.update(1)
    pbar.close()

    if any(out is None for out in res):
        raise RuntimeError(f"Physical scoring failed after retries for {pdb_path}")
    frames = {label: [] for label in trajs}
    for (label, _), out in zip(tasks, res):
        frames[label].extend(out)
    pdb = mdtraj.load_pdb(pdb_path)
    top = pdb.topology
    top.create_disulfide_bonds(pdb.xyz[0])
    scores = {label: {**_stack(f), "all_valid": all_valid(trajs[label], top)} for label, f in frames.items()}
    try:
        rates = thermal_bond_outliers(pdb_path, top, trajs)
    except (OSError, ValueError, KeyError) as exc:
        print(f"[trajectory_phys] {pdb_path}: thermal bond metric unavailable: {exc}")
    else:
        for label, rate in rates.items():
            scores[label].update(rate)
    return scores


def hampel(x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """(Hampel median x', MAD, outlier mask) of one energy trace, ignoring NaN frames.

    x' is the centered HAMPEL_WINDOW-frame rolling median (window truncated at the ends), MAD is MAD_SCALE * median |x - x'|,
    and outliers have |x - x'| > OUTLIER_N_MAD * MAD.
    """
    half = HAMPEL_WINDOW // 2
    smooth = np.array([np.nanmedian(x[max(0, i - half) : i + half + 1]) for i in range(len(x))])
    dev = np.abs(x - smooth)
    mad = MAD_SCALE * np.nanmedian(dev)
    return smooth, mad, dev > OUTLIER_N_MAD * mad


def energy_delta(x: np.ndarray) -> float:
    """Median total energy of the last ENERGY_DELTA_FRAMES scored frames minus that of the first ENERGY_DELTA_FRAMES
    (frame 0 is never scored, so the first window starts at the first scored frame), ignoring NaN frames."""
    return np.nanmedian(x[-ENERGY_DELTA_FRAMES:]) - np.nanmedian(x[:ENERGY_DELTA_FRAMES])


def _to_result(time_ns: np.ndarray, scores: dict) -> dict:
    """One trajectory's result: frame times, per-term energies with their Hampel stats and start-to-end delta, and
    per-frame MolProbity clashscore and heavy-atom validity."""
    smooth, mad, outlier = hampel(scores["total"])
    result = {"time_ns": time_ns, "energy": {k: scores[k] for k in ("total", *ENERGY_TERMS)}}
    result.update(energy_hampel=smooth, energy_mad=mad, energy_outlier=outlier, energy_delta=energy_delta(scores["total"]))
    result.update(clashscore=scores["clashscore"], all_valid=scores["all_valid"])
    if "thermal_bond_length_outliers_pct" in scores:
        result["thermal_bond_length_outliers_pct"] = scores["thermal_bond_length_outliers_pct"]
    return result


def score_md_system(atlas_dir: str, system: str) -> tuple[dict, dict]:
    """Results of the 3 ATLAS replicates, subsampled to 1 ns without frame 0, and their PDB-order Angstrom frames."""
    pdb_path = _atlas_pdb_path(atlas_dir, system)
    trajs, times = {}, {}
    for rep in REPLICATES:
        traj = mdtraj.load(_atlas_xtc_path(atlas_dir, system, rep), top=pdb_path)
        if traj.n_frames < 2 or not np.isfinite(traj.timestep) or traj.timestep <= 0:
            raise ValueError(f"{system} {rep} needs two frames with a positive timestep")
        stride = max(1, round(FRAME_SPACING_PS / traj.timestep))
        traj = traj[::stride][1:]
        trajs[rep] = traj.xyz * 10.0
        times[rep] = traj.time / 1000.0
    scores = score_trajectories(pdb_path, trajs)
    return {rep: _to_result(times[rep], scores[rep]) for rep in REPLICATES}, trajs


def _deep_update(d: dict, u: Mapping) -> dict:
    for k, v in u.items():
        if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
            _deep_update(d[k], v)
        else:
            d[k] = v
    return d


def build_trainer(systems: list[str]) -> AF3Trainer:
    """Eval-mode AF3Trainer whose test set holds only the requested ATLAS systems (looked up across the split CSVs)."""
    configs_base["triangle_attention"] = os.environ.get("TRIANGLE_ATTENTION", "cuequivariance")
    configs_base["triangle_multiplicative"] = os.environ.get("TRIANGLE_MULTIPLICATIVE", "cuequivariance")
    arg_str = parse_sys_args()
    model_name = parse_configs({**configs_base, "data": data_configs}, arg_str=arg_str, fill_required_with_null=True).model_name
    base_configs = _deep_update({**configs_base, "data": data_configs}, model_configs[model_name])
    configs = parse_configs(configs=base_configs, arg_str=arg_str, fill_required_with_null=True)
    base_info = getattr(configs.data, configs.data.test_sets[0]).base_info
    split_dir = os.path.dirname(base_info.indices_fpath)
    splits = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(split_dir, "atlas_*.csv")))])
    rows = pd.concat([splits[splits["name"] == s].head(1) for s in systems])
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as csv_file:
        rows.to_csv(csv_file.name, index=False)
        with configs.data.unlocked():
            base_info.indices_fpath = csv_file.name
        with configs.unlocked():
            configs.eval_only = True
        trainer = AF3Trainer(configs)
    trainer.model.eval()
    return trainer


def rollout_system(trainer: AF3Trainer, ds, system: str, sys_out_dir: Path, force_rollout: bool) -> tuple[dict, dict]:
    """N_ROLLOUTS rollouts, batched as N_sample, of ROLLOUT_LENGTH_NS at TIME_INTERVAL_NS spacing from the system's ATLAS frame 0.

    Returns ({G label: [T, N_atom, 3] Angstrom}, the dataset item); each rollout is cached as coords_<label>.npy and
    reused when checkpoint, inputs, rollout settings and shapes match.
    """
    n_frames = round(ROLLOUT_LENGTH_NS / TIME_INTERVAL_NS) + 1
    data = ds[next(i for i, name in enumerate(ds.traj_name_list) if _protein_stem(name) == system)]
    ifd = copy.copy(data["input_feature_dict"])
    ifd["frame0_coordinate"] = data["label_dict"]["coordinate_0"]
    ifd["frame0_coordinate_mask"] = data["label_dict"]["coordinate_mask"]
    ifd = to_device(ifd, trainer.device)
    with trainer.configs.unlocked():
        trainer.configs.total_len = n_frames
        trainer.configs.time_interval = TIME_INTERVAL_NS
        trainer.configs.sample_diffusion.N_sample = N_ROLLOUTS
    def generate():
        with torch.no_grad():
            pred = trainer._infer_forward(ifd, mode="inference", cache_key=system)
        return pred["coordinate"].transpose(0, 1).float().cpu().numpy()

    coords = cached_rollouts(trainer, data, sys_out_dir, GENERATED, n_frames,
                             TIME_INTERVAL_NS, force_rollout, generate)
    print(f"[trajectory_phys] {system}: rolled out {N_ROLLOUTS} x {len(coords[GENERATED[0]])} frames")
    torch.cuda.empty_cache()
    return coords, data


def model_to_pdb_indices(pdb_top: app.Topology, data: dict) -> tuple[np.ndarray, np.ndarray]:
    """(model atom index, PDB atom index) pairs matched on (resSeq, resname, atom name).

    Raises if the model omits a PDB heavy atom.
    """
    ifd = data["input_feature_dict"]
    atom_to_token = ifd["atom_to_token_idx"].cpu().numpy()
    atom_names = _decode_atom_names(ifd["ref_atom_name_chars"])
    res_idx = ifd["residue_index"].cpu().numpy()
    resnames = _decode_restype(ifd["restype"])
    key_to_index = {(int(a.residue.id), a.residue.name, a.name): a.index for a in pdb_top.atoms()}
    model_idx, pdb_idx = [], []
    for i in np.nonzero(data["label_dict"]["coordinate_mask"].bool().cpu().numpy())[0]:
        tok = atom_to_token[i]
        j = key_to_index.get((int(res_idx[tok]), resnames[tok], atom_names[i]))
        if j is not None:
            model_idx.append(i)
            pdb_idx.append(j)
    missing = {a.index for a in pdb_top.atoms() if a.element.symbol != "H"} - set(pdb_idx)
    if missing:
        atoms = list(pdb_top.atoms())
        raise ValueError(f"generated frames lack PDB heavy atoms: {[str(atoms[i]) for i in sorted(missing)]}")
    return np.array(model_idx), np.array(pdb_idx)


def score_generated_system(trainer, ds, system: str, sys_out_dir: Path, force_rollout: bool) -> tuple[dict, dict]:
    """Results of the rollouts without frame 0 and their PDB-order Angstrom frames (hydrogen slots zero until rebuilt).

    Heavy atoms are placed into the ATLAS PDB atom order; the topology (including disulfide bonds) comes from that PDB.
    """
    coords, data = rollout_system(trainer, ds, system, sys_out_dir, force_rollout)
    pdb_path = _atlas_pdb_path(trainer.atlas_dir, system)
    pdb_top = app.PDBFile(pdb_path).topology
    model_idx, pdb_idx = model_to_pdb_indices(pdb_top, data)
    trajs = {}
    for label in GENERATED:
        trajs[label] = np.zeros((len(coords[label]) - 1, pdb_top.getNumAtoms(), 3), dtype=coords[label].dtype)
        trajs[label][:, pdb_idx] = coords[label][1:, model_idx]
    scores = score_trajectories(pdb_path, trajs)
    return {label: _to_result(np.arange(1, len(trajs[label]) + 1) * TIME_INTERVAL_NS, scores[label]) for label in GENERATED}, trajs


def summarize(result: dict) -> dict:
    """System metrics: energy MAD (raw, unscaled median |x - median(x)| about each trajectory's overall median, averaged
    over trajectories), energy delta (|energy_delta| averaged over trajectories), pooled Hampel energy outlier %, and
    mean MolProbity clashscore over all frames, and val_all, the % of all frames that pass all_valid."""
    valid = np.concatenate([~np.isnan(v["energy"]["total"]) for v in result.values()])
    outliers = np.concatenate([v["energy_outlier"] for v in result.values()])
    raw_mad = [np.nanmedian(np.abs(x - np.nanmedian(x))) for x in (v["energy"]["total"] for v in result.values())]
    summary = {
        "energy_mad_kJ": np.mean(raw_mad),
        "energy_delta_kJ": np.mean([abs(v["energy_delta"]) for v in result.values()]),
        "energy_outlier_pct": 100.0 * outliers.sum() / valid.sum(),
    }
    summary["clashscore"] = np.nanmean(np.concatenate([v["clashscore"] for v in result.values()]))
    summary["val_all"] = 100.0 * np.concatenate([v["all_valid"] for v in result.values()]).mean()
    key = "thermal_bond_length_outliers_pct"
    if all(key in v for v in result.values()):
        summary[key] = np.mean([np.mean(v[key]) for v in result.values()])
    return summary


def write_metrics_csv(out_root: Path, systems: list[str]) -> None:
    """metrics.csv in out_root: the summary of every requested system with an energy.json, then their mean."""
    rows = {}
    for system in systems:
        path = out_root / system / "energy.json"
        if path.exists():
            rows[system] = json.loads(path.read_text())["summary"]
    columns = ["energy_mad_kJ", "energy_delta_kJ", "energy_outlier_pct", "clashscore", "val_all"]
    if any("thermal_bond_length_outliers_pct" in row for row in rows.values()):
        columns.append("thermal_bond_length_outliers_pct")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    df.loc["mean"] = df.mean()
    key = "thermal_bond_length_outliers_pct"
    if key in df and (len(rows) != len(systems) or df[key].isna().any()):
        df.loc["mean", key] = np.nan
    df.to_csv(out_root / "metrics.csv", index_label="system", float_format="%.4f")
    print(f"[trajectory_phys] wrote {out_root / 'metrics.csv'}:\n{df.to_string(float_format='%.3f')}")


def main() -> None:
    use_ckpt = any(arg.startswith("--load_checkpoint_path") for arg in sys.argv)
    out_dir = Path(_pop_arg("out_dir") or DEFAULT_OUT_DIR)
    force_rollout = _pop_flag("force_rollout")
    systems = [s.strip() for s in _pop_arg("systems").split(",") if s.strip()]
    atlas_dir = data_configs["atlas_test"]["base_info"]["data_root"]
    if use_ckpt:
        trainer = build_trainer(systems)
        ds = next(iter(trainer.eval_datasets.values()))
        seed_everything(seed=trainer.configs.seed, deterministic=trainer.configs.deterministic)
        ckpt = Path(trainer.configs.load_checkpoint_path)
        out_root = out_dir / (f"{ckpt.parent.parent.name}_{ckpt.stem}" if ckpt.parent.name == "checkpoints" else ckpt.stem)
    else:
        out_root = out_dir / "atlas"

    completed = []
    failures = []
    for system in systems:
        sys_out_dir = out_root / system
        sys_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[trajectory_phys] {system}: starting")
        try:
            if use_ckpt:
                result, _ = score_generated_system(trainer, ds, system, sys_out_dir, force_rollout)
            else:
                result, _ = score_md_system(atlas_dir, system)
            _write_json(sys_out_dir / "energy.json", {"summary": summarize(result), "trajectories": result})
            completed.append(system)
            print(f"[trajectory_phys] {system}: wrote outputs to {sys_out_dir}")
        except Exception as e:  # noqa: BLE001 - one bad system must not kill the run
            import traceback

            traceback.print_exc()
            failures.append((system, str(e)))

    write_metrics_csv(out_root, completed)
    if failures:
        print("[trajectory_phys] failures:")
        for system, msg in failures:
            print(f"  {system}: {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
