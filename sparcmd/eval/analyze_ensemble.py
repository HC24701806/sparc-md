# Modified from https://github.com/bjing2016/alphaflow/blob/master/scripts/analyze_ensembles.py
import os
import mdtraj
import numpy as np
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import multiprocessing as mp
import queue
import time

NUM_WORKERS = min(32, os.cpu_count() or 32)
TASK_TIMEOUT = 1200
MAX_RETRIES = 5
ACF_LAGS = (6, 12, 24)
NUM_PCS = 32
CORRELATION_N_PCS = 16


def get_pca(xyz):
    traj_reshaped = xyz.reshape(xyz.shape[0], -1)
    pca = PCA(n_components=min(traj_reshaped.shape))
    coords = pca.fit_transform(traj_reshaped)
    return pca, coords

def autocorrelation(ca_traj, ref):
    """
    ACF_LAGS frames: mean over CA coordinates of E_l[(x_l - mu)(x_{l+lag} - mu)] / sigma^2.
    ca_traj is a time-ordered CA trajectory, superposed onto the CA frame `ref`; mu and sigma^2 come from ca_traj itself.
    """
    ca_traj.superpose(ref)
    x = ca_traj.xyz.reshape(ca_traj.n_frames, -1).astype(np.float64)
    return _acf_scores(x - x.mean(0))

def _acf_scores(x):
    """Average normalized autocorrelation over centered features."""
    variance = x.var(0)
    active = variance > 0
    if not active.any():
        return np.full(len(ACF_LAGS), np.nan)
    x = x[:, active]
    return np.array([
        np.mean((x[:-lag] * x[lag:]).mean(0) / variance[active])
        if len(x) > lag else np.nan for lag in ACF_LAGS
    ])

def _inv_sqrt(c):
    w, v = np.linalg.eigh(c)
    keep = w > np.finfo(w.dtype).eps * len(w) * w.max()
    return (v[:, keep] / np.sqrt(w[keep])) @ v[:, keep].T

def _project_pcs(ca_traj, ref, pca):
    """Align one run and center its projections onto the reference PCs."""
    ca_traj.superpose(ref)
    x = ca_traj.xyz.reshape(ca_traj.n_frames, -1).astype(np.float64)
    pcs = x @ pca.components_[:NUM_PCS].T
    return pcs - pcs.mean(0)

def vamp2(x):
    """Compute VAMP-2 scores at each lag from centered features."""
    scores = []
    for lag in ACF_LAGS:
        if len(x) <= lag:
            scores.append(np.nan)
            continue
        x0, xt = x[:-lag], x[lag:]
        k = _inv_sqrt(x0.T @ x0) @ (x0.T @ xt) @ _inv_sqrt(xt.T @ xt)
        scores.append(np.sum(k ** 2))
    return np.array(scores)

def get_rmsds(traj1, traj2, broadcast=False):
    n_atoms = traj1.shape[1]
    traj1 = traj1.reshape(traj1.shape[0], n_atoms * 3)
    traj2 = traj2.reshape(traj2.shape[0], n_atoms * 3)
    if broadcast:
        traj1, traj2 = traj1[:,None], traj2[None]
    distmat = np.square(traj1 - traj2).sum(-1)**0.5 / n_atoms**0.5 * 10
    return distmat

def condense_sidechain_sasas(sasas, top):
    assert top.n_residues > 1

    if top.n_atoms != sasas.shape[1]:
        raise ValueError(
            f"The number of atoms in top ({top.n_atoms}) didn't match the "
            f"number of SASAs provided ({sasas.shape[1]}). Make sure you "
            f"computed atom-level SASAs (mode='atom') and that you've passed "
            "the correct topology file and array of SASAs"
        )

    sc_mask = np.array([a.name not in ['CA', 'C', 'N', 'O', 'OXT'] for a in top.atoms])
    res_id = np.array([a.residue.index for a in top.atoms])
    
    rsd_sasas = np.zeros((sasas.shape[0], top.n_residues), dtype='float32')

    for i in range(top.n_residues):
        rsd_sasas[:, i] = sasas[:, sc_mask & (res_id == i)].sum(1)
    return rsd_sasas

def sasa_mi(sasa): 
    N, L = sasa.shape
    joint_probs = np.zeros((L, L, 2, 2))

    joint_probs[:,:,1,1] = (sasa[:,:,None] & sasa[:,None,:]).mean(0)
    joint_probs[:,:,1,0] = (sasa[:,:,None] & ~sasa[:,None,:]).mean(0)
    joint_probs[:,:,0,1] = (~sasa[:,:,None] & sasa[:,None,:]).mean(0)
    joint_probs[:,:,0,0] = (~sasa[:,:,None] & ~sasa[:,None,:]).mean(0)

    marginal_probs = np.stack([1-sasa.mean(0), sasa.mean(0)], -1)
    indep_probs = marginal_probs[None,:,None,:] * marginal_probs[:,None,:,None]
    mi = np.nansum(joint_probs * np.log(joint_probs / indep_probs), (-1, -2))
    mi[np.arange(L), np.arange(L)] = 0
    return mi

       
def get_mean_covar(xyz):
    mean = xyz.mean(0)
    xyz = xyz - mean
    covar = (xyz[...,None] * xyz[...,None,:]).mean(0)
    return mean, covar


def covariance_distance(ref, generated):
    """Per-atom Gaussian W2 covariance term for positive semidefinite matrices."""
    ref = ref.astype(np.float64)
    generated = generated.astype(np.float64)
    values, vectors = np.linalg.eigh(ref)
    root = (vectors * np.sqrt(values.clip(min=0))[:, None, :]) @ vectors.swapaxes(-1, -2)
    cross = np.linalg.eigvalsh(root @ generated @ root)
    squared = np.trace(ref + generated, axis1=1, axis2=2) - 2 * np.sqrt(cross.clip(min=0)).sum(-1)
    return np.sqrt(squared.clip(min=0))


def get_wasserstein(distmat, p=2):
    assert distmat.shape[0] == distmat.shape[1]
    distmat = distmat ** p
    row_ind, col_ind = linear_sum_assignment(distmat)
    return distmat[row_ind, col_ind].mean() ** (1/p)

# Processes available to this analysis worker for frame-parallel SASA (set by the worker).
_SASA_PROCS = 1


_SASA_WARMUP = 8


def _sasa_chunk(job):
    traj, n_warmup = job
    return mdtraj.shrake_rupley(traj, probe_radius=0.28)[n_warmup:]


def shrake_rupley(traj):
    """``mdtraj.shrake_rupley(traj, probe_radius=0.28)``, split over frames into forked processes.

    Used when OpenMP is single-threaded (OMP_NUM_THREADS=1, as exported by torchrun), where the
    serial SASA call is otherwise most of the analysis time. mdtraj's kernel does not reset its
    per-thread area buffer between frames, so each frame carries a last-bit residue of the frames
    before it; every chunk therefore re-processes the ``_SASA_WARMUP`` preceding frames first.
    Values match the serial call except for occasional last-bit differences (the reported metrics
    are unchanged or move by ~1e-6). Set SPARCMD_SERIAL_SASA=1 to use the single serial call.
    """
    n = min(_SASA_PROCS, traj.n_frames // 32)
    if n <= 1 or os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("SPARCMD_SERIAL_SASA") == "1":
        return mdtraj.shrake_rupley(traj, probe_radius=0.28)
    jobs = []
    for c in np.array_split(np.arange(traj.n_frames), n):
        start = max(0, int(c[0]) - _SASA_WARMUP)
        jobs.append((traj[start:int(c[-1]) + 1], int(c[0]) - start))
    with mp.get_context("fork").Pool(n) as pool:
        return np.concatenate(pool.map(_sasa_chunk, jobs), axis=0)

def align_tops(top1, top2):
    """Match ATLAS atoms in reference order, as in LongMD."""
    indices = {repr(atom): atom.index for atom in top2.atoms}
    pairs = [(a.index, indices[repr(a)]) for a in top1.atoms if repr(a) in indices]
    if not pairs:
        raise ValueError("No shared atoms between reference and generated topology")
    ref, generated = zip(*pairs)
    return list(ref), list(generated)


def temporal_run(traj, reference, *, subsample=False):
    _, indices = align_tops(reference.top, traj.top)
    if len(indices) != reference.n_atoms:
        raise ValueError("Temporal trajectory is missing reference C-alpha atoms")
    if subsample:
        if traj.n_frames < 2 or not np.isfinite(traj.timestep) or traj.timestep <= 0:
            raise ValueError("Expected a positive reference timestep and at least two frames")
        stride = max(1, round(1000 / traj.timestep))
        return traj.atom_slice(indices)[::stride]
    return traj.atom_slice(indices)


def analyze_one(
    name,
    atlas_dir,
    aftraj_aa,
    bb_only=False,
    ca_only=False,
    distribution_metrics_only=False,
    rollouts=None,
):
    """Score a generated ensemble against ATLAS reference replicates."""
    try:
        out = {}
        name = name[:-1] + name[-1].upper()
        ref_aa = mdtraj.load(f'{atlas_dir}/{name}/protein/{name}.pdb')
        topfile = f'{atlas_dir}/{name}/protein/{name}.pdb'
        reps = [mdtraj.load(f'{atlas_dir}/{name}/protein/{name}_prod_{rep}_fit.xtc', top=topfile) for rep in ('R1', 'R2', 'R3')]
        traj_aa = reps[0] + reps[1] + reps[2]
        if distribution_metrics_only:
            del reps

        traj_aa.atom_slice([a.index for a in traj_aa.top.atoms if a.element.symbol != 'H'], True)
        ref_aa.atom_slice([a.index for a in ref_aa.top.atoms if a.element.symbol != 'H'], True)
        aftraj_aa.atom_slice([a.index for a in aftraj_aa.top.atoms if a.element.symbol != 'H'], True)

        if bb_only:
            aftraj_aa.atom_slice([a.index for a in aftraj_aa.top.atoms if a.name in ['CA', 'C', 'N', 'O', 'OXT']], True)
        elif ca_only:
            aftraj_aa.atom_slice([a.index for a in aftraj_aa.top.atoms if a.name == 'CA'], True)
        
        refmask, afmask = align_tops(traj_aa.top, aftraj_aa.top)
        traj_aa.atom_slice(refmask, True)
        ref_aa.atom_slice(refmask, True)
        aftraj_aa.atom_slice(afmask, True)
        out['refmask'] = refmask
        np.random.seed(137)
        RAND1 = np.random.randint(0, traj_aa.n_frames, aftraj_aa.n_frames)
        RAND2 = np.random.randint(0, traj_aa.n_frames, aftraj_aa.n_frames)
        RAND1K = np.random.randint(0, traj_aa.n_frames, 1000)
            
        traj_aa.superpose(ref_aa)
        aftraj_aa.superpose(ref_aa)

        out['ca_mask'] = ca_mask = [a.index for a in traj_aa.top.atoms if a.name == 'CA']
        traj = traj_aa.atom_slice(ca_mask, False)
        ref = ref_aa.atom_slice(ca_mask, False)
        aftraj = aftraj_aa.atom_slice(ca_mask, False)
        
        traj.superpose(ref)
        aftraj.superpose(ref)

        n_atoms = aftraj.n_atoms

        ref_pca, ref_coords = get_pca(traj.xyz)
        af_coords_ref_pca = ref_pca.transform(aftraj.xyz.reshape(aftraj.n_frames, -1))
        seed_coords_ref_pca = ref_pca.transform(ref.xyz.reshape(1, -1))
        
        af_pca, af_coords = get_pca(aftraj.xyz)
        ref_coords_af_pca = af_pca.transform(traj.xyz.reshape(traj.n_frames, -1))
        seed_coords_af_pca = af_pca.transform(ref.xyz.reshape(1, -1))
        
        joint_pca, _ = get_pca(np.concatenate([traj[RAND1].xyz, aftraj.xyz]))
        af_coords_joint_pca = joint_pca.transform(aftraj.xyz.reshape(aftraj.n_frames, -1))
        ref_coords_joint_pca = joint_pca.transform(traj.xyz.reshape(traj.n_frames, -1))
        seed_coords_joint_pca = joint_pca.transform(ref.xyz.reshape(1, -1))
        
        if not distribution_metrics_only:
            out['ref_variance'] = ref_pca.explained_variance_ / n_atoms * 100
            out['af_variance'] = af_pca.explained_variance_ / n_atoms * 100
            out['joint_variance'] = joint_pca.explained_variance_ / n_atoms * 100
            out['af_rmsf'] = mdtraj.rmsf(aftraj_aa, ref_aa) * 10
            out['ref_rmsf'] = mdtraj.rmsf(traj_aa, ref_aa) * 10
        
        ref_mean, ref_covar = get_mean_covar(traj_aa[RAND1K].xyz)
        af_mean, af_covar = get_mean_covar(aftraj_aa.xyz)
        out['emd_mean'] = (np.square(ref_mean - af_mean).sum(-1) ** 0.5) * 10
        out['emd_var'] = covariance_distance(ref_covar, af_covar) * 10

        if not distribution_metrics_only:
            sasa_thresh = 0.02
            af_sasa = shrake_rupley(aftraj_aa)
            af_sasa = condense_sidechain_sasas(af_sasa, aftraj_aa.top)
            ref_sasa = shrake_rupley(traj_aa[RAND1K])
            ref_sasa = condense_sidechain_sasas(ref_sasa, traj_aa.top)
            crystal_sasa = mdtraj.shrake_rupley(ref_aa, probe_radius=0.28)
            out['crystal_sasa'] = condense_sidechain_sasas(crystal_sasa, ref_aa.top)

            out['ref_sa_prob'] = (ref_sasa > sasa_thresh).mean(0)
            out['af_sa_prob'] = (af_sasa > sasa_thresh).mean(0)
            out['ref_mi_mat'] = sasa_mi(ref_sasa > sasa_thresh)
            out['af_mi_mat'] = sasa_mi(af_sasa > sasa_thresh)

            ref_distmat = np.linalg.norm(traj[RAND1].xyz[:,None,:] - traj[RAND1].xyz[:,:,None], axis=-1)
            af_distmat = np.linalg.norm(aftraj.xyz[:,None,:] - aftraj.xyz[:,:,None], axis=-1)

            out['ref_contact_prob'] = (ref_distmat < 0.8).mean(0)
            out['af_contact_prob'] = (af_distmat < 0.8).mean(0)
            out['crystal_distmat'] = np.linalg.norm(ref.xyz[0,None,:] - ref.xyz[0,:,None], axis=-1)

            out['ref_mean_pairwise_rmsd'] = get_rmsds(traj[RAND1].xyz, traj[RAND2].xyz, broadcast=True).mean()
            out['af_mean_pairwise_rmsd'] = get_rmsds(aftraj.xyz, aftraj.xyz, broadcast=True).mean()

            out['ref_rms_pairwise_rmsd'] = np.square(get_rmsds(traj[RAND1].xyz, traj[RAND2].xyz, broadcast=True)).mean() ** 0.5
            out['af_rms_pairwise_rmsd'] = np.square(get_rmsds(aftraj.xyz, aftraj.xyz, broadcast=True)).mean() ** 0.5

            out['ref_self_mean_pairwise_rmsd'] = get_rmsds(traj[RAND1].xyz, traj[RAND1].xyz, broadcast=True).mean()
            out['ref_self_rms_pairwise_rmsd'] = np.square(get_rmsds(traj[RAND1].xyz, traj[RAND1].xyz, broadcast=True)).mean() ** 0.5

            out['cosine_sim'] = (ref_pca.components_[0] * af_pca.components_[0]).sum()

        if not distribution_metrics_only:
            if not rollouts:
                raise ValueError("Full analysis requires time-ordered rollouts")
            n_rollout_frames = rollouts[0].n_frames
            ref_runs = [temporal_run(r, ref, subsample=True)[:n_rollout_frames] for r in reps]
            af_runs = [temporal_run(r, ref) for r in rollouts]
            for prefix, runs in (('ref', ref_runs), ('af', af_runs)):
                out[f'{prefix}_acf'] = np.stack([autocorrelation(t, ref) for t in runs])
                pcs = [_project_pcs(t, ref, ref_pca) for t in runs]
                out[f'{prefix}_vamp2'] = np.stack([vamp2(x) for x in pcs])
                leading = [x[:, :CORRELATION_N_PCS] for x in pcs]
                out[f'{prefix}_acf_pc'] = np.stack([_acf_scores(x) for x in leading])
                out[f'{prefix}_vamp2_pc'] = np.stack([vamp2(x) for x in leading])
        

        def get_emd(ref_coords1, ref_coords2, af_coords, seed_coords, K=None):
            if len(ref_coords1.shape) == 3:
                ref_coords1 = ref_coords1.reshape(ref_coords1.shape[0], -1)
                ref_coords2 = ref_coords2.reshape(ref_coords2.shape[0], -1)
                af_coords = af_coords.reshape(af_coords.shape[0], -1)
                if seed_coords is not None:
                    seed_coords = seed_coords.reshape(seed_coords.shape[0], -1)
            if K is not None:
                ref_coords1 = ref_coords1[:,:K]
                ref_coords2 = ref_coords2[:,:K]
                af_coords = af_coords[:,:K]
                if seed_coords is not None:
                    seed_coords = seed_coords[:,:K]

            if distribution_metrics_only:
                distmat = np.square(ref_coords1[:,None] - af_coords[None]).sum(-1)
                distmat = distmat ** 0.5 / n_atoms ** 0.5 * 10
                return {'ref|af': get_wasserstein(distmat)}

            emd = {}
            emd['ref|ref mean'] = (np.square(ref_coords1 - ref_coords1.mean(0)).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10
            
            distmat = np.square(ref_coords1[:,None] - ref_coords2[None]).sum(-1) 
            distmat = distmat ** 0.5 / n_atoms ** 0.5 * 10
            emd['ref|ref2'] = get_wasserstein(distmat)
            emd['ref mean|ref2 mean'] = np.square(ref_coords1.mean(0) - ref_coords2.mean(0)).sum() ** 0.5 / n_atoms ** 0.5 * 10
            
            distmat = np.square(ref_coords1[:,None] - af_coords[None]).sum(-1) 
            distmat = distmat ** 0.5 / n_atoms ** 0.5 * 10
            emd['ref|af'] = get_wasserstein(distmat)
            emd['ref mean|af mean'] = np.square(ref_coords1.mean(0) - af_coords.mean(0)).sum() ** 0.5 / n_atoms ** 0.5 * 10

            emd['ref|seed'] = (np.square(ref_coords1 - seed_coords).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10
            emd['ref mean|seed'] = (np.square(ref_coords1.mean(0) - seed_coords).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10

            emd['af|seed'] = (np.square(af_coords - seed_coords).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10
            emd['af|af mean'] = (np.square(af_coords - af_coords.mean(0)).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10
            emd['af mean|seed'] = (np.square(af_coords.mean(0) - seed_coords).sum(-1)).mean()**0.5 / n_atoms ** 0.5 * 10
            return emd
        
        K = 2
        out['EMD,ref'] = get_emd(ref_coords[RAND1], ref_coords[RAND2], af_coords_ref_pca, seed_coords_ref_pca, K=K)
        if not distribution_metrics_only:
            out['EMD,af2'] = get_emd(ref_coords_af_pca[RAND1], ref_coords_af_pca[RAND2], af_coords, seed_coords_af_pca, K=K)
        out['EMD,joint'] = get_emd(ref_coords_joint_pca[RAND1], ref_coords_joint_pca[RAND2], af_coords_joint_pca, seed_coords_joint_pca, K=K)
        return out 
    except Exception as e:
        print(f"Error in {name}: {e}")
        return None

def _analyze_one_worker(result_q, idx, attempt, args, sasa_procs=1):
    """Run one analysis in its own process and send (idx, attempt, result) back to the parent."""
    global _SASA_PROCS
    _SASA_PROCS = sasa_procs
    result_q.put((idx, attempt, analyze_one(*args)))

def run_analysis(
    name_to_traj,
    atlas_dir,
    bb_only=False,
    ca_only=False,
    distribution_metrics_only=False,
    name_to_rollouts=None,
    workers=NUM_WORKERS,
):
    """Score each system's in-memory generated ensemble against its ATLAS reference.

    Each system is analyzed in its own spawn process, at most NUM_WORKERS at once. A
    system whose process crashes or runs past TASK_TIMEOUT is killed and requeued, up to
    MAX_RETRIES times, after which it is dropped.

    Args:
        name_to_traj: {system_name: mdtraj.Trajectory} -- the pooled replicate
            rollouts for each system, fed directly from the model (no disk).
        atlas_dir: root holding {name}/{name}.pdb and {name}/{name}_prod_R{1,2,3}_fit.xtc.
        distribution_metrics_only: compute only RMWD (total/translation/variance)
            and the reference/joint two-component PCA Wasserstein distances.
        name_to_rollouts: {system_name: [mdtraj.Trajectory]} time-ordered rollouts
            including the seed frame, required for ACF and VAMP-2 in full evaluation.

    Returns:
        {system_name: out_dict} for the systems that scored successfully.
    """

    name_to_rollouts = name_to_rollouts or {}
    if not distribution_metrics_only and any(not name_to_rollouts.get(k) for k in name_to_traj):
        raise ValueError("Full analysis requires time-ordered rollouts for every system")
    args = [(name, atlas_dir, aftraj_aa, bb_only, ca_only, distribution_metrics_only, name_to_rollouts.get(name)) for name, aftraj_aa in name_to_traj.items()]

    # spread the cores over the concurrently running workers (used for frame-parallel SASA)
    sasa_procs = max(1, workers // max(1, len(args)))

    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    res = [None] * len(args)
    pending = list(range(len(args)))
    running = {}
    received = set()
    retries = [0] * len(args)
    pbar = tqdm(total=len(args), desc="analysis")
    while pending or running:
        while pending and len(running) < workers:
            idx = pending.pop(0)
            proc = ctx.Process(target=_analyze_one_worker, args=(result_q, idx, retries[idx], args[idx], sasa_procs))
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
            if retries[idx] < MAX_RETRIES:
                retries[idx] += 1
                print(f"Error in {args[idx][0]}: {reason}; retry {retries[idx]}/{MAX_RETRIES}")
                pending.append(idx)
            else:
                print(f"Error in {args[idx][0]}: {reason}; giving up after {MAX_RETRIES} retries")
                pbar.update(1)
    pbar.close()

    out_raw = dict(zip(name_to_traj.keys(), res))
    out = {k: v for k, v in out_raw.items() if v is not None}
    print(f"Totally {len(out)} / {len(out_raw)} structures analyzed.")
    return out
