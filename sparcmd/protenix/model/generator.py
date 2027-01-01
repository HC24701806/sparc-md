# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import math
import random
from typing import Any, Callable, Optional

import torch

from protenix.model.utils import centre_random_augmentation, uniform_random_rotation


class TrainingNoiseSampler:
    """
    Sample the noise-level of training samples.

    Args:
        p_mean (float, optional): gaussian mean. Defaults to -1.2.
        p_std (float, optional): gaussian std. Defaults to 1.5.
        sigma_data (float, optional): scale. Defaults to 16.0, but this is 1.0 in EDM.
    """

    def __init__(
        self,
        p_mean: float = -1.2,
        p_std: float = 1.5,
        sigma_data: float = 16.0,  # NOTE: in EDM, this is 1.0
    ) -> None:
        self.sigma_data = sigma_data
        self.p_mean = p_mean
        self.p_std = p_std
        print(f"train scheduler {self.sigma_data}")

    def __call__(
        self, size: torch.Size, device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        """Sampling

        Args:
            size (torch.Size): the target size
            device (torch.device, optional): target device. Defaults to torch.device("cpu").

        Returns:
            torch.Tensor: sampled noise-level
        """
        rnd_normal = torch.randn(size=size, device=device)
        noise_level = (rnd_normal * self.p_std + self.p_mean).exp() * self.sigma_data
        return noise_level


class InferenceNoiseScheduler:
    """
    Build an EDM schedule ending at zero.

    The scheduler multiplies the configured bounds s_max and s_min by
    sigma_data. The exponent rho controls the spacing between steps.
    """

    def __init__(
        self,
        s_max: float = 160.0,
        s_min: float = 4e-4,
        rho: float = 7,
        sigma_data: float = 16.0,  # NOTE: in EDM, this is 1.0
        print_init: bool = False,
    ) -> None:
        self.sigma_data = sigma_data
        self.s_max = s_max
        self.s_min = s_min
        self.rho = rho
        if print_init:
            print(f"inference scheduler {self.sigma_data}")

    def __call__(
        self,
        N_step: int = 200,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        initial_noise: Optional[float] = None,
    ) -> torch.Tensor:
        """Return N_step + 1 noise levels, including the final zero.

        initial_noise overrides the scaled starting level in angstroms.
        Omitting it uses the inference default of s_max * sigma_data.
        """
        s_max = self.s_max if initial_noise is None else initial_noise / self.sigma_data
        step_size = 1 / N_step
        step_indices = torch.arange(N_step + 1, device=device, dtype=dtype)
        t_step_list = (
            self.sigma_data
            * (
                s_max ** (1 / self.rho)
                + step_indices
                * step_size
                * (self.s_min ** (1 / self.rho) - s_max ** (1 / self.rho))
            )
            ** self.rho
        )
        if initial_noise is not None:
            # Avoid rounding the requested starting level through the EDM power law.
            t_step_list[0] = initial_noise
        # replace the last time step by 0
        t_step_list[..., -1] = 0  # t_N = 0

        return t_step_list


def sample_diffusion(
    denoise_net: Callable,
    input_feature_dict: dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    W_H: int,
    block_size: int,
    N_sample: int = 1,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
    diffusion_chunk_size: Optional[int] = None,
    inplace_safe: bool = False,
    attn_chunk_size: Optional[int] = None,
    enable_efficient_fusion: bool = False,
    ctx_noise: float = 4e-4,
    total_len: int = 50,
    time_interval: float = 5,
) -> torch.Tensor:
    """Autoregressive trajectory forecasting via diffusion sampling.

    Autoregressively generates ``total_len`` frames (including x_0)
    with temporal spacing = ``time_interval``.  Uses a sliding history
    window of size ``W_H`` and generates ``block_size`` frames per batch.

    Args:
        denoise_net (Callable): Denoising network.
        input_feature_dict (dict): Input features. ``time_interval`` is
            overridden; ``frame0_coordinate`` and
            ``frame0_coordinate_mask`` provide the conditioning structure.
        s_inputs  (torch.Tensor): [..., N_tokens, c_s_inputs]
        s_trunk   (torch.Tensor): [..., N_tokens, c_s]
        z_trunk   (torch.Tensor): [..., N_tokens, N_tokens, c_z]
        pair_z (torch.Tensor): pair feature embedding from InputFeatureEmbedder
            [..., N_tokens, N_tokens, c_z_inputs]
        p_lm (torch.Tensor): MSA embedding [..., N_tokens, c_p_lm]
        c_l (torch.Tensor): ligand embedding [..., N_tokens, c_c_l]
        noise_schedule (torch.Tensor): Decreasing noise levels [N_step + 1] ending at zero.
        N_sample (int): Number of trajectory samples to draw.
        gamma0, gamma_min, noise_scale_lambda, step_scale_eta:
            Diffusion hyper-parameters (Alg.18 in AF3).
        diffusion_chunk_size (Optional[int]): Chunk over N_sample for memory.
        inplace_safe (bool): Whether inplace ops are safe.
        attn_chunk_size (Optional[int]): Attention chunk size.
        enable_efficient_fusion (bool): Whether to enable efficient fusion.
        ctx_noise (float): Upper bound on context noise in angstroms.
        W_H (int): History window size.
        block_size (int): Generation block size.
        total_len (int): Total number of frames in final trajectory.
        time_interval (float): Temporal spacing between forecast frames.

    Returns:
        torch.Tensor: Full trajectory
            [N_total_frames, N_sample, N_atom, 3]
    """
    N_atom = input_feature_dict["atom_to_token_idx"].size(-1)
    device = s_inputs.device
    dtype = torch.float32
    coordinate_mask = input_feature_dict["frame0_coordinate_mask"]

    # ================================================================
    #  Per-chunk worker  (handles one slice of N_sample)
    # ================================================================
    def _chunk_sample_diffusion(chunk_n_sample, inplace_safe):

        # ------------------------------------------------------------
        #  Prepare x_0  (initial structure, augmented for S samples)
        # ------------------------------------------------------------
        x_init = torch.zeros(1, N_atom, 3, device=device, dtype=torch.float32)
        x_init[0] = input_feature_dict["frame0_coordinate"]
        x_init = centre_random_augmentation(
            x_input_coords=x_init,
            N_sample=chunk_n_sample,
            mask=coordinate_mask,
            s_trans=0.,
        ).to(dtype)                                 # [1, S, A, 3]
        x_0 = x_init[0].clone()                           # [S, A, 3]
        x_0[:, coordinate_mask == 0, :] = 0.

        coarse_feat_dict = {**input_feature_dict, "time_interval": time_interval}

        N_token = s_inputs.shape[-2]
        denoise_net.init_kv_cache(
            num_tokens=N_token,
            num_atoms=N_atom,
            num_samples=chunk_n_sample,
            num_tokens_per_seq=1,
            num_seqs=W_H,
            num_buffer_seqs=block_size,
            dtype=dtype,
            device=device,
            pin_sink=False,
        )

        def _write_to_cache(frame_x):
            n = frame_x.shape[0]
            t_ctx = torch.empty((n, chunk_n_sample), dtype=dtype, device=device).uniform_(4e-4, ctx_noise)
            x_ctx = frame_x + t_ctx[..., None, None] * torch.randn_like(frame_x)
            with torch.no_grad():
                denoise_net(
                    x_noisy=x_ctx,
                    t_hat_noise_level=t_ctx,
                    input_feature_dict=coarse_feat_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    pair_z=pair_z,
                    p_lm=p_lm,
                    c_l=c_l,
                    chunk_size=attn_chunk_size,
                    inplace_safe=inplace_safe,
                    enable_efficient_fusion=enable_efficient_fusion,
                    causal_mask=None,
                    use_kv_cache=True,
                    kv_cache_write=True,
                )

        _write_to_cache(x_0[None])

        # ============================================================
        #  Autoregressive Forecasting
        # ============================================================
        X_C = [x_0]                                        # list of [S, A, 3]

        def _edm_step(frame_x, c_tau_last, c_tau):
            gamma = torch.where(c_tau > gamma_min, gamma0, 0.0)
            t_hat = c_tau_last * (gamma + 1.0)
            d_sigma = torch.sqrt(t_hat.float() ** 2 - c_tau_last.float() ** 2)
            noise = d_sigma[:, None, None, None] * torch.randn_like(frame_x)
            x_noisy = frame_x + noise_scale_lambda * noise
            # one noise level for every frame and sample of the step, passed broadcast (stride 0)
            t_hat_all = t_hat[:1, None].expand(t_hat.shape[0], chunk_n_sample)
            x_denoised = denoise_net(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat_all,
                input_feature_dict=coarse_feat_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=attn_chunk_size,
                inplace_safe=inplace_safe,
                enable_efficient_fusion=enable_efficient_fusion,
                causal_mask=None,
                use_kv_cache=W_H > 1,
                kv_cache_write=False,
            ).to(dtype)
            delta = (x_noisy - x_denoised) / t_hat[:, None, None, None]
            dt = c_tau - t_hat
            return x_noisy + step_scale_eta * dt[:, None, None, None] * delta
        
        idx = 0
        while idx < total_len - 1:
            n_gen = block_size
            x_gen = noise_schedule[0] * torch.randn(
                n_gen, chunk_n_sample, N_atom, 3,
                device=device, dtype=dtype,
            )
            for c_tau_last, c_tau in zip(noise_schedule[:-1], noise_schedule[1:]):
                c_tau_last = c_tau_last.expand(n_gen)
                c_tau = c_tau.expand(n_gen)
                x_gen = _edm_step(x_gen, c_tau_last, c_tau)
            clean_block = x_gen.clone()
            clean_block[:, :, coordinate_mask == 0, :] = 0.
            _write_to_cache(clean_block)
            X_C.extend(x_gen.unbind(dim=0))
            idx += n_gen

        denoise_net.reset_kv_cache()
        X_C_tensor = torch.stack(X_C, dim=0)              # [Lc, S, A, 3]
        return X_C_tensor[:total_len]

    # ================================================================
    #  Optional chunking over N_sample
    # ================================================================
    with conditioning_cache(denoise_net, dedup_uniform_t=True):
        if diffusion_chunk_size is None:
            return _chunk_sample_diffusion(N_sample, inplace_safe=inplace_safe)

        parts = []
        n_chunks = math.ceil(N_sample / diffusion_chunk_size)
        for i in range(n_chunks):
            cs = (
                diffusion_chunk_size
                if i < n_chunks - 1
                else N_sample - i * diffusion_chunk_size
            )
            parts.append(
                _chunk_sample_diffusion(cs, inplace_safe=inplace_safe)
            )
        return torch.cat(parts, dim=1)  # concatenate along sample dimension


def conditioning_cache(denoise_net: Callable, **kwargs: Any):
    """Grad-free forwards inside this scope may reuse pair-conditioning-only quantities
    (see DiffusionModule.conditioning_cache); a no-op for other denoisers."""
    scope = getattr(denoise_net, "conditioning_cache", None)
    return scope(**kwargs) if scope is not None else contextlib.nullcontext()


def prepare_training_coordinates(label_dict: dict[str, Any], N_sample: int) -> torch.Tensor:
    """Jointly augment trajectory coordinates from frame zero."""
    dtype = label_dict["coordinate"].dtype
    traj_len = label_dict["traj_len"]
    traj = [label_dict[f"coordinate_{i}"] for i in range(traj_len)]
    x_original = torch.stack(traj, dim=0)

    num_windows = x_original.shape[1]
    # [num_windows, N_atom, 1]; padded atoms (multi-system batch) are excluded from the center and zeroed
    atom_mask = label_dict["atom_pad_mask"] if "atom_pad_mask" in label_dict else torch.ones_like(x_original[0, :, :, 0])
    atom_mask = atom_mask.to(dtype)[..., None]

    gt_augmented = []
    for i in range(num_windows):
        center = (x_original[0, i] * atom_mask[i]).sum(dim=-2, keepdim=True) / atom_mask[i].sum()
        rotation = uniform_random_rotation(N_sample=1).to(device=x_original.device, dtype=dtype)[0]
        aug_b = torch.matmul(x_original[:, i] - center, rotation.transpose(-1, -2)) * atom_mask[i]
        aug_b = aug_b.unsqueeze(1).repeat_interleave(N_sample, dim=1)
        gt_augmented.append(aug_b)

    x_gt_augment = torch.cat(gt_augmented, dim=1)
    return x_gt_augment


def make_causal_mask(N_frame: int, W_H: int, block_size: int, device, n_parallel: int = 2):
    """Construct sparse right-aligned block-wise causal mask."""
    frame_idxs = torch.arange(n_parallel * N_frame, device=device)
    rev_frame_idxs = n_parallel * N_frame - 1 - frame_idxs
    chunk_frame_idxs = frame_idxs // n_parallel
    chunk_rev_frame_idxs = rev_frame_idxs // n_parallel
    chunk_frame_idx_res = frame_idxs % n_parallel

    rev_blocks = chunk_rev_frame_idxs // block_size
    block_mask = rev_blocks[:, None] > rev_blocks[None, :]

    block_starts = (N_frame - (rev_blocks + 1) * block_size).clamp(min=0)
    hist_mask = chunk_frame_idxs[None, :] < (block_starts - W_H)[:, None]

    diag_chunk_mask = (rev_blocks[:, None] == rev_blocks[None, :]) & (chunk_frame_idx_res[:, None] != chunk_frame_idx_res[None, :])
    gt_mask = (rev_blocks[:, None] < rev_blocks[None, :]) & (chunk_frame_idx_res[None, :] != n_parallel - 1)

    causal_mask = block_mask | hist_mask | diag_chunk_mask | gt_mask
    return causal_mask


def sample_diffusion_teacher_forcing(
    noise_sampler: TrainingNoiseSampler,
    denoise_net: Callable,
    label_dict: dict[str, Any],
    input_feature_dict: dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    W_H: int,
    block_size: int,
    ctx_noise: float = 4e-4,
    block_p: float = 0.0,
    N_sample: int = 1,
    use_conditioning: bool = True,
    enable_efficient_fusion: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MD-trajectory teacher forcing training on the Protenix-v2 net.

    Center each window on frame zero and apply one shared random rotation
    to all frames and samples before adding training noise.

    Args:
        noise_sampler (TrainingNoiseSampler): Sampler for training noise levels.
        denoise_net (Callable): Network that performs the denoising step.
        label_dict (dict[str, Any]): Trajectory frames, trajectory length, and
            the shared coordinate mask.
        input_feature_dict (dict[str, Any]): Input feature dictionary.
        s_inputs (torch.Tensor): [..., N_tokens, c_s_inputs]
        s_trunk (torch.Tensor): [..., N_tokens, c_s]
        z_trunk (torch.Tensor): [..., N_tokens, N_tokens, c_z]
        pair_z (torch.Tensor): [..., N_tokens, N_tokens, c_z_inputs]
        p_lm (torch.Tensor): [..., N_tokens, c_p_lm]
        c_l (torch.Tensor): [..., N_tokens, c_c_l]
        W_H (int): Maximum history length used by the causal mask.
        block_size (int): Number of frames in each temporal block.
        ctx_noise (float): Upper bound on context noise in angstroms.
        block_p (float): Probability that a block uses a single shared noise level.
        N_sample (int): Number of noise draws per window sharing one augmentation.
        use_conditioning (bool): Whether to use conditioning.
        enable_efficient_fusion (bool): Whether to use efficient fusion.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Augmented targets,
            denoised predictions, and sampled noise levels.
    """
    x_gt_augment = prepare_training_coordinates(label_dict, N_sample)
    device = x_gt_augment.device
    dtype = x_gt_augment.dtype
    N_frame, B, N_atom, _ = x_gt_augment.shape
    num_windows = B // N_sample

    x_combined = torch.stack([x_gt_augment, x_gt_augment], dim=1).view(-1, *x_gt_augment.shape[1:])

    frame_idxs = torch.arange(N_frame, device=device)
    rev_frame_idxs = N_frame - 1 - frame_idxs
    block_id = rev_frame_idxs // block_size
    n_blocks = int(block_id.max().item()) + 1

    sigma_gt = noise_sampler(size=(N_frame, num_windows), device=device).to(dtype)
    sigma_block = noise_sampler(size=(n_blocks, num_windows), device=device).to(dtype)
    choice = torch.rand((n_blocks, num_windows), device=device) < block_p
    sigma_gt = torch.where(choice[block_id], sigma_block[block_id], sigma_gt).repeat_interleave(N_sample, dim=1)
    sigma_ctx = torch.empty((N_frame, num_windows), dtype=dtype, device=device).uniform_(4e-4, ctx_noise).repeat_interleave(N_sample, dim=1)
    sigma = torch.stack([sigma_gt, sigma_ctx], dim=1).view(-1, B)

    noise_gt = torch.randn_like(x_gt_augment, dtype=dtype)
    noise_ctx = torch.randn((N_frame, num_windows, N_atom, 3), dtype=dtype, device=device).repeat_interleave(N_sample, dim=1)
    noise = torch.stack([noise_gt, noise_ctx], dim=1).view(-1, *x_gt_augment.shape[1:])
    x_combined_noisy = x_combined + noise * sigma[..., None, None]

    causal_mask = make_causal_mask(N_frame, W_H, block_size, device)

    x_denoised = denoise_net(
        x_noisy=x_combined_noisy,
        t_hat_noise_level=sigma,
        input_feature_dict=input_feature_dict,
        s_inputs=s_inputs,
        s_trunk=s_trunk,
        z_trunk=z_trunk,
        pair_z=pair_z,
        p_lm=p_lm,
        c_l=c_l,
        use_conditioning=use_conditioning,
        enable_efficient_fusion=enable_efficient_fusion,
        causal_mask=causal_mask,
        time_chunk_size=2,
    )
    return x_gt_augment[1:], x_denoised[2::2], sigma[2::2]


def diffusion_post_training(
    noise_sampler: TrainingNoiseSampler,
    denoise_net: Callable,
    label_dict: dict[str, Any],
    input_feature_dict: dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    W_H: int,
    block_size: int,
    ctx_noise: float = 4e-4,
    block_p: float = 0.0,
    N_sample: int = 1,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
    use_conditioning: bool = True,
    enable_efficient_fusion: bool = False,
    pt_log: Optional[dict[str, float]] = None,
    grad_steps: int = 0,
    grad_max_atoms: int = 5000,
    grad_frames_out: Optional[dict[str, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post-training with resampling forcing and the physical-reward path.

    Ground-truth context frames are corrupted to ``noise_schedule[0]`` and
    regenerated block by block through the KV cache, each block conditioned on
    the previously regenerated blocks. ``N_sample`` independent rollouts are drawn
    per window and each is kept as a separate training sample. The model is then
    trained to denoise GT frames conditioned on the (detached) regenerated context.

    If ``grad_steps > 0`` (and the batch has at most ``grad_max_atoms`` atoms), the physical
    rewards are scored directly on the regenerated context: its frames (the sigma = 0 sampler
    output of every block) are written to ``grad_frames_out``, and the rollout itself is
    differentiable. In every block, the ``grad_steps`` consecutive sampler steps starting at
    ``tail_start`` run the denoiser with gradients. All blocks share a start sampled
    uniformly from the first step below 1 Å through the last possible start.
    If too few steps qualify, the final window is used. All
    other steps run it under no_grad. Following DRTune, the denoiser's input is
    stop-gradient'ed at every step, so gradients reach each of those x0 predictions only
    through the sampler's linear updates. These gradient-enabled KV-cache reads take an
    explicit snapshot of the cached history (``denoise_net.kv_history()``) so they can be
    activation-checkpointed. Gradients do not flow through the KV cache (committed frames
    are written detached), i.e. a block's reward gradient reaches only that block's steps.

    Args:
        noise_sampler: Samples noise levels for the final denoising-loss pass.
        denoise_net: The diffusion module.
        label_dict: Ground-truth trajectory coordinates and masks.
        input_feature_dict: Token/atom features shared across all frames.
        s_inputs, s_trunk, z_trunk, pair_z, p_lm, c_l: Cached trunk/conditioning
            tensors passed straight through to ``denoise_net``.
        noise_schedule: Truncated EDM sigma schedule [N_step+1] used to regenerate context, shared by all windows.
        W_H: History window size.
        block_size: Number of frames regenerated per block.
        ctx_noise: Upper bound of the noise level for committed context frames.
        block_p: Probability that a block uses a single shared noise level.
        N_sample: Independent rollouts per window, all used as training samples.
        gamma0, gamma_min, noise_scale_lambda, step_scale_eta: EDM parameters.
        use_conditioning: Whether to use trunk conditioning.
        enable_efficient_fusion: Whether to enable fused kernels.
        pt_log: Optional dict to record post-training diagnostics into.
        grad_steps: Number of consecutive, randomly placed sampler steps (per block of the context
            rollout) whose x0 predictions receive gradients from the physical losses on the
            regenerated context (0 disables).
        grad_max_atoms: Batches whose padded atom count exceeds this skip the reward path (MSE loss only).
        grad_frames_out: Receives ``grad_coordinate`` [N_frame - 1, num_windows * N_sample, N_atom, 3]
            containing the regenerated context frames with gradients.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Augmented targets,
            denoised predictions, and sampled noise levels.
    """
    x_gt_augment = prepare_training_coordinates(label_dict, N_sample)
    N_frame, B, N_atom, _ = x_gt_augment.shape
    device = x_gt_augment.device
    dtype = x_gt_augment.dtype

    N_token = s_inputs.shape[-2]
    coordinate_mask = label_dict["coordinate_mask"].repeat_interleave(N_sample, dim=0)[..., None].to(dtype)  # [B, N_atom, 1]

    def _write_to_cache(frame_x):
        n = frame_x.shape[0]
        t_ctx = torch.empty((n, B), dtype=dtype, device=device).uniform_(4e-4, ctx_noise)
        cache_ctx_noise = torch.randn((n, B, N_atom, 3), dtype=dtype, device=device)
        x_ctx = frame_x + t_ctx[..., None, None] * cache_ctx_noise
        denoise_net(
            x_noisy=x_ctx,
            t_hat_noise_level=t_ctx,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            use_conditioning=use_conditioning,
            enable_efficient_fusion=enable_efficient_fusion,
            causal_mask=None,
            use_kv_cache=True,
            kv_cache_write=True,
        )

    sched = noise_schedule[:, None].expand(-1, B).to(dtype)
    steps = list(zip(sched[:-1], sched[1:]))
    grad_steps = min(grad_steps, len(steps))
    t_hat_in = [
        float((c_last * (torch.where(c > gamma_min, gamma0, 0.0) + 1.0)).amax())
        for c_last, c in steps
    ]
    first_ok = next((i for i, t in enumerate(t_hat_in) if t < 1.0), len(steps))
    last_start = len(steps) - grad_steps
    tail_start = random.randint(min(first_ok, last_start), last_start)
    grad_end = tail_start + grad_steps  # sampler steps [tail_start, grad_end) of every block run with gradients
    use_grad = torch.is_grad_enabled() and grad_steps > 0 and N_atom <= grad_max_atoms

    hat_blocks = [x_gt_augment[0:1]]
    with torch.set_grad_enabled(use_grad), conditioning_cache(denoise_net):
        with torch.no_grad():
            x_corrupt = x_gt_augment + sched[0][:, None, None] * torch.randn_like(x_gt_augment)
            denoise_net.init_kv_cache(
                num_tokens=N_token,
                num_atoms=N_atom,
                num_samples=B,
                num_tokens_per_seq=1,
                num_seqs=W_H,
                num_buffer_seqs=block_size,
                dtype=dtype,
                device=device,
                pin_sink=False,
            )
            _write_to_cache(x_gt_augment[0:1])

        block_starts = list(range(1, N_frame, block_size))
        for block_start in block_starts:
            block_end = min(block_start + block_size, N_frame)
            x_curr = x_corrupt[block_start:block_end]
            for step_idx, (c_tau_last, c_tau) in enumerate(steps):
                step_grad = use_grad and tail_start <= step_idx < grad_end
                gamma = torch.where(c_tau > gamma_min, gamma0, 0.0)
                t_hat = c_tau_last * (gamma + 1.0)
                d_sigma = torch.sqrt(t_hat.float() ** 2 - c_tau_last.float() ** 2)
                step_noisy = x_curr + noise_scale_lambda * d_sigma[:, None, None] * torch.randn_like(x_curr)
                t_hat_all = t_hat.expand(x_curr.shape[0], B)
                with torch.set_grad_enabled(step_grad):
                    x_denoised_step = denoise_net(
                        x_noisy=step_noisy.detach(),
                        t_hat_noise_level=t_hat_all,
                        input_feature_dict=input_feature_dict,
                        s_inputs=s_inputs,
                        s_trunk=s_trunk,
                        z_trunk=z_trunk,
                        pair_z=pair_z,
                        p_lm=p_lm,
                        c_l=c_l,
                        use_conditioning=use_conditioning,
                        enable_efficient_fusion=enable_efficient_fusion,
                        causal_mask=None,
                        use_kv_cache=True,
                        kv_cache_write=False,
                        kv_history=denoise_net.kv_history() if step_grad else None,
                    ).to(dtype)

                if use_grad:
                    c_skip = (1 / (1 + (t_hat.float() / denoise_net.sigma_data) ** 2)).to(dtype)
                    x_denoised_step = x_denoised_step + c_skip[:, None, None] * (step_noisy - step_noisy.detach())
                
                delta = (step_noisy - x_denoised_step) / t_hat[:, None, None]
                x_curr = step_noisy + step_scale_eta * (c_tau - t_hat)[:, None, None] * delta

            if not (use_grad and block_start == block_starts[-1]):
                with torch.no_grad():
                    _write_to_cache(x_curr.detach() * coordinate_mask)
            hat_blocks.append(x_curr)

        denoise_net.reset_kv_cache()
    x_hat = torch.cat(hat_blocks, dim=0)  # [N_frame, B, N_atom, 3]; frames 1.. carry gradients with use_grad

    if pt_log is not None:
        mse = (coordinate_mask[..., 0] * ((x_hat[1:].detach() - x_gt_augment[1:]) ** 2).sum(dim=-1)).sum(dim=-1) / coordinate_mask.sum(dim=(-2, -1))
        frame_valid = (torch.arange(1, N_frame, device=device)[:, None] < label_dict["traj_lens"].repeat_interleave(N_sample)[None]).to(mse.dtype)
        pt_log["pt/mse"] = float(((mse * frame_valid).sum(dim=0) / frame_valid.sum(dim=0)).mean().item())

    if use_grad:
        grad_frames_out["grad_coordinate"] = x_hat[1:]

    causal_mask = make_causal_mask(N_frame, W_H, block_size, device)
    x_ctx = x_hat.detach() * coordinate_mask
    sigma_ctx = torch.empty((N_frame, B), dtype=dtype, device=device).uniform_(4e-4, ctx_noise)
    x_ctx = x_ctx + sigma_ctx[..., None, None] * torch.randn_like(x_ctx)

    frame_idxs = torch.arange(N_frame, device=device)
    rev_frame_idxs = N_frame - 1 - frame_idxs
    block_id = rev_frame_idxs // block_size
    n_blocks = int(block_id.max().item()) + 1

    sigma_gt = noise_sampler(size=(N_frame, B), device=device).to(dtype)
    sigma_block = noise_sampler(size=(n_blocks, B), device=device).to(dtype)
    choice = torch.rand((n_blocks, B), device=device) < block_p
    sigma_gt = torch.where(choice[block_id], sigma_block[block_id], sigma_gt)
    x_gt_noisy = x_gt_augment + sigma_gt[..., None, None] * torch.randn_like(x_gt_augment)

    x_combined_noisy = torch.stack([x_gt_noisy, x_ctx], dim=1).view(-1, B, N_atom, 3)
    sigma = torch.stack([sigma_gt, sigma_ctx], dim=1).view(-1, B)

    x_denoised = denoise_net(
        x_noisy=x_combined_noisy,
        t_hat_noise_level=sigma,
        input_feature_dict=input_feature_dict,
        s_inputs=s_inputs,
        s_trunk=s_trunk,
        z_trunk=z_trunk,
        pair_z=pair_z,
        p_lm=p_lm,
        c_l=c_l,
        use_conditioning=use_conditioning,
        enable_efficient_fusion=enable_efficient_fusion,
        causal_mask=causal_mask,
        time_chunk_size=2,
    )
    return x_gt_augment[1:], x_denoised[2::2], sigma[2::2]
