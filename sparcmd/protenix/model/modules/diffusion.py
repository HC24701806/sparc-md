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
from typing import Optional, Union

import torch
import torch.nn as nn

from protenix.model.modules.embedders import FourierEmbedding, RelativePositionEncoding
from protenix.model.modules.primitives import LinearNoBias, Transition
from protenix.model.modules.transformer import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    DiffusionTransformer,
)
from protenix.model.triangular.layers import LayerNorm
from protenix.model.utils import expand_at_dim, get_checkpoint_fn, permute_final_dims


class DiffusionConditioning(nn.Module):
    """
    Implements Algorithm 21 in AF3

    Args:
        sigma_data (float, optional): the standard deviation of the data. Defaults to 16.0.
        c_z (int, optional): hidden dim [for pair embedding]. Defaults to 128.
        c_s (int, optional):  hidden dim [for single embedding]. Defaults to 384.
        c_s_inputs (int, optional): input embedding dim from InputEmbedder. Defaults to 449.
        c_noise_embedding (int, optional): noise embedding dim. Defaults to 256.
    """

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_z: int = 128,
        c_s: int = 384,
        c_s_inputs: int = 449,
        c_noise_embedding: int = 256,
    ) -> None:
        super(DiffusionConditioning, self).__init__()
        self.sigma_data = sigma_data
        self.c_z = c_z
        self.c_s = c_s
        self.c_s_inputs = c_s_inputs
        # Line1-Line3:
        self.relpe = RelativePositionEncoding(c_z=c_z)
        self.layernorm_z = LayerNorm(2 * self.c_z, create_offset=False)
        self.linear_no_bias_z = LinearNoBias(
            in_features=2 * self.c_z,
            out_features=self.c_z,
            precision=torch.float32
        )
        # Line3-Line5:
        self.transition_z1 = Transition(c_in=self.c_z, n=2)
        self.transition_z2 = Transition(c_in=self.c_z, n=2)

        # Line6-Line7
        self.layernorm_s = LayerNorm(self.c_s + self.c_s_inputs, create_offset=False)
        self.linear_no_bias_s = LinearNoBias(
            in_features=self.c_s + self.c_s_inputs,
            out_features=self.c_s,
            precision=torch.float32,
        )
        # Line8-Line9
        self.fourier_embedding = FourierEmbedding(c=c_noise_embedding)
        self.layernorm_n = LayerNorm(c_noise_embedding, create_offset=False)
        self.linear_no_bias_n = LinearNoBias(
            in_features=c_noise_embedding,
            out_features=self.c_s,
            precision=torch.float32,
        )
        # Line10-Line12
        self.transition_s1 = Transition(c_in=self.c_s, n=2)
        self.transition_s2 = Transition(c_in=self.c_s, n=2)
        print(f"Diffusion Module has {self.sigma_data}")

    def prepare_cache(
        self,
        relp_feature: torch.Tensor,
        z_trunk: torch.Tensor,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        # Pair conditioning
        pair_z = torch.cat(
            tensors=[
                z_trunk,
                self.relpe(relp_feature),
            ],
            dim=-1,
        )  # [..., N_tokens, N_tokens, 2*c_z]
        pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
        if inplace_safe:
            pair_z += self.transition_z1(pair_z)
            pair_z += self.transition_z2(pair_z)
        else:
            pair_z = pair_z + self.transition_z1(pair_z)
            pair_z = pair_z + self.transition_z2(pair_z)
        return pair_z

    def forward(
        self,
        t_hat_noise_level: torch.Tensor,
        relp_feature: torch.Tensor,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_z: torch.Tensor,
        inplace_safe: bool = False,
        use_conditioning: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            t_hat_noise_level (torch.Tensor): the noise level
                [..., N_sample]
            asym_id (torch.Tensor): asym_id
            residue_index (torch.Tensor): residue_index
            entity_id (torch.Tensor): entity_id
            token_index (torch.Tensor): token_index
            sym_id (torch.Tensor): sym_id
            s_inputs (torch.Tensor): single embedding from InputFeatureEmbedder
                [..., N_tokens, c_s_inputs]
            s_trunk (torch.Tensor): single feature embedding from PairFormer (Alg17)
                [..., N_tokens, c_s]
            z_trunk (torch.Tensor): pair feature embedding from PairFormer (Alg17)
                [..., N_tokens, N_tokens, c_z]
            inplace_safe (bool): Whether it is safe to use inplace operations.
            use_conditioning (bool): Whether to drop the s/z embeddings.
        Returns:
            tuple[torch.Tensor, torch.Tensor]: embeddings s and z
                - s (torch.Tensor): [..., N_sample, N_tokens, c_s]
                - z (torch.Tensor): [..., N_tokens, N_tokens, c_z]
        """
        if pair_z is None:
            if not use_conditioning:
                if inplace_safe:
                    s_trunk *= 0
                    z_trunk *= 0
                else:
                    s_trunk = 0 * s_trunk
                    z_trunk = 0 * z_trunk
            pair_z = self.prepare_cache(relp_feature, z_trunk, inplace_safe)
        else:
            # Pair conditioning
            if inplace_safe:
                pair_z_clone = pair_z.clone()
                pair_z = pair_z_clone
        # Single conditioning
        single_s = torch.cat(
            tensors=[s_trunk, s_inputs], dim=-1
        )  # [..., N_tokens, c_s + c_s_inputs]
        single_s = self.linear_no_bias_s(self.layernorm_s(single_s))
        noise_n = self.fourier_embedding(
            t_hat_noise_level=torch.log(input=t_hat_noise_level / self.sigma_data) / 4
        ).to(
            single_s.dtype
        )  # [..., N_sample, c_in]
        single_s = single_s.reshape(1, -1, *single_s.shape[-2:]) + self.linear_no_bias_n(self.layernorm_n(noise_n))[..., None, :]  # [..., N_sample, N_tokens, c_s]
        if inplace_safe:
            single_s += self.transition_s1(single_s)
            single_s += self.transition_s2(single_s)
        else:
            single_s = single_s + self.transition_s1(single_s)
            single_s = single_s + self.transition_s2(single_s)
        return single_s, pair_z


class DiffusionModule(nn.Module):
    """
    Implements Algorithm 20 in AF3

    Args:
        sigma_data (torch.float, optional): the standard deviation of the data. Defaults to 16.0.
        c_atom (int, optional): embedding dim for atom feature. Defaults to 128.
        c_atompair (int, optional): embedding dim for atompair feature. Defaults to 16.
        c_token (int, optional): feature channel of token (single a). Defaults to 768.
        c_s (int, optional):  hidden dim [for single embedding]. Defaults to 384.
        c_z (int, optional): hidden dim [for pair embedding]. Defaults to 128.
        c_s_inputs (int, optional): hidden dim [for single input embedding]. Defaults to 449.
        atom_encoder (dict[str, int], optional): configs in AtomAttentionEncoder. Defaults to {"n_blocks": 3, "n_heads": 4}.
        transformer (dict[str, int], optional): configs in DiffusionTransformer. Defaults to {"n_blocks": 24, "n_heads": 16}.
        atom_decoder (dict[str, int], optional): configs in AtomAttentionDecoder. Defaults to {"n_blocks": 3, "n_heads": 4}.
        drop_path_rate (float, optional): drop path rate. Defaults to 0.0.
        blocks_per_ckpt: number of atom_encoder/transformer/atom_decoder blocks in each activation checkpoint
            Size of each chunk. A higher value corresponds to fewer
            checkpoints, and trades memory for speed. If None, no checkpointing is performed.
        use_fine_grained_checkpoint: whether use fine-gained checkpoint for finetuning stage 2
            only effective if blocks_per_ckpt is not None.
    """

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        atom_encoder: dict[str, int] = {"n_blocks": 3, "n_heads": 4},
        transformer: dict[str, int] = {
            "n_blocks": 24,
            "n_heads": 16,
            "drop_path_rate": 0,
        },
        atom_decoder: dict[str, int] = {"n_blocks": 3, "n_heads": 4},
        drop_path_rate: float = 0.0,
        blocks_per_ckpt: Optional[int] = None,
        use_fine_grained_checkpoint: bool = False,
        causal_mask: bool = False,
        beta: float = 1.0,
        use_compile: bool = False,
    ) -> None:
        super(DiffusionModule, self).__init__()
        self.sigma_data = sigma_data
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.c_s_inputs = c_s_inputs
        self.c_s = c_s
        self.c_z = c_z

        # Grad checkpoint setting
        self.blocks_per_ckpt = blocks_per_ckpt
        self.use_fine_grained_checkpoint = use_fine_grained_checkpoint
        self.use_compile = use_compile
        self._components_compiled = False

        self.diffusion_conditioning = DiffusionConditioning(
            sigma_data=self.sigma_data, c_z=c_z, c_s=c_s, c_s_inputs=c_s_inputs
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            **atom_encoder,
            c_atom=c_atom,
            c_atompair=c_atompair,
            c_token=c_token,
            has_coords=True,
            c_s=c_s,
            c_z=c_z,
            blocks_per_ckpt=blocks_per_ckpt,
            time_attn=True,
            causal_mask=causal_mask,
            beta=beta,
            use_compile=use_compile,
        )
        # Alg20: line4
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_no_bias_s = LinearNoBias(
            in_features=c_s,
            out_features=c_token,
            precision=torch.float32,
            initializer="zeros",
        )
        self.diffusion_transformer = DiffusionTransformer(
            **transformer,
            c_a=c_token,
            c_s=c_s,
            c_z=c_z,
            blocks_per_ckpt=blocks_per_ckpt,
            time_attn=True,
            causal_mask=causal_mask,
            beta=beta,
            use_compile=use_compile,
        )
        self.layernorm_a = LayerNorm(c_token, create_offset=False)
        self.atom_attention_decoder = AtomAttentionDecoder(
            **atom_decoder,
            c_token=c_token,
            c_atom=c_atom,
            c_atompair=c_atompair,
            blocks_per_ckpt=blocks_per_ckpt,
            time_attn=True,
            causal_mask=causal_mask,
            beta=beta,
            use_compile=use_compile,
        )
        self.normalize = LayerNorm(c_z, create_offset=False, create_scale=False)
        self._cond_cache: Optional[dict] = None

    @contextlib.contextmanager
    def conditioning_cache(self, dedup_uniform_t: bool = False):
        """Scope in which grad-free forwards reuse quantities that are fixed during a rollout:
        the token pair-attention bias of every block (depends only on ``pair_z``) and the
        temporal ALiBi/causal bias of every temporal attention (depends only on the
        query/key lengths, time interval and mask).

        Callers open it around a rollout whose ``pair_z`` and weights do not change; it is
        cleared on exit. Forwards with gradients enabled never read or fill it.

        Args:
            dedup_uniform_t: also compute the single conditioning once when the noise level is
                broadcast (stride 0) over frames and samples, as in ``sample_diffusion``. The
                deduplicated GEMMs may pick a different cuBLAS kernel, so results can differ in
                the last bits (well within the sampler's run-to-run variation).
        """
        prev = self._cond_cache
        attns = self._token_temporal_attentions() + self._atom_temporal_attentions()
        prev_bias = [attn._temporal_bias_cache for attn in attns]
        self._cond_cache = {"dedup_uniform_t": dedup_uniform_t}
        for attn in attns:
            attn._temporal_bias_cache = {}
        try:
            yield
        finally:
            self._cond_cache = prev
            for attn, cache in zip(attns, prev_bias):
                attn._temporal_bias_cache = cache

    def _cached_pair_biases(
        self, pair_z: torch.Tensor, enable_efficient_fusion: bool
    ) -> Optional[list]:
        if self._cond_cache is None or torch.is_grad_enabled() or pair_z is None:
            return None
        key = (pair_z.data_ptr(), tuple(pair_z.shape), pair_z._version, enable_efficient_fusion)
        if self._cond_cache.get("pair_bias_key") != key:
            z = self._transformer_pair_input(pair_z.reshape(1, -1, *pair_z.shape[-3:]), enable_efficient_fusion)
            self._cond_cache["pair_bias_key"] = key
            self._cond_cache["pair_biases"] = [
                block.attention_pair_bias.pair_bias(z, enable_efficient_fusion)
                for block in self.diffusion_transformer.blocks
            ]
        return self._cond_cache["pair_biases"]

    def _transformer_pair_input(self, z_pair: torch.Tensor, enable_efficient_fusion: bool) -> torch.Tensor:
        if enable_efficient_fusion:
            z = self.normalize(z_pair.to(dtype=torch.float32))
            return permute_final_dims(z, [2, 0, 1]).contiguous()
        return z_pair.to(dtype=torch.float32)

    def compile_components(self) -> None:
        """Compile diffusion components after pretrained weights are loaded.

        Uses ``nn.Module.compile`` in place so checkpoint state-dict names stay
        identical between compiled and uncompiled models.
        """
        if not self.use_compile or self._components_compiled:
            return
        self.diffusion_conditioning.compile(dynamic=True)
        self.atom_attention_encoder.atom_transformer.diffusion_transformer.compile_blocks()
        self.diffusion_transformer.compile_blocks()
        self.atom_attention_decoder.atom_transformer.diffusion_transformer.compile_blocks()
        self._components_compiled = True

    def _token_temporal_attentions(self) -> list:
        return [
            block.attention_time.attention
            for block in self.diffusion_transformer.blocks
            if block.time_attn
        ]

    def _atom_temporal_attentions(self) -> list:
        enc_blocks = self.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks
        dec_blocks = self.atom_attention_decoder.atom_transformer.diffusion_transformer.blocks
        return [
            block.attention_time.attention
            for block in list(enc_blocks) + list(dec_blocks)
            if block.time_attn
        ]

    def init_kv_cache(
        self,
        num_tokens: int,
        num_atoms: int,
        num_samples: int,
        num_tokens_per_seq: int,
        num_seqs: int,
        num_buffer_seqs: int,
        dtype: torch.dtype,
        device: torch.device,
        pin_sink: bool = True,
    ) -> None:
        """Allocate the KV cache on every temporal attention.

        ``num_buffer_seqs`` reserves extra trailing capacity (beyond the
        ``num_seqs``-frame committed/evictable cache) so that grad-free reads
        can write their current-step k/v into the buffer's own scratch tail
        and return a view instead of concatenating on every call. It must be
        at least the largest number of frames any single read call will ever
        pass (e.g. the rollout's widest window), or the in-place write will
        overflow the buffer.
        """
        for attn in self._token_temporal_attentions():
            shape = [num_tokens, num_samples, attn.num_heads, num_tokens_per_seq * num_seqs, attn.c_hidden]
            attn._init_kv_cache(shape, num_tokens_per_seq, num_seqs, num_buffer_seqs, dtype, device, pin_sink=pin_sink)
        for attn in self._atom_temporal_attentions():
            shape = [num_atoms, num_samples, attn.num_heads, num_tokens_per_seq * num_seqs, attn.c_hidden]
            attn._init_kv_cache(shape, num_tokens_per_seq, num_seqs, num_buffer_seqs, dtype, device, pin_sink=pin_sink)

    def reset_kv_cache(self) -> None:
        """Clear the KV cache on every temporal attention between rollouts."""
        for attn in self._token_temporal_attentions() + self._atom_temporal_attentions():
            attn._reset_kv_cache()

    def kv_history(self) -> dict:
        """Snapshot of every temporal attention's committed keys/values (views, no copies),
        to pass as ``kv_history`` to a gradient-enabled KV-cache read. Such a call does not
        read the mutable cache, so it can be activation-checkpointed and recomputed later
        even after the cache has advanced or been reset."""
        return {
            id(attn): attn.kv_history()
            for attn in self._token_temporal_attentions() + self._atom_temporal_attentions()
        }

    def kv_cache_len(self) -> int:
        attns = self._token_temporal_attentions()
        return attns[0].curr if attns else 0

    def f_forward(
        self,
        r_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: dict[str, Union[torch.Tensor, int, float, dict]],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_z: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        time_chunk_size: int = 1,
        use_conditioning: bool = True,
        enable_efficient_fusion: bool = False,
        causal_mask: Optional[bool] = None,
        use_kv_cache: bool = False,
        kv_cache_write: bool = False,
        kv_history: Optional[dict] = None,
    ) -> torch.Tensor:
        """The raw network to be trained.
        As in EDM equation (7), this is F_theta(c_in * x, c_noise(sigma)).
        Here, c_noise(sigma) is computed in Conditioning module.

        Args:
            r_noisy (torch.Tensor): scaled x_noisy (i.e., c_in * x)
                [..., N_sample, N_atom, 3]
            t_hat_noise_level (torch.Tensor): the noise level, as well as the time step t
                [..., N_sample]
            input_feature_dict (dict[str, Union[torch.Tensor, int, float, dict]]): input feature
            s_inputs (torch.Tensor): single embedding from InputFeatureEmbedder
                [..., N_tokens, c_s_inputs]
            s_trunk (torch.Tensor): single feature embedding from PairFormer (Alg17)
                [..., N_tokens, c_s]
            z_trunk (torch.Tensor): pair feature embedding from PairFormer (Alg17)
                [..., N_tokens, N_tokens, c_z]
            pair_z (torch.Tensor): diffusion pair embedding
                [..., N_tokens, N_tokens, c_z]
            p_lm (torch.Tensor): MSA embedding
                [..., N_tokens, c_p_lm]
            c_l (torch.Tensor): ligand embedding
                [..., N_tokens, c_c_l]
            inplace_safe (bool): Whether it is safe to use inplace operations. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.
            time_chunk_size (int): Number of sequence entries per time point.
            use_conditioning (bool): Whether to drop the s/z embeddings in DiffusionConditioning.
            enable_efficient_fusion (bool): Whether to enable efficient fusion. Defaults to False.

        Returns:
            torch.Tensor: coordinates update
                [..., N_sample, N_atom, 3]
        """
        N_sample = r_noisy.size(-3)
        assert t_hat_noise_level.size(-1) == N_sample

        blocks_per_ckpt = self.blocks_per_ckpt
        if not torch.is_grad_enabled():
            blocks_per_ckpt = None
        # A noise level broadcast over the frame and sample axes (stride 0, as passed by
        # sample_diffusion where every frame and sample of a step shares one noise level) gives
        # identical single conditioning for every row: compute it once and let it broadcast.
        dedup = (
            self._cond_cache is not None
            and self._cond_cache.get("dedup_uniform_t", False)
            and not torch.is_grad_enabled()
            and t_hat_noise_level.dim() == 2
            and t_hat_noise_level.stride() == (0, 0)
        )
        if dedup:
            t_hat_noise_level = t_hat_noise_level[:1, :1]
        # Conditioning, shared across difference samples
        # Diffusion_conditioning consumes 7-8G when token num is 768,
        # use checkpoint here if blocks_per_ckpt is not None.
        if blocks_per_ckpt:
            checkpoint_fn = get_checkpoint_fn()
            s_single, z_pair = checkpoint_fn(
                self.diffusion_conditioning,
                t_hat_noise_level,
                input_feature_dict["relp"],
                s_inputs,
                s_trunk,
                z_trunk,
                pair_z,
                inplace_safe,
                use_conditioning,
            )
        else:
            s_single, z_pair = self.diffusion_conditioning(
                t_hat_noise_level,
                input_feature_dict["relp"],
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_z=pair_z,
                inplace_safe=inplace_safe,
                use_conditioning=use_conditioning,
            )  # [..., N_sample, N_token, c_s], [..., N_token, N_token, c_z]

        # Expand embeddings to match N_sample
        # [1, 1 or B, N_token, ...]: a leading batch dim (multi-system batch) aligns with the sample dim
        s_trunk = s_trunk.reshape(1, -1, *s_trunk.shape[-2:])
        z_pair = z_pair.reshape(1, -1, *z_pair.shape[-3:])
        token_key_bias = input_feature_dict.get("token_key_bias")
        atom_key_bias = input_feature_dict.get("atom_key_bias")
        # Fine-grained checkpoint for finetuning stage 2 (token num: 768) for avoiding OOM
        if blocks_per_ckpt and self.use_fine_grained_checkpoint and (not use_kv_cache or kv_history is not None):
            checkpoint_fn = get_checkpoint_fn()
            a_token, q_skip, c_skip, p_skip = checkpoint_fn(
                self.atom_attention_encoder,
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["ref_element"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                r_noisy,
                s_trunk,
                z_pair,
                p_lm,
                c_l,
                inplace_safe,
                chunk_size,
                input_feature_dict["time_interval"],
                time_chunk_size,
                causal_mask,
                use_kv_cache,
                kv_cache_write,
                atom_key_bias,
                kv_history,
            )
        else:
            # Sequence-local Atom Attention and aggregation to coarse-grained tokens
            a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder(
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["ref_element"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                r_l=r_noisy,
                s=s_trunk,
                z=z_pair,
                p_lm=p_lm,
                c_l=c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                time_interval=input_feature_dict["time_interval"],
                time_chunk_size=time_chunk_size,
                causal_mask=causal_mask,
                use_kv_cache=use_kv_cache,
                kv_cache_write=kv_cache_write,
                key_bias=atom_key_bias,
                kv_history=kv_history,
            )
        # Upcast
        a_token = a_token.to(dtype=torch.float32)

        # Full self-attention on token level.
        if inplace_safe:
            a_token += self.linear_no_bias_s(
                self.layernorm_s(s_single)
            )  # [..., N_sample, N_token, c_token]
        else:
            a_token = a_token + self.linear_no_bias_s(
                self.layernorm_s(s_single)
            )  # [..., N_sample, N_token, c_token]
        pair_biases = self._cached_pair_biases(pair_z, enable_efficient_fusion)
        z = self._transformer_pair_input(z_pair, enable_efficient_fusion) if pair_biases is None else None
        a_token = self.diffusion_transformer(
            a=a_token.to(dtype=torch.float32),  # Upcast all inputs
            s=s_single.to(dtype=torch.float32),
            z=z,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            enable_efficient_fusion=enable_efficient_fusion,
            time_interval=input_feature_dict["time_interval"],
            time_chunk_size=time_chunk_size,
            causal_mask=causal_mask,
            use_kv_cache=use_kv_cache,
            kv_cache_write=kv_cache_write,
            key_bias=token_key_bias,
            pair_biases=pair_biases,
            kv_history=kv_history,
        )

        a_token = self.layernorm_a(a_token)

        # Fine-grained checkpoint for finetuning stage 2 (token num: 768) for avoiding OOM
        if blocks_per_ckpt and self.use_fine_grained_checkpoint and (not use_kv_cache or kv_history is not None):
            checkpoint_fn = get_checkpoint_fn()
            r_update = checkpoint_fn(
                self.atom_attention_decoder,
                input_feature_dict["atom_to_token_idx"],
                a_token,
                q_skip,
                c_skip,
                p_skip,
                inplace_safe,
                chunk_size,
                input_feature_dict["time_interval"],
                time_chunk_size,
                causal_mask,
                use_kv_cache,
                kv_cache_write,
                atom_key_bias,
                kv_history,
            )
        else:
            # Broadcast token activations to atoms and run Sequence-local Atom Attention
            r_update = self.atom_attention_decoder(
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                a=a_token,
                q_skip=q_skip,
                c_skip=c_skip,
                p_skip=p_skip,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                time_interval=input_feature_dict["time_interval"],
                time_chunk_size=time_chunk_size,
                causal_mask=causal_mask,
                use_kv_cache=use_kv_cache,
                kv_cache_write=kv_cache_write,
                key_bias=atom_key_bias,
                kv_history=kv_history,
            )

        return r_update

    def forward(
        self,
        x_noisy: torch.Tensor,
        t_hat_noise_level: torch.Tensor,
        input_feature_dict: dict[str, Union[torch.Tensor, int, float, dict]],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_z: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        time_chunk_size: int = 1,
        use_conditioning: bool = True,
        enable_efficient_fusion: bool = False,
        causal_mask: Optional[bool] = None,
        use_kv_cache: bool = False,
        kv_cache_write: bool = False,
        kv_history: Optional[dict] = None,
    ) -> torch.Tensor:
        """One step denoise: x_noisy, noise_level -> x_denoised

        Args:
            x_noisy (torch.Tensor): the noisy version of the input atom coords
                [..., N_sample, N_atom,3]
            t_hat_noise_level (torch.Tensor): the noise level, as well as the time step t
                [..., N_sample]
            input_feature_dict (dict[str, Union[torch.Tensor, int, float, dict]]): input meta feature dict
            s_inputs (torch.Tensor): single embedding from InputFeatureEmbedder
                [..., N_tokens, c_s_inputs]
            s_trunk (torch.Tensor): single feature embedding from PairFormer (Alg17)
                [..., N_tokens, c_s]
            z_trunk (torch.Tensor): pair feature embedding from PairFormer (Alg17)
                [..., N_tokens, N_tokens, c_z]
            pair_z (torch.Tensor): diffusion pair embedding
                [..., N_tokens, N_tokens, c_z]
            p_lm (torch.Tensor): MSA embedding
                [..., N_tokens, c_p_lm]
            c_l (torch.Tensor): ligand embedding
                [..., N_tokens, c_c_l]
            inplace_safe (bool): Whether it is safe to use inplace operations. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.
            time_chunk_size (int): Number of sequence entries per time point.
            use_conditioning (bool): Whether to drop the s/z embeddings in DiffusionConditioning.
            enable_efficient_fusion (bool): Whether to enable efficient fusion. Defaults to False.

        Returns:
            torch.Tensor: the denoised coordinates of x
                [..., N_sample, N_atom,3]
        """
        # Scale positions to dimensionless vectors with approximately unit variance
        # As in EDM:
        #     r_noisy = (c_in * x_noisy)
        #     where c_in = 1 / sqrt(sigma_data^2 + sigma^2)
        r_noisy = (
            x_noisy
            / torch.sqrt(self.sigma_data**2 + t_hat_noise_level**2)[..., None, None]
        )

        # Compute the update given r_noisy (the scaled x_noisy)
        # As in EDM:
        #     r_update = F(r_noisy, c_noise(sigma))
        r_update = self.f_forward(
            r_noisy=r_noisy,
            t_hat_noise_level=t_hat_noise_level,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            time_chunk_size=time_chunk_size,
            use_conditioning=use_conditioning,
            enable_efficient_fusion=enable_efficient_fusion,
            causal_mask=causal_mask,
            use_kv_cache=use_kv_cache,
            kv_cache_write=kv_cache_write,
            kv_history=kv_history,
        )

        # Rescale updates to positions and combine with input positions
        # As in EDM:
        #     D = c_skip * x_noisy + c_out * r_update
        #     c_skip = sigma_data^2 / (sigma_data^2 + sigma^2)
        #     c_out = (sigma_data * sigma) / sqrt(sigma_data^2 + sigma^2)
        #     s_ratio = sigma / sigma_data
        #     c_skip = 1 / (1 + s_ratio^2)
        #     c_out = sigma / sqrt(1 + s_ratio^2)

        s_ratio = (t_hat_noise_level / self.sigma_data)[..., None, None].to(
            r_update.dtype
        )
        x_denoised = (
            1 / (1 + s_ratio**2) * x_noisy
            + t_hat_noise_level[..., None, None]
            / torch.sqrt(1 + s_ratio**2)
            * r_update
        ).to(r_update.dtype)

        return x_denoised
