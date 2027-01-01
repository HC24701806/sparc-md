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

import copy
import random
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from protenix.model import generator
from protenix.model.generator import (
    InferenceNoiseScheduler,
    TrainingNoiseSampler,
    diffusion_post_training,
    sample_diffusion,
)
from protenix.model.modules.diffusion import DiffusionModule
from protenix.model.modules.embedders import (
    ConstraintEmbedder,
    InputFeatureEmbedder,
    RelativePositionEncoding,
)
from protenix.model.modules.pairformer import (
    MSAModule,
    PairformerStack,
    TemplateEmbedder,
)
from protenix.model.modules.primitives import LinearNoBias
from protenix.model.triangular.layers import LayerNorm
from protenix.metrics.rmsd import weighted_rigid_align
from protenix.model.utils import simple_merge_dict_list
from protenix.utils.logger import get_logger
from protenix.utils.permutation.permutation import SymmetricPermutation
from protenix.utils.torch_utils import autocasting_disable_decorator

logger = get_logger(__name__)

def update_input_feature_dict(input_feature_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Lines 1-3 of Algorithm 5 compute d_lm, v_lm, and pad_info utilized in the AtomAttentionEncoder.
    Args:
            input_feature_dict (dict[str, Any]): input features
    Returns:
            input_feature_dict (dict[str, Any]): input features
    """
    from protenix.model.modules.transformer import rearrange_qk_to_dense_trunk

    with torch.no_grad():
        # Prepare tensors in dense trunks for local operations
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=32,
            n_keys=128,
            compute_mask=True,
        )
        # Compute atom pair feature
        d_lm = (
            q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        )  # [..., n_blocks, n_queries, n_keys, 3]
        v_lm = (
            q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()
        ).unsqueeze(
            dim=-1
        )  # [..., n_blocks, n_queries, n_keys, 1]
        input_feature_dict["d_lm"] = d_lm
        input_feature_dict["v_lm"] = v_lm
        input_feature_dict["pad_info"] = pad_info
        if "atom_pad_mask" in input_feature_dict:
            # Multi-system batch: mask padded tokens / atoms as attention keys
            token_mask = input_feature_dict["token_pad_mask"].float()
            input_feature_dict["token_key_bias"] = ((1 - token_mask) * -1e10)[None, :, None, None, :]
            _, atom_mask_k, _ = rearrange_qk_to_dense_trunk(q=input_feature_dict["atom_pad_mask"].float(), k=input_feature_dict["atom_pad_mask"].float(), dim_q=-1, dim_k=-1, n_queries=32, n_keys=128, compute_mask=False)
            input_feature_dict["atom_key_bias"] = ((1 - atom_mask_k) * -1e10)[None, :, None, :, None, :]
        return input_feature_dict


class Protenix(nn.Module):
    """
    Implements Algorithm 1 [Main Inference/Train Loop] in AF3
    """

    def __init__(self, configs: Any) -> None:
        super(Protenix, self).__init__()
        self.configs = configs
        torch.backends.cuda.matmul.allow_tf32 = self.configs.enable_tf32
        # Some constants
        self.enable_diffusion_shared_vars_cache = (
            self.configs.enable_diffusion_shared_vars_cache
        )
        self.enable_efficient_fusion = self.configs.enable_efficient_fusion
        self.N_cycle = self.configs.model.N_cycle
        self.N_model_seed = self.configs.model.N_model_seed
        # Diffusion scheduler
        self.train_noise_sampler = TrainingNoiseSampler(**configs.train_noise_sampler)
        self.inference_noise_scheduler = InferenceNoiseScheduler(**configs.inference_noise_scheduler, print_init=True)

        self.diffusion_batch_size = self.configs.diffusion_chunk_size

        # Model
        esm_configs = configs.get("esm", {})  # This is used in InputFeatureEmbedder
        self.input_embedder = InputFeatureEmbedder(
            **configs.model.input_embedder, esm_configs=esm_configs
        )
        self.relative_position_encoding = RelativePositionEncoding(
            **configs.model.relative_position_encoding
        )
        self.template_embedder = TemplateEmbedder(**configs.model.template_embedder)
        self.msa_module = MSAModule(
            **configs.model.msa_module,
            msa_configs=configs.data.get("msa", {}),
        )
        self.constraint_embedder = ConstraintEmbedder(
            **configs.model.constraint_embedder
        )
        self.pairformer_stack = PairformerStack(**configs.model.pairformer)
        self.diffusion_module = DiffusionModule(**configs.model.diffusion_module)

        self.c_s, self.c_z, self.c_s_inputs = (
            configs.c_s,
            configs.c_z,
            configs.c_s_inputs,
        )
        self.linear_no_bias_sinit = LinearNoBias(
            in_features=self.c_s_inputs, out_features=self.c_s
        )
        self.linear_no_bias_zinit1 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_zinit2 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_token_bond = LinearNoBias(
            in_features=1, out_features=self.c_z
        )
        self.linear_no_bias_z_cycle = LinearNoBias(
            in_features=self.c_z, out_features=self.c_z
        )
        self.linear_no_bias_s = LinearNoBias(
            in_features=self.c_s, out_features=self.c_s
        )
        self.layernorm_z_cycle = LayerNorm(self.c_z)
        self.layernorm_s = LayerNorm(self.c_s)

        # Zero init the recycling layer
        nn.init.zeros_(self.linear_no_bias_z_cycle.weight)
        nn.init.zeros_(self.linear_no_bias_s.weight)

    @torch.no_grad()
    def get_pairformer_output(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        mc_dropout: bool = False,
        mc_dropout_rate: float = 0.4,
    ) -> tuple[torch.Tensor, ...]:
        """The forward pass from the input to pairformer output.

        Args:
            input_feature_dict (dict[str, Any]): input features.
            N_cycle (int): number of cycles.
            inplace_safe (bool): Whether safe for inplace ops. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations.
            mc_dropout (bool): Whether to apply MC dropout. Defaults to False.
            mc_dropout_rate (float): MC dropout rate. Defaults to 0.4.

        Returns:
            tuple[torch.Tensor, ...]: s_inputs, s, z embeddings.
        """
        # Reuse precomputed embeddings if present unless we're dumping them (need
        # recompute) or train_input_embedder is on (need gradients through trunk).
        _use_precomputed = (
            (not self.configs.dump_embeddings)
            and "s_inputs" in input_feature_dict
            and not self.configs.model.get("train_input_embedder", False)
        )
        if _use_precomputed:
            return (
                input_feature_dict["s_inputs"],
                input_feature_dict["s"],
                input_feature_dict["z"],
            )

        # Force eval() on the trunk submodules to keep its output deterministic.
        self.input_embedder.eval()
        self.template_embedder.eval()
        self.msa_module.eval()
        self.pairformer_stack.eval()

        # Line 1-5
        s_inputs = self.input_embedder(
            input_feature_dict, inplace_safe=False, chunk_size=chunk_size
        )  # [..., N_token, 449]
        z_constraint = None

        if "constraint_feature" in input_feature_dict:
            z_constraint = self.constraint_embedder(
                input_feature_dict["constraint_feature"]
            )

        s_init = self.linear_no_bias_sinit(s_inputs)  # [..., N_token, c_s]
        z_init = (
            self.linear_no_bias_zinit1(s_init)[..., None, :]
            + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        )  # [..., N_token, N_token, c_z]
        if inplace_safe:
            z_init += self.relative_position_encoding(input_feature_dict["relp"])
            z_init += self.linear_no_bias_token_bond(
                input_feature_dict["token_bonds"].unsqueeze(dim=-1)
            )
            if z_constraint is not None:
                z_init += z_constraint
        else:
            z_init = z_init + self.relative_position_encoding(
                input_feature_dict["relp"]
            )
            z_init = z_init + self.linear_no_bias_token_bond(
                input_feature_dict["token_bonds"].unsqueeze(dim=-1)
            )
            if z_constraint is not None:
                z_init = z_init + z_constraint
        # Line 6
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)

        # Line 7-13 recycling
        for cycle_no in range(N_cycle):
            if mc_dropout:
                z = z_init + F.dropout(
                    self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z)),
                    p=self.configs.mc_dropout_rate,
                )
            else:
                z = z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
            if inplace_safe:
                if self.template_embedder.n_blocks > 0:
                    z += self.template_embedder(
                        input_feature_dict,
                        z,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                z = self.msa_module(
                    input_feature_dict,
                    z,
                    s_inputs,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            else:
                if self.template_embedder.n_blocks > 0:
                    z = z + self.template_embedder(
                        input_feature_dict,
                        z,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                z = self.msa_module(
                    input_feature_dict,
                    z,
                    s_inputs,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
            s, z = self.pairformer_stack(
                s,
                z,
                pair_mask=None,
                triangle_multiplicative=self.configs.triangle_multiplicative,
                triangle_attention=self.configs.triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        return s_inputs, s, z

    def sample_diffusion(self, **kwargs: Any) -> torch.Tensor:
        """Generate trajectories with the configured inference sampler."""
        sampler = self.configs.sample_diffusion
        settings = self.configs.infer_setting
        return autocasting_disable_decorator(self.configs.skip_amp.inference)(
            sample_diffusion
        )(
            gamma0=sampler.gamma0,
            gamma_min=sampler.gamma_min,
            noise_scale_lambda=sampler.noise_scale_lambda,
            step_scale_eta=sampler.step_scale_eta,
            attn_chunk_size=None if self.training else settings.chunk_size,
            diffusion_chunk_size=None if self.training else settings.sample_diffusion_chunk_size,
            **kwargs,
        )

    def run_confidence_head(self, *args: Any, **kwargs: Any) -> Any:
        """
        Runs the confidence head with optional automatic mixed precision (AMP) disabled.

        Returns:
            Any: The output of the confidence head.
        """
        return autocasting_disable_decorator(self.configs.skip_amp.confidence_head)(
            self.confidence_head
        )(*args, **kwargs)

    def main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_dict: dict[str, Any],
        N_cycle: int,
        mode: str,
        inplace_safe: bool = True,
        chunk_size: Optional[int] = 4,
        N_model_seed: int = 1,
        symmetric_permutation: SymmetricPermutation = None,
        mc_dropout_apply_rate: float = 0.4,
        use_embeddings: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], Optional[dict[str, torch.Tensor]]]:
        """
        Main inference loop (multiple model seeds) for the Alphafold3 model.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_dict (dict[str, Any]): Label dictionary.
            N_cycle (int): Number of cycles.
            mode (str): Mode of operation (e.g., 'inference').
            inplace_safe (bool): Whether to use inplace operations safely. Defaults to True.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to 4.
            N_model_seed (int): Number of model seeds. Defaults to 1.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object. Defaults to None.
            mc_dropout_apply_rate (float): Only for inference mode.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        # For backward compatibility, if N_model_seed > 1, process multiple seeds here
        # But in evaluation mode, this should be handled externally
        if N_model_seed > 1 and mode in ["inference"]:
            pred_dicts = []
            log_dicts = []
            time_trackers = []
            first_pairformer_output = None
            for _ in range(N_model_seed):
                pred_dict, log_dict, time_tracker, po = self._main_inference_loop(
                    input_feature_dict=(
                        copy.deepcopy(input_feature_dict)
                        if (N_model_seed > 1 and mode == "inference")
                        else input_feature_dict
                    ),  # the input_feature_dict is modified when mode is "inference"
                    label_dict=label_dict,
                    N_cycle=N_cycle,
                    mode=mode,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    symmetric_permutation=symmetric_permutation,
                    mc_dropout=random.random() < mc_dropout_apply_rate,
                    use_embeddings=use_embeddings,
                )
                if first_pairformer_output is None:
                    first_pairformer_output = po
                pred_dicts.append(pred_dict)
                log_dicts.append(log_dict)
                time_trackers.append(time_tracker)

            # Combine outputs of multiple models
            def _cat(dict_list, key):
                return torch.cat([x[key] for x in dict_list], dim=0)

            def _list_join(dict_list, key):
                return sum([x[key] for x in dict_list], [])

            all_pred_dict = {
                "coordinate": _cat(pred_dicts, "coordinate"),
            }

            all_log_dict = simple_merge_dict_list(log_dicts)
            all_time_dict = simple_merge_dict_list(time_trackers)
            return all_pred_dict, all_log_dict, all_time_dict, first_pairformer_output
        else:
            # Single seed inference - delegate to _main_inference_loop
            return self._main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=label_dict,
                N_cycle=N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                symmetric_permutation=symmetric_permutation,
                mc_dropout=random.random() < mc_dropout_apply_rate,
                use_embeddings=use_embeddings,
            )

    def _get_dynamic_chunk_size(self, N_token: int) -> Optional[int]:
        """
        Get dynamic chunk_size based on token count

        Args:
            N_token (int): Number of tokens

        Returns:
            Optional[int]: Optimal chunk_size for the given token count
        """
        if not hasattr(self.configs.infer_setting, "chunk_size_thresholds"):
            return self.configs.infer_setting.chunk_size

        thresholds = self.configs.infer_setting.chunk_size_thresholds

        # Convert string keys to integers and sort in ascending order
        threshold_pairs = [(int(k), v) for k, v in thresholds.items()]
        sorted_thresholds = sorted(threshold_pairs, key=lambda x: x[0])

        # Find the appropriate chunk_size for the given token count
        for threshold, chunk_size in sorted_thresholds:
            if N_token <= threshold:
                return None if chunk_size == -1 else chunk_size

        # For token counts larger than the largest threshold, use smallest chunk_size
        return 32  # extreme case for very large proteins

    def _main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_dict: dict[str, Any],
        N_cycle: int,
        mode: str,
        inplace_safe: bool = True,
        chunk_size: Optional[int] = 4,
        symmetric_permutation: SymmetricPermutation = None,
        mc_dropout: bool = False,
        use_embeddings: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], Optional[dict[str, torch.Tensor]]]:
        """
        Main inference loop (single model seed) for the Alphafold3 model.
        mc_dropout: do not use by default

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        step_st = time.time()
        N_token = input_feature_dict["residue_index"].shape[-1]

        # Apply dynamic chunk_size if enabled (otherwise keep the passed chunk_size)
        if (
            hasattr(self.configs.infer_setting, "dynamic_chunk_size")
            and self.configs.infer_setting.dynamic_chunk_size
        ):
            chunk_size = self._get_dynamic_chunk_size(N_token)
        # If dynamic chunking is disabled, chunk_size keeps its original value from the function parameter

        log_dict = {}
        pred_dict = {}
        time_tracker = {}

        token_index = input_feature_dict["token_index"]
        if use_embeddings:
            s_inputs, s, z = input_feature_dict["s_inputs"], input_feature_dict["s"], input_feature_dict["z"]
        else:
            with torch.no_grad():
                s_inputs, s, z = self.get_pairformer_output(
                    input_feature_dict=input_feature_dict,
                    N_cycle=N_cycle,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                    mc_dropout=mc_dropout,
                )
        pairformer_output = {
            "s_inputs": s_inputs.detach(),
            "s": s.detach(),
            "z": z.detach(),
            "token_index": token_index.detach(),
        }

        keys_to_delete = []
        for key in input_feature_dict.keys():
            if "template_" in key or key in [
                "msa",
                "has_deletion",
                "deletion_value",
                "profile",
                "deletion_mean",
            ]:
                keys_to_delete.append(key)

        for key in keys_to_delete:
            del input_feature_dict[key]
        torch.cuda.empty_cache()
        
        step_trunk = time.time()
        time_tracker.update({"pairformer": step_trunk - step_st})
        # Sample diffusion
        # [..., N_sample, N_atom, 3]
        N_sample = self.configs.sample_diffusion["N_sample"]
        N_step = self.configs.sample_diffusion["N_step"]
        is_causal = self.configs.model.diffusion_module.get("causal_mask", False)

        noise_schedule = self.inference_noise_scheduler(N_step=N_step, device=s_inputs.device, dtype=s_inputs.dtype)

        # Autoregressive trajectory generation parameters.
        # When a label is available (train/eval), reconstruct the reference
        # trajectory length / spacing from the label; otherwise use configs.
        if label_dict is not None:  # train, val, eval
            total_len = label_dict["traj_len"]
            time_interval = input_feature_dict["time_interval"]
            input_feature_dict["frame0_coordinate"] = label_dict["coordinate_0"]
            input_feature_dict["frame0_coordinate_mask"] = label_dict["coordinate_mask"]
        else:  # inference (frame0_coordinate[_mask] supplied by the runner)
            total_len = self.configs.total_len
            time_interval = self.configs.time_interval
        W_H = self.configs.W_H
        block_size = self.configs.block_size

        cache = dict()
        if self.enable_diffusion_shared_vars_cache:
            # line 1-5 of algorithm 21 calculate z in diffusion conditioning
            cache["pair_z"] = autocasting_disable_decorator(
                self.configs.skip_amp.inference
            )(self.diffusion_module.diffusion_conditioning.prepare_cache)(
                input_feature_dict["relp"], z, False
            )
            cache["p_lm/c_l"] = autocasting_disable_decorator(
                self.configs.skip_amp.inference
            )(self.diffusion_module.atom_attention_encoder.prepare_cache)(
                ref_pos=input_feature_dict["ref_pos"],
                ref_charge=input_feature_dict["ref_charge"],
                ref_mask=input_feature_dict["ref_mask"],
                ref_element=input_feature_dict["ref_element"],
                ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                d_lm=input_feature_dict["d_lm"],
                v_lm=input_feature_dict["v_lm"],
                pad_info=input_feature_dict["pad_info"],
                r_l=True,
                z=cache["pair_z"],
                inplace_safe=False,
            )
        else:
            cache["pair_z"] = None
            cache["p_lm/c_l"] = [None, None]
        
        pred_coordinate = self.sample_diffusion(
            denoise_net=self.diffusion_module,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=None if cache["pair_z"] is not None else z,
            pair_z=cache["pair_z"],
            p_lm=cache["p_lm/c_l"][0],
            c_l=cache["p_lm/c_l"][1],
            N_sample=N_sample,
            W_H=W_H,
            block_size=block_size,
            total_len=total_len,
            ctx_noise=self.configs.ctx_noise,
            time_interval=time_interval,
            noise_schedule=noise_schedule,
            inplace_safe=inplace_safe,
            enable_efficient_fusion=self.enable_efficient_fusion,
        )

        # Use the same reference for predictions and ground truth when labels exist.
        ref_frame = label_dict["coordinate_0"].unsqueeze(-3) if label_dict is not None else pred_coordinate[0]
        atom_weight = input_feature_dict["frame0_coordinate_mask"].float()

        def align_to_first(trajectory):
            """Rigidly align each frame independently to frame zero."""
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                aligned = torch.empty_like(trajectory, dtype=torch.float32)
                for i, frame in enumerate(trajectory):
                    aligned[i] = weighted_rigid_align(frame.float(), ref_frame, atom_weight)
                return aligned

        pred_dict["coordinate"] = align_to_first(pred_coordinate)
        if label_dict is not None:
            assert pred_coordinate.shape[-3] == 1  # N_sample = 1
            frames = [label_dict[f"coordinate_{i}"] for i in range(label_dict["traj_len"])]
            pred_dict["coordinate_gt"] = align_to_first(torch.stack(frames).unsqueeze(-3))
            pred_dict["noise_level"] = None

        step_diffusion = time.time()
        time_tracker.update({"diffusion": step_diffusion - step_trunk})
        if mode == "inference" or N_token > 500:
            torch.cuda.empty_cache()

        return pred_dict, log_dict, time_tracker, pairformer_output

    def main_train_loop(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: dict[str, Any],
        label_dict: dict[str, Any],
        N_cycle: int,
        symmetric_permutation: SymmetricPermutation,
        phase: str = "base",
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_embeddings: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Use teacher forcing for base training and context resampling for post-training.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_full_dict (dict[str, Any]): Full label dictionary (uncropped).
            label_dict (dict): Label dictionary (cropped).
            N_cycle (int): Number of cycles.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object.
            phase (str): "base" for teacher forcing or "pt" for resampling.
            inplace_safe (bool): Whether to use inplace operations safely. Defaults to False.
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.
            use_embeddings (bool): if True, read precomputed s_inputs/s/z from
                input_feature_dict; if False, compute them via get_pairformer_output.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], dict[str, torch.Tensor], Optional[torch.Tensor]]:
                Predictions, labels, logs, Pairformer trunk outputs, and the
                post-training noise schedule (None during base training).
        """
        token_index = input_feature_dict["token_index"]
        if use_embeddings:
            s_inputs, s, z = input_feature_dict["s_inputs"], input_feature_dict["s"], input_feature_dict["z"]
        else:
            s_inputs, s, z = self.get_pairformer_output(
                input_feature_dict=input_feature_dict,
                N_cycle=N_cycle,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        pairformer_output = {
            "s_inputs": s_inputs.detach(),
            "s": s.detach(),
            "z": z.detach(),
            "token_index": token_index.detach(),
        }

        log_dict = {}
        pred_dict = {}

        cache = dict()
        if self.enable_diffusion_shared_vars_cache:
            cache["pair_z"] = autocasting_disable_decorator(
                self.configs.skip_amp.inference
            )(self.diffusion_module.diffusion_conditioning.prepare_cache)(
                input_feature_dict["relp"], z, False
            )
            cache["p_lm/c_l"] = autocasting_disable_decorator(
                self.configs.skip_amp.inference
            )(self.diffusion_module.atom_attention_encoder.prepare_cache)(
                ref_pos=input_feature_dict["ref_pos"],
                ref_charge=input_feature_dict["ref_charge"],
                ref_mask=input_feature_dict["ref_mask"],
                ref_element=input_feature_dict["ref_element"],
                ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                d_lm=input_feature_dict["d_lm"],
                v_lm=input_feature_dict["v_lm"],
                pad_info=input_feature_dict["pad_info"],
                r_l=True,
                z=cache["pair_z"],
                inplace_safe=False,
            )
        else:
            cache["pair_z"] = None
            cache["p_lm/c_l"] = [None, None]

        N_sample = self.diffusion_batch_size
        drop_conditioning = (
            random.random() < self.configs.model.condition_embedding_drop_rate
        )

        training_fn = generator.sample_diffusion_teacher_forcing
        training_kwargs = dict(
            noise_sampler=self.train_noise_sampler,
            denoise_net=self.diffusion_module,
            label_dict=label_dict,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=None if cache["pair_z"] is not None else z,
            pair_z=cache["pair_z"],
            p_lm=cache["p_lm/c_l"][0],
            c_l=cache["p_lm/c_l"][1],
            W_H=self.configs.W_H,
            block_size=self.configs.block_size,
            ctx_noise=self.configs.ctx_noise,
            block_p=self.configs.block_p,
            N_sample=N_sample,
            use_conditioning=not drop_conditioning,
            enable_efficient_fusion=self.enable_efficient_fusion,
        )
        noise_schedule = None
        if phase == "pt":
            # Both bounds specify the initial context noise in angstroms.
            initial_noise = random.uniform(self.configs.ctx_min_corrupt, self.configs.ctx_max_corrupt)
            noise_schedule = self.inference_noise_scheduler(
                N_step=self.configs.sample_diffusion.ctx_N_steps,
                device=s_inputs.device,
                dtype=s_inputs.dtype,
                initial_noise=initial_noise,
            )

            training_fn = diffusion_post_training
            training_kwargs.update(
                noise_schedule=noise_schedule,
                gamma0=self.configs.sample_diffusion.gamma0,
                gamma_min=self.configs.sample_diffusion.gamma_min,
                noise_scale_lambda=self.configs.sample_diffusion.noise_scale_lambda,
                step_scale_eta=self.configs.sample_diffusion.step_scale_eta,
                pt_log=log_dict,
                grad_steps=self.configs.grad_steps,
                grad_max_atoms=self.configs.grad_max_atoms,
                grad_frames_out=pred_dict,
            )

        x_gt_augment, x_denoised, x_noise_level = autocasting_disable_decorator(
            self.configs.skip_amp.train
        )(training_fn)(**training_kwargs)
        pred_dict.update(
            {
                "coordinate": x_denoised,
                "noise_level": x_noise_level,
                "coordinate_gt": x_gt_augment,
            }
        )
        log_dict.update({"noise_level": x_noise_level})

        return pred_dict, label_dict, log_dict, pairformer_output, noise_schedule

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: dict[str, Any],
        label_dict: dict[str, Any],
        mode: str = "inference",
        phase: str = "base",
        symmetric_permutation: SymmetricPermutation = None,
        disable_inplace: bool = False,
        mc_dropout_apply_rate: float = 0.4,
        use_embeddings: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], Optional[dict[str, torch.Tensor]], Optional[torch.Tensor]]:
        """
        Forward pass of the Alphafold3 model.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_full_dict (dict[str, Any]): Full label dictionary (uncropped).
            label_dict (dict[str, Any]): Label dictionary (cropped).
            mode (str): Mode of operation ('train', 'inference', 'eval'). Defaults to 'inference'.
            phase (str): Training phase used in train mode.
            symmetric_permutation (SymmetricPermutation): Symmetric permutation object. Defaults to None.
            use_embeddings (bool): if True, read precomputed s_inputs/s/z from
                input_feature_dict; if False, compute them via get_pairformer_output.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any], Optional[dict[str, torch.Tensor]], Optional[torch.Tensor]]:
                Prediction, updated label, and log dictionaries, the
                pairformer trunk output ({"s_inputs", "s", "z"}) when
                mode == "train" (None otherwise) for the caller to cache, and
                the noise schedule used for post-training (None otherwise).
        """

        assert mode in ["train", "eval", "inference"]
        not_use_gradient = not (self.training or torch.is_grad_enabled())
        inplace_safe = not_use_gradient and (not disable_inplace)

        input_feature_dict = self.relative_position_encoding.generate_relp(
            input_feature_dict
        )
        input_feature_dict = update_input_feature_dict(input_feature_dict)

        pairformer_output = None
        noise_schedule = None
        if mode == "train":
            N_cycle = self.N_cycle
            assert self.training
            assert label_dict is not None
            assert symmetric_permutation is not None

            pred_dict, label_dict, log_dict, pairformer_output, noise_schedule = self.main_train_loop(
                input_feature_dict=input_feature_dict,
                label_full_dict=label_full_dict,
                label_dict=label_dict,
                N_cycle=N_cycle,
                phase=phase,
                symmetric_permutation=symmetric_permutation,
                inplace_safe=inplace_safe,
                chunk_size=None,
                use_embeddings=use_embeddings,
            )
            log_dict["N_cycle"] = N_cycle
        elif mode == "inference":
            pred_dict, log_dict, time_tracker, pairformer_output = self.main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=None,
                N_cycle=self.N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=self.configs.infer_setting.chunk_size,
                N_model_seed=self.N_model_seed,
                symmetric_permutation=None,
                mc_dropout_apply_rate=mc_dropout_apply_rate,
                use_embeddings=use_embeddings,
            )
            log_dict.update({"time": time_tracker})
        elif mode == "eval":
            if label_dict is not None:
                assert (
                    label_dict["coordinate"].size()
                    == label_full_dict["coordinate"].size()
                )
                label_dict.update(label_full_dict)

            pred_dict, log_dict, time_tracker, pairformer_output = self.main_inference_loop(
                input_feature_dict=input_feature_dict,
                label_dict=label_dict,
                N_cycle=self.N_cycle,
                mode=mode,
                inplace_safe=inplace_safe,
                chunk_size=self.configs.infer_setting.chunk_size,
                N_model_seed=1,
                symmetric_permutation=symmetric_permutation,
                mc_dropout_apply_rate=mc_dropout_apply_rate,
                use_embeddings=use_embeddings,
            )
            log_dict.update({"time": time_tracker})

        return pred_dict, label_dict, log_dict, pairformer_output, noise_schedule
