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
import datetime
import hashlib
import logging
import os
import sys
import time
from argparse import Namespace
from contextlib import nullcontext
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import wandb

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args, save_config
from protenix.data.pipeline.dataloader import get_dataloaders
from protenix.data.pipeline.dataset import AtlasSingleDataset
from protenix.metrics.lddt_metrics import LDDTMetrics
from protenix.model.loss import ProtenixLoss
from protenix.model.protenix import Protenix
from protenix.utils.distributed import DIST_WRAPPER
from protenix.utils.lr_scheduler import FinetuneLRScheduler, get_lr_scheduler
from protenix.utils.metrics import SimpleMetricAggregator
from protenix.utils.permutation.permutation import SymmetricPermutation
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import autocasting_disable_decorator, to_device
from protenix.utils.training import is_loss_nan_check
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from runner.ema import EMAWrapper
from runner.evaluator import run_md_eval


VAL_SAMPLE_SIZE = 16
TRAIN_EVAL_METRICS = (
    "RMWD",
    "RMWD trans",
    "RMWD var",
    "MD PCA W2",
    "Joint PCA W2",
)

# Disable WANDB's console output capture to reduce unnecessary logging
os.environ["WANDB_CONSOLE"] = "off"

torch.serialization.add_safe_globals([Namespace])


class AF3Trainer(object):
    """
    Trainer class for the Alphafold3 model.

    Args:
        configs (Any): Configuration object for training.
    """

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        self.init_env()
        self.init_basics()
        self.init_model()
        self.init_loss()
        self.try_load_checkpoint()
        self._advance_to_post_training()
        self.init_data()
        self.compile_model()
        self.init_log()
        self.init_evaluator()

    def _infer_resumed_run_dir(self) -> Optional[str]:
        """
        If `configs.load_checkpoint_path` points at a checkpoint saved by this
        trainer (`<run_dir>/checkpoints/<phase>_<step>.pt`), return that
        checkpoint's `<run_dir>` so the resumed run reuses it. Returns None if
        no checkpoint is configured or it doesn't match the expected layout
        (e.g. a checkpoint copied out of its original run dir).
        """
        if self.configs.start_new_run_despite_checkpoint:
            return None
        checkpoint_path = self.configs.load_checkpoint_path
        if not checkpoint_path:
            return None
        checkpoints_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        if os.path.basename(checkpoints_dir) != "checkpoints":
            return None
        run_dir = os.path.dirname(checkpoints_dir)
        if not os.path.isdir(run_dir):
            return None
        return run_dir

    def init_basics(self) -> None:
        """
        Initialize basic training parameters and directory structure.
        """
        self.step = 0
        self.global_step = 0
        self.phase_step = 0
        self.start_step = 0
        self.phase = "base"

        self.iters_to_accumulate = self.configs.iters_to_accumulate

        # If resuming from a checkpoint, reuse the run directory it was saved
        # under (`<base_dir>/<run_name>/checkpoints/<phase>_<step>.pt`) so
        # logs/checkpoints/etc continue alongside the original run instead of
        # spawning a new timestamped run. This applies to eval-only runs too:
        # `_infer_resumed_run_dir` already returns None (forcing a new run) for
        # `start_new_run_despite_checkpoint=True` or for a load path that isn't
        # one of this trainer's own checkpoints (e.g. base weights like
        # protenix-v2.pt), so eval never needed a separate override here.
        resumed_run_dir = self._infer_resumed_run_dir()
        self.is_resumed_run = resumed_run_dir is not None

        self.atlas_dir = None
        for split in ["atlas-train", "atlas_eval", "atlas_test"]:
            if split in self.configs.data.test_sets:
                self.atlas_dir = getattr(self.configs.data, split).base_info.data_root
                break
        if self.atlas_dir is None:
            raise ValueError("Evaluation requires an ATLAS split in data.test_sets")
            
        if self.is_resumed_run:
            self.run_dir = resumed_run_dir
            self.run_name = os.path.basename(self.run_dir)
        else:
            self.run_name = self.configs.run_name + "_" + time.strftime("%Y%m%d_%H%M%S")
            run_names = DIST_WRAPPER.all_gather_object(
                self.run_name if DIST_WRAPPER.rank == 0 else None
            )
            self.run_name = [name for name in run_names if name is not None][0]
            self.run_dir = f"{self.configs.base_dir}/{self.run_name}"

        self.checkpoint_dir = f"{self.run_dir}/checkpoints"
        self.prediction_dir = f"{self.run_dir}/predictions"
        self.structure_dir = f"{self.run_dir}/structures"
        self.dump_dir = f"{self.run_dir}/dumps"
        self.error_dir = f"{self.run_dir}/errors"
        if DIST_WRAPPER.rank == 0:
            os.makedirs(self.run_dir, exist_ok=self.is_resumed_run)
            os.makedirs(self.checkpoint_dir, exist_ok=self.is_resumed_run)
            os.makedirs(self.prediction_dir, exist_ok=self.is_resumed_run)
            os.makedirs(self.structure_dir, exist_ok=self.is_resumed_run)
            os.makedirs(self.dump_dir, exist_ok=self.is_resumed_run)
            os.makedirs(self.error_dir, exist_ok=self.is_resumed_run)
            if not self.is_resumed_run:
                save_config(
                    self.configs,
                    os.path.join(self.configs.base_dir, self.run_name, "config.yaml"),
                )

        if self.is_resumed_run:
            self.print(f"Resuming run from checkpoint's run dir: {self.run_dir}")

        self.print(
            f"Using run name: {self.run_name}, run dir: {self.run_dir}, "
            f"checkpoint_dir: {self.checkpoint_dir}, "
            f"prediction_dir: {self.prediction_dir}, "
            f"structure_dir: {self.structure_dir}, "
            f"error_dir: {self.error_dir}"
        )

    def init_log(self) -> None:
        """
        Initialize logging and metrics aggregation.
        """
        if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
            wandb_id_path = os.path.join(self.run_dir, "wandb_id.txt")
            wandb_id = self.configs.wandb_id or None
            if self.is_resumed_run and os.path.isfile(wandb_id_path):
                with open(wandb_id_path) as f:
                    wandb_id = f.read().strip()

                last_logged_step = None
                try:
                    last_logged_step = wandb.Api().run(
                        f"{self.configs.project}/{wandb_id}"
                    ).lastHistoryStep
                except Exception as e:
                    self.print(f"Could not query wandb for last logged step: {e}")

                if last_logged_step is not None and self.step <= last_logged_step:
                    wandb.init(
                        project=self.configs.project,
                        name=self.run_name,
                        config=vars(self.configs),
                        id=None,
                    )
                else:
                    wandb.init(
                        project=self.configs.project,
                        name=self.run_name,
                        config=vars(self.configs),
                        id=wandb_id,
                        resume="must",
                    )
            else:
                wandb.init(
                    project=self.configs.project,
                    name=self.run_name,
                    config=vars(self.configs),
                    id=wandb_id,
                )
            with open(wandb_id_path, "w") as f:
                f.write(wandb.run.id)
        self.train_metric_wrapper = SimpleMetricAggregator(["avg"])

    def init_env(self) -> None:
        """
        Initialize the PyTorch and CUDA environment for training.
        Sets up distributed training if world_size > 1 and sets random seeds.
        """
        logging.info(
            f"Distributed environment: world size: {DIST_WRAPPER.world_size}, "
            f"global rank: {DIST_WRAPPER.rank}, local rank: {DIST_WRAPPER.local_rank}"
        )
        self.use_cuda = torch.cuda.device_count() > 0
        if self.use_cuda:
            self.device = torch.device(f"cuda:{DIST_WRAPPER.local_rank}")
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            all_gpu_ids = ",".join(str(x) for x in range(torch.cuda.device_count()))
            devices = os.getenv("CUDA_VISIBLE_DEVICES", all_gpu_ids)
            logging.info(
                f"LOCAL_RANK: {DIST_WRAPPER.local_rank} - CUDA_VISIBLE_DEVICES: [{devices}]"
            )
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")

        if DIST_WRAPPER.world_size > 1:
            timeout_seconds = int(os.environ.get("NCCL_TIMEOUT_SECOND", 1800))
            dist.init_process_group(
                backend="nccl", timeout=datetime.timedelta(seconds=timeout_seconds)
            )

        if not self.configs.deterministic_seed:
            # use rank-specific seed
            hash_string = f"({self.configs.seed},{DIST_WRAPPER.rank},init_seed)"
            rank_seed = int(hashlib.sha256(hash_string.encode("utf8")).hexdigest(), 16)
            rank_seed = rank_seed % (2**32)
        else:
            rank_seed = self.configs.seed

        seed_everything(
            seed=rank_seed,
            deterministic=self.configs.deterministic,
        )  # Different DDP processes get different seeds

        if self.configs.triangle_attention == "deepspeed":
            env = os.getenv("CUTLASS_PATH", None)
            print(f"env: {env}")
            assert env is not None, (
                "If use deepspeed (ds4sci), set CUTLASS_PATH env as per "
                "https://www.deepspeed.ai/tutorials/ds4sci_evoformerattention/"
            )
        logging.info("Finished environment initialization.")

    def init_loss(self) -> None:
        """
        Initialize loss functions, metrics, and permutation utilities.
        """
        self.loss = ProtenixLoss(self.configs)
        self.symmetric_permutation = SymmetricPermutation(
            self.configs, error_dir=self.error_dir
        )
        self.lddt_metrics = LDDTMetrics(self.configs)

    def init_model(self) -> None:
        """
        Initialize the Protenix model, optimizer, and exponential moving average (EMA).
        Sets up DistributedDataParallel (DDP) if multiple GPUs are used.
        """
        self.raw_model = Protenix(self.configs).to(self.device)
        self.use_ddp = False
        if DIST_WRAPPER.world_size > 1:
            self.print("Using DistributedDataParallel (DDP)")
            self.use_ddp = True
            # Fix DDP/checkpoint compatibility:
            # https://discuss.pytorch.org/t/ddp-and-gradient-checkpointing/132244
            self.model = DDP(
                self.raw_model,
                find_unused_parameters=self.configs.find_unused_parameters,
                device_ids=[DIST_WRAPPER.local_rank],
                output_device=DIST_WRAPPER.local_rank,
                static_graph=True,
            )
        else:
            self.model = self.raw_model

        def count_parameters(model: torch.nn.Module) -> float:
            """Count total parameters in millions."""
            total_params = sum(p.numel() for p in model.parameters())
            return total_params / 1e6

        self.print(f"Model Parameters: {count_parameters(self.model):.2f}M")
        self.ema_wrappers = []
        for decay in self.configs.ema_decay:
            if decay > 0:
                assert decay < 1
                ema_wrapper = EMAWrapper(self.model, decay, self.configs.ema_mutable_param_keywords)
                ema_wrapper.register()
                self.ema_wrappers.append(ema_wrapper)

        torch.cuda.empty_cache()
        self.optimizer = self._make_base_optimizer()
        self.init_scheduler()

    def _make_base_optimizer(self) -> torch.optim.Optimizer:
        """Single-group Adam over all parameters at the base LR."""
        return torch.optim.Adam(
            self.model.parameters(),
            lr=self.configs.lr,
            weight_decay=self.configs.adam.weight_decay,
            betas=(self.configs.adam.beta1, self.configs.adam.beta2),
        )

    def init_scheduler(self, **kwargs: Any) -> None:
        """
        Initialize the learning rate scheduler.
        Supports both standard and fine-tuning schedulers.

        Args:
            **kwargs: Additional arguments passed to the scheduler.
        """
        # init finetune lr scheduler if available
        finetune_params = self.configs.get("finetune_params_with_substring", [""])
        is_finetune = len(finetune_params[0]) > 0

        if is_finetune and self.phase == "base":
            self.lr_scheduler = FinetuneLRScheduler(
                self.optimizer,
                self.configs,
                self.configs.finetune,
                **kwargs,
            )
        else:
            self.lr_scheduler = get_lr_scheduler(self.configs, self.optimizer, phase=self.phase, **kwargs)
        setattr(self, f"{self.phase}_lr_scheduler", self.lr_scheduler)

    def init_data(self) -> None:
        """
        Initialize training and test dataloaders.
        """
        self.train_dl, self.val_dl, self.test_dls = get_dataloaders(
            self.configs,
            DIST_WRAPPER.world_size,
            seed=self.configs.seed,
            error_dir=self.error_dir,
            phase=self.phase,
            val_sample_size=None if self.configs.eval_only else VAL_SAMPLE_SIZE,
        )

    def _advance_to_post_training(self) -> bool:
        """Advance completed base training to the post-training phase."""
        if self.configs.eval_only:
            return False
        if self.phase != "base" or self.phase_step < self.configs.max_steps:
            return False
        if self.configs.max_pt_steps <= 0:
            return False
        self.phase = "pt"
        self.phase_step = 0
        self.global_step = 0
        self.init_scheduler()
        if hasattr(self, "train_metric_wrapper"):
            self.train_metric_wrapper = SimpleMetricAggregator(["avg"])
        self.print("Starting post-training")
        return True

    def init_evaluator(self) -> None:
        if not hasattr(self, "eval_group"):
            self.eval_group = None
            if DIST_WRAPPER.world_size > 1:
                self.eval_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=4))
        self.eval_datasets = {name: dl.dataset for name, dl in self.test_dls.items()}

        self.train_eval_datasets = {}
        if not self.configs.eval_only:
            for dataset in self.train_dl.dataset.datasets:
                if not isinstance(dataset, AtlasSingleDataset):
                    continue
                eval_dataset = copy.copy(dataset)
                eval_dataset.stage = "val"
                eval_dataset.is_train = False
                eval_dataset.std_int = eval_dataset.std_time_interval
                eval_dataset.random_sample_if_failed = False
                eval_dataset.ref_pos_augment = self.configs.data.get("test_ref_pos_augment", True)
                eval_dataset.traj_name_list = [
                    name for name in eval_dataset.traj_name_list
                    if int(eval_dataset.indices_list.loc[eval_dataset._traj_to_rowidx[name], "num_tokens"]) <= 512
                ]
                self.train_eval_datasets[dataset.name] = eval_dataset

    def _infer_forward(
        self,
        ifd: Dict[str, Any],
        mode: str = "inference",
        cache_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inference-mode model call returning the prediction dict (with rollout
        coordinates). Used by run_md_eval to simulate from a starting frame.
        Reads precomputed s/z from the feature dict (use_embeddings=True)."""
        model = self.raw_model if self.use_ddp else self.model
        pred, _, _, _, _ = model(
            input_feature_dict=ifd,
            label_dict=None,
            label_full_dict=None,
            mode=mode,
            mc_dropout_apply_rate=self.configs.mc_dropout_apply_rate,
            use_embeddings=True,
        )

        return pred

    def save_checkpoint(self, ema_suffix: str = "") -> None:
        """
        Save the current model state, optimizer, and scheduler to a checkpoint file.

        Args:
            ema_suffix (str): Optional suffix for EMA checkpoints.
        """
        if DIST_WRAPPER.rank == 0:
            path = f"{self.checkpoint_dir}/{self.phase}_{self.step}{ema_suffix}.pt"
            checkpoint = {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (
                    self.lr_scheduler.state_dict()
                    if self.lr_scheduler is not None
                    else None
                ),
                "step": self.step,
                "global_step": self.global_step,
                "phase_step": self.phase_step,
                "phase": self.phase,
            }
            torch.save(checkpoint, path)
            self.print(f"Saved checkpoint to {path}")

    def try_load_checkpoint(self) -> None:
        """
        Attempt to load model and training state from specified checkpoint paths.
        Loads both standard and EMA checkpoints if configured.
        """

        def _load_checkpoint(
            checkpoint_path: str,
            load_params_only: bool,
            skip_load_optimizer: bool = False,
            skip_load_step: bool = False,
            skip_load_scheduler: bool = False,
            load_step_for_scheduler: bool = True,
        ) -> None:
            """
            Internal helper to load a single checkpoint.

            Args:
                checkpoint_path (str): Path to the checkpoint file.
                load_params_only (bool): If True, only load model parameters.
                skip_load_optimizer (bool): If True, do not load optimizer state.
                skip_load_step (bool): If True, do not load training step.
                skip_load_scheduler (bool): If True, do not load scheduler state.
                load_step_for_scheduler (bool): If True, re-initialize scheduler with loaded step.
            """
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Given checkpoint path does not exist: [{checkpoint_path}]"
                )
            self.print(
                f"Loading from {checkpoint_path}, strict: {self.configs.load_strict}"
            )
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            # Save files from DDP carry a module prefix. Always load into the bare model.
            state = checkpoint["model"]
            if state and all(key.startswith("module.") for key in state):
                state = {key.removeprefix("module."): value for key, value in state.items()}
            if self.configs.model_name == "protenix-v2" and not self.configs.load_strict:
                target = self.raw_model.state_dict()
                state = {
                    key: value for key, value in state.items()
                    if key in target and target[key].shape == value.shape
                }
                self.print(f"Loading {len(state)} of {len(target)} model tensors")
            if not any(name in state for name, _ in self.raw_model.named_parameters()):
                raise ValueError(f"No compatible model parameters in {checkpoint_path}")
            self.raw_model.load_state_dict(state, strict=self.configs.load_strict)
            if not load_params_only:
                if not skip_load_step:
                    self.print("Loading checkpoint step")
                    self.step = checkpoint["step"] + 1
                    self.phase_step = checkpoint.get("phase_step", checkpoint["step"]) + 1
                    self.start_step = self.step
                    self.phase = checkpoint.get("phase", "base")
                    if self.phase not in {"base", "pt"}:
                        raise ValueError(f"Unknown checkpoint phase: {self.phase}")
                    accumulate = self.iters_to_accumulate
                    self.global_step = checkpoint.get("global_step", self.phase_step * accumulate - 1) + 1
                    self.init_scheduler()
                if not skip_load_optimizer:
                    self.print("Loading optimizer state")
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                if not skip_load_scheduler:
                    self.print("Loading scheduler state")
                    self.lr_scheduler.load_state_dict(checkpoint["scheduler"])
                elif load_step_for_scheduler:
                    assert (
                        not skip_load_step
                    ), "If load_step_for_scheduler is True, you must load step first"
                    self.init_scheduler(last_epoch=self.phase_step - 1)

            self.print(
                f"Finish loading checkpoint at step {self.step}, "
                f"phase {self.phase}, phase step {self.phase_step}"
            )

        # Load EMA model parameters if configured
        if self.configs.load_ema_checkpoint_path:
            ema_paths = self.configs.load_ema_checkpoint_path.split(",")
            if len(ema_paths) == 1:
                ema_paths = ema_paths * len(self.ema_wrappers)
            for ema_wrapper, path in zip(self.ema_wrappers, ema_paths, strict=True):
                _load_checkpoint(path, load_params_only=True)
                ema_wrapper.register()

        # Load standard model checkpoint if configured
        if self.configs.load_checkpoint_path:
            resume_training = not self.configs.eval_only and (
                self.is_resumed_run or self.configs.start_new_run_despite_checkpoint
            )
            load_params_only = False if resume_training else self.configs.load_params_only
            _load_checkpoint(
                self.configs.load_checkpoint_path,
                load_params_only,
                skip_load_optimizer=self.configs.skip_load_optimizer,
                skip_load_scheduler=self.configs.skip_load_scheduler,
                skip_load_step=self.configs.skip_load_step,
                load_step_for_scheduler=self.configs.load_step_for_scheduler,
            )

    def compile_model(self) -> None:
        """Compile diffusion submodules only after all checkpoints are loaded."""
        if not self.configs.get("diffusion_use_compile", False):
            return
        self.print("Compiling diffusion components after checkpoint loading")
        self.raw_model.diffusion_module.compile_components()

    def print(self, msg: str) -> None:
        """
        Print message to log only on the master rank (rank 0).

        Args:
            msg (str): The message to log.
        """
        if DIST_WRAPPER.rank == 0:
            logging.info(msg)

    def model_forward(
        self,
        batch: Dict[str, Any],
        mode: str = "train",
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Any, Optional[torch.Tensor]]:
        """
        Perform a forward pass of the model.

        Args:
            batch (Dict[str, Any]): Input batch containing features and labels.
            mode (str): Execution mode, either 'train' or 'eval'.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any], Any, Optional[torch.Tensor]]:
                Updated batch with predictions, logging dictionary, the
                pairformer trunk output for mode == "train" (None otherwise)
                for the caller to cache, and the post-training noise schedule if used.
        """
        assert mode in ["train", "eval"]
        (
            batch["pred_dict"],
            batch["label_dict"],
            log_dict,
            pairformer_output,
            noise_schedule,
        ) = self.model(
            input_feature_dict=batch["input_feature_dict"],
            label_dict=batch["label_dict"],
            label_full_dict=batch["label_full_dict"],
            mode=mode,
            phase=self.phase,
            symmetric_permutation=self.symmetric_permutation,
            mc_dropout_apply_rate=(
                0 if mode == "train" else self.configs.mc_dropout_apply_rate
            ),
            use_embeddings=True,
        )
        return batch, log_dict, pairformer_output, noise_schedule

    def get_loss(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute the diffusion loss and any rollout penalties present in the batch."""
        return autocasting_disable_decorator(self.configs.skip_amp.loss)(self.loss)(
            feat_dict=batch["input_feature_dict"],
            pred_dict=batch["pred_dict"],
            label_dict=batch["label_dict"],
        )

    def get_metrics(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute evaluation metrics (e.g., lDDT) for a batch.

        Args:
            batch (Dict[str, Any]): Batch containing predictions and labels.

        Returns:
            Dict[str, Any]: Dictionary containing computed metrics.
        """
        lddt_dict = self.lddt_metrics.compute_lddt(
            batch["pred_dict"], batch["label_dict"]
        )
        return lddt_dict

    @torch.no_grad()
    def aggregate_metrics(
        self, lddt_dict: Dict[str, Any], batch: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Aggregate metrics across the batch.

        Args:
            lddt_dict (Dict[str, Any]): Dictionary of per-structure metrics.
            batch (Dict[str, Any]): Batch containing confidence summaries.

        Returns:
            Dict[str, Any]: Aggregated metrics.
        """
        simple_metrics, _ = self.lddt_metrics.aggregate_lddt(
            lddt_dict, batch["pred_dict"]["summary_confidence"]
        )
        return simple_metrics

    @torch.no_grad()
    def evaluate(
        self,
        mode: str = "eval",
        test_dls: dict = None,
        eval_limit: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Evaluate the model on all test datasets.
        Handles both standard and EMA model evaluation if applicable.

        Args:
            mode (str): Execution mode, typically 'eval'.
            test_dls (dict): Test dataloaders to evaluate on. Defaults to self.test_dls.
            eval_limit (Optional[int]): If set, only evaluate the first N batches.
        """
        if not self.configs.eval_ema_only or not self.ema_wrappers:
            return self._evaluate(mode=mode, eval_limit=eval_limit)
        df = None
        for ema_wrapper in self.ema_wrappers:
            with ema_wrapper.swapped():
                df = self._evaluate(ema_suffix=f"ema{ema_wrapper.decay}_", mode=mode, eval_limit=eval_limit)
        return df

    @torch.no_grad()
    def _evaluate(
        self,
        ema_suffix: str = "",
        mode: str = "eval",
        test_dls: dict = None,
        eval_limit: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        self.model.eval()

        df = run_md_eval(
            model_forward_fn=self._infer_forward,
            datasets=self.eval_datasets,
            atlas_dir=self.atlas_dir,
            configs=self.configs,
            device=self.device,
            eval_limit=eval_limit,
            print_fn=self.print,
            eval_group=self.eval_group,
        )
        if df is not None:
            self.print(
                f"\n===== MD eval metrics (step {self.step}) =====\n"
                f"{df.to_string()}\n"
                "=============================================="
            )
            if self.configs.use_wandb:
                excluded_metrics = {"count", "MD pairwise RMSD", "Pairwise RMSD", "MD RMSF", "RMSF"}
                wandb_metrics = {
                    f"eval/{ema_suffix}{str(k).replace(' ', '_')}": v
                    for k, v in df["value"].items()
                    if k not in excluded_metrics
                }
                wandb.log(wandb_metrics, step=self.step)

        train_df = None
        if self.train_eval_datasets:
            train_sample_size = VAL_SAMPLE_SIZE
            if eval_limit is not None:
                train_sample_size = min(train_sample_size, eval_limit)
            train_df = run_md_eval(
                model_forward_fn=self._infer_forward,
                datasets=self.train_eval_datasets,
                atlas_dir=self.atlas_dir,
                configs=self.configs,
                device=self.device,
                sample_size=train_sample_size,
                distribution_metrics_only=True,
                print_fn=self.print,
                eval_group=self.eval_group,
            )
        if train_df is not None:
            train_metrics = train_df.loc[list(TRAIN_EVAL_METRICS)]
            self.print(
                f"\n===== Train MD eval metrics (step {self.step}) =====\n"
                f"{train_metrics.to_string()}\n"
                "===================================================="
            )
            if self.configs.use_wandb:
                wandb.log(
                    {
                        f"train_eval/{ema_suffix}{metric.replace(' ', '_')}": value
                        for metric, value in train_metrics["value"].items()
                    },
                    step=self.step,
                )
        return df

    @torch.no_grad()
    def eval_ls(self) -> None:
        """Average training-path Protenix losses over validation windows."""
        py_state = random.getstate()
        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        try:
            seed_everything(seed=self.configs.seed, deterministic=self.configs.deterministic)
            self.val_dl.counter = 0
            self.model.train()
            loss_sums = {}
            local_count = 0
            windows_per_rank = VAL_SAMPLE_SIZE // DIST_WRAPPER.world_size
            n_chunks = self.configs.diffusion_batch_size // self.configs.diffusion_chunk_size
            iterator = iter(self.val_dl)
            while local_count < windows_per_rank:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(self.val_dl)
                    batch = next(iterator)
                batch = to_device(batch, self.device)
                chunk_losses = {}
                for _ in range(n_chunks):
                    precision = {
                        "fp32": torch.float32,
                        "bf16": torch.bfloat16,
                        "fp16": torch.float16,
                    }[self.configs.dtype]
                    with torch.autocast(device_type="cuda", dtype=precision, cache_enabled=False):
                        batch, _, _, _ = self.model_forward(batch, mode="train")
                        _, loss_dict = self.get_loss(batch)
                    for name, value in loss_dict.items():
                        if "loss" in name:
                            chunk_losses[name] = chunk_losses.get(name, 0.0) + value.detach().float() / n_chunks

                batch_windows = batch["label_dict"]["coordinate_0"].shape[0]
                local_count += batch_windows
                for name, value in chunk_losses.items():
                    loss_sums[name] = loss_sums.get(name, 0.0) + value * batch_windows

            assert local_count == windows_per_rank

            count = torch.tensor(float(local_count), device=self.device)
            if DIST_WRAPPER.world_size > 1:
                dist.all_reduce(count)
                for value in loss_sums.values():
                    dist.all_reduce(value)
            metrics = {f"eval_ls/{name}": value / count for name, value in loss_sums.items()}
            self.print(
                f"Eval Protenix losses over {int(count.item())} windows: "
                + ", ".join(f"{name}={value.item():.6g}" for name, value in metrics.items())
            )
            if self.configs.use_wandb and DIST_WRAPPER.rank == 0:
                wandb.log(metrics, step=self.step)
        finally:
            self.model.eval()
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def train_step(self, batch: Dict[str, Any]) -> None:
        """
        Perform a single training step including forward, backward, and optimization.

        Args:
            batch (Dict[str, Any]): Input batch for training.
        """
        self.model.train()
        train_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]
        enable_amp = (
            torch.autocast(
                device_type="cuda", dtype=train_precision, cache_enabled=False
            )
            if torch.cuda.is_available()
            else nullcontext()
        )

        scaler = torch.GradScaler(
            device="cuda" if torch.cuda.is_available() else "cpu",
            enabled=(self.configs.dtype == "float16"),
        )

        iters_to_accumulate = self.iters_to_accumulate

        diffusion_batch_size = self.configs.diffusion_batch_size
        diffusion_chunk_size = self.configs.diffusion_chunk_size
        assert diffusion_batch_size % diffusion_chunk_size == 0, (
            f"diffusion_batch_size ({diffusion_batch_size}) must be a multiple of "
            f"diffusion_chunk_size ({diffusion_chunk_size})"
        )
        n_diffusion_chunks = diffusion_batch_size // diffusion_chunk_size
        scale = iters_to_accumulate * n_diffusion_chunks

        loss_dict = {}
        for chunk_idx in range(n_diffusion_chunks):
            with enable_amp:
                batch, log_dict, _, _ = self.model_forward(
                    batch,
                    mode="train",
                )
                loss, loss_dict_chunk = self.get_loss(batch)

            for key, val in log_dict.items():
                if key.startswith("pt/"):
                    loss_dict[key] = loss_dict.get(key, 0.0) + val / n_diffusion_chunks

            if self.configs.dtype in ["bf16", "fp32"]:
                if is_loss_nan_check(loss):
                    self.print(f"Skip diffusion chunk {chunk_idx} with NaN loss at step {self.step}")
                    loss = torch.tensor(0.0, device=loss.device, requires_grad=True)
            scaler.scale(loss / scale).backward()

            for key, val in loss_dict_chunk.items():
                loss_dict[key] = loss_dict.get(key, 0.0) + val / n_diffusion_chunks

        if (self.global_step + 1) % iters_to_accumulate == 0:
            # Unscale gradients before clipping
            scaler.unscale_(self.optimizer)
            if self.configs.grad_clip_norm != 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.configs.grad_clip_norm
                )
            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.lr_scheduler.step()

        for key, value in loss_dict.items():
            if "loss" not in key and not key.startswith("pt/"):
                continue
            self.train_metric_wrapper.add(key, value, namespace="train")
        # Releasing the allocator cache every step forces a device sync and re-mapping of all
        # segments on the next step; only do it when the cache is close to the device capacity.
        if torch.cuda.is_available():
            reserved = torch.cuda.memory_reserved(self.device)
            if reserved > 0.9 * torch.cuda.get_device_properties(self.device).total_memory:
                torch.cuda.empty_cache()

    def progress_bar(self, desc: str = "") -> None:
        """
        Update the training progress bar on the master rank.

        Args:
            desc (str): Description to display on the progress bar.
        """
        if DIST_WRAPPER.rank != 0:
            return
        eval_steps = self.configs.eval_interval * self.iters_to_accumulate
        if self.global_step % eval_steps == 0 or (not hasattr(self, "_ipbar")):
            # Start a new progress bar
            self._pbar = tqdm(
                range(
                    self.global_step % eval_steps,
                    eval_steps,
                )
            )
            self._ipbar = iter(self._pbar)

        try:
            step = next(self._ipbar)
            self._pbar.set_description(
                f"[step {self.step}: {step}/{eval_steps}] {desc}"
            )
        except StopIteration:
            # If the iterator is exhausted, just return
            pass

    def _run_phase_loop(
        self,
        dataloader: Any,
        max_steps: int,
        phase_label: str,
        eval_test_dls: Optional[Any] = None,
        eval_limit: Optional[int] = None,
    ) -> None:
        """
        Run training steps from `dataloader` until `self.phase_step >= max_steps`,
        handling logging, checkpointing, and eval cadence.
        """
        if self.phase_step >= max_steps:
            self.print(
                f"{phase_label} phase already at step {self.phase_step} "
                f">= max_steps {max_steps}; skipping."
            )
            return
        iters_to_accumulate = self.iters_to_accumulate
        checkpoint_interval = self.configs.checkpoint_interval
        while True:
            for batch in dataloader:
                is_update_step = (self.global_step + 1) % iters_to_accumulate == 0
                is_last_step = (self.phase_step + 1) == max_steps
                step_need_log = (self.phase_step + 1) % self.configs.log_interval == 0

                step_need_eval = (self.phase_step + 1) % self.configs.eval_interval == 0
                step_need_eval_ls = (self.phase_step + 1) % self.configs.eval_ls_interval == 0
                step_need_save = (
                    checkpoint_interval > 0
                    and (self.phase_step + 1) % checkpoint_interval == 0
                )

                is_last_step &= is_update_step
                step_need_log &= is_update_step
                step_need_eval &= is_update_step
                step_need_eval_ls &= is_update_step
                step_need_save &= is_update_step

                batch = to_device(batch, self.device)
                self.train_step(batch)
                if is_update_step:
                    for ema_wrapper in self.ema_wrappers:
                        ema_wrapper.update()
                self.progress_bar()

                if step_need_log or is_last_step:
                    metrics = self.train_metric_wrapper.calc()
                    last_lr = self.lr_scheduler.get_last_lr()
                    if DIST_WRAPPER.rank == 0:
                        if hasattr(self, "_pbar"):
                            pbar_dict = {
                                "loss": metrics["train/loss.avg"],
                                "lr": last_lr[0],
                                "mse_loss": metrics.get("train/mse_loss.avg", float('nan')),
                                "clash_loss": metrics.get("train/clash_loss.avg", float('nan')),
                                "pair_loss": metrics.get("train/pair_loss.avg", float('nan')),
                                "pt_gen_mse": metrics.get("train/pt/mse.avg", float('nan')),
                            }
                            self._pbar.set_postfix(pbar_dict)
                        if self.configs.use_wandb:
                            wandb.log({"train/lr": last_lr[0]}, step=self.step)
                            wandb.log(metrics, step=self.step)

                if step_need_save or is_last_step:
                    self.save_checkpoint()
                    for ema_wrapper in self.ema_wrappers:
                        with ema_wrapper.swapped():
                            self.save_checkpoint(ema_suffix=f"_ema_{ema_wrapper.decay}")

                if step_need_eval_ls or is_last_step:
                    self.eval_ls()

                if step_need_eval or is_last_step:
                    if eval_test_dls is not None:
                        self.evaluate(test_dls=eval_test_dls, eval_limit=eval_limit)
                    else:
                        self.evaluate(eval_limit=eval_limit)

                self.global_step += 1
                if self.global_step % iters_to_accumulate == 0:
                    self.step += 1
                    self.phase_step += 1

                if self.phase_step >= max_steps:
                    self.print(f"Finished {phase_label} training after {self.phase_step} steps")
                    break
            if self.phase_step >= max_steps:
                break

    def run(self, eval_limit: Optional[int] = None) -> None:
        """
        Main entry point for the AF3Trainer.
        Handles the complete training cycle including evaluation, logging, and checkpointing.
        """
        if self.configs.eval_only or self.configs.eval_first:
            if self.val_dl is not None:
                self.eval_ls()
            self.evaluate(eval_limit=eval_limit)
            if self.configs.eval_only:
                return
        self.print(f"Using EMA decays: {[w.decay for w in self.ema_wrappers]}")

        if self.phase == "base":
            self.print(f"Starting base training from phase step {self.phase_step}")
            self._run_phase_loop(
                self.train_dl,
                self.configs.max_steps,
                phase_label="base",
                eval_limit=eval_limit,
            )
            if self._advance_to_post_training():
                self.init_data()
                self.init_evaluator()

        if self.phase == "pt":
            self.print(f"Running post-training from phase step {self.phase_step}")
            self._run_phase_loop(
                self.train_dl,
                self.configs.max_pt_steps,
                phase_label="post-training",
                eval_limit=eval_limit,
            )


def _pop_arg(name: str) -> Optional[str]:
    """Pull --<name> <value> or --<name>=<value> out of sys.argv, returning the value."""
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == f"--{name}" and i + 1 < len(sys.argv):
            value = sys.argv.pop(i + 1)
            sys.argv.pop(i)
            return value
        if arg.startswith(f"--{name}="):
            sys.argv.pop(i)
            return arg.split("=", 1)[1]
    return None


def main() -> None:
    """
    Parse configurations and start the training process.
    """
    raw_eval_limit = _pop_arg("eval_limit")
    eval_limit = int(raw_eval_limit) if raw_eval_limit is not None else None

    log_format = (
        "%(asctime)s,%(msecs)-3d %(levelname)-8s "
        "[%(filename)s:%(lineno)s %(funcName)s] %(message)s"
    )
    logging.basicConfig(
        format=log_format,
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="w",
    )
    configs_base["triangle_attention"] = os.environ.get(
        "TRIANGLE_ATTENTION", "cuequivariance"
    )
    configs_base["triangle_multiplicative"] = os.environ.get(
        "TRIANGLE_MULTIPLICATIVE", "cuequivariance"
    )
    arg_str = parse_sys_args()
    configs = {**configs_base, "data": data_configs}
    # 1. First pass to get model_name
    configs = parse_configs(
        configs,
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    model_name = configs.model_name

    # 2. Get model specifics and merge into base defaults
    base_configs = {**configs_base, "data": data_configs}
    model_specfics_configs = model_configs[model_name]

    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
                deep_update(d[k], v)
            else:
                d[k] = v
        return d

    deep_update(base_configs, model_specfics_configs)

    # 3. Second pass to apply sys_args with higher priority
    configs = parse_configs(
        configs=base_configs,
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    logging.info(
        f"Using params for model {model_name}: "
        f"cycle={configs.model.N_cycle}, step={configs.sample_diffusion.N_step}"
    )
    print(f"Run Name: {configs.run_name}")
    if configs.dump_embeddings:
        raise ValueError("Use scripts/prepare_data.sh to precompute embeddings")
    trainer = AF3Trainer(configs)
    trainer.run(eval_limit=eval_limit)


if __name__ == "__main__":
    main()
