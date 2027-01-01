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
import numpy as np
import logging
import os
import tempfile
import time
import urllib.request
from argparse import Namespace
from contextlib import nullcontext
from os.path import exists as opexists, join as opjoin
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs, parse_sys_args
from protenix.data.pipeline.dataloader import get_dataloaders
from protenix.model.protenix import Protenix
from protenix.utils.distributed import DIST_WRAPPER
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device
from protenix.web_service.dependency_url import URL

from runner.dumper import DataDumper

logger = logging.getLogger(__name__)
"""
Due to the fair-esm repository being archived,
it can no longer be updated to support newer versions of PyTorch.
Starting from PyTorch 2.6, the default value of the weights_only argument
in torch.load has been changed from False to True,
which enhances security but causes loading ESM models to fail
with the following error:

_pickle.UnpicklingError: Weights only load failed. This file can still be loaded...
This error occurs because the model file contains argparse.Namespace,
which is not allowed by default in the secure unpickling process of PyTorch 2.6+.

✅ Solution (Patch)
Since we cannot modify the fair-esm source code,
we can apply a patch before calling load_model_and_alphabet_local
by manually adding argparse.Namespace to PyTorch's safe globals list.
"""

torch.serialization.add_safe_globals([Namespace])


class InferenceRunner(object):
    """
    Runner class for AlphaFold3 model inference.
    Handles environment setup, model initialization, and running predictions.

    Args:
        configs (Any): Configuration object for inference.
    """

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        self.init_env()
        self.init_basics()
        self.init_model()
        self.load_checkpoint()
        self.init_dumper(
            need_atom_confidence=configs.need_atom_confidence,
            sorted_by_ranking_score=configs.sorted_by_ranking_score,
        )

    def init_env(self) -> None:
        """
        Initialize the execution environment, including CUDA and distributed setup.
        """
        self.print(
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
            dist.init_process_group(backend="nccl")

        if self.configs.triangle_attention == "deepspeed":
            env = os.getenv("CUTLASS_PATH", None)
            self.print(f"env: {env}")
            assert env is not None, (
                "If use deepspeed (ds4sci), set CUTLASS_PATH environment variable "
                "per instructions at "
                "https://www.deepspeed.ai/tutorials/ds4sci_evoformerattention/"
            )
            logging.info(
                "Kernels will be compiled when DS4Sci_EvoformerAttention "
                "is first called."
            )

        use_fastlayernorm = os.getenv("LAYERNORM_TYPE", "fast_layernorm")
        if use_fastlayernorm == "fast_layernorm":
            logging.info(
                "Kernels will be compiled when fast_layernorm is first called."
            )

        logging.info("Finished environment initialization.")

    def init_basics(self) -> None:
        """
        Initialize basic directory structures for dumping results and errors.
        """
        from datetime import datetime

        if self.configs.flat_output_dir:
            self.dump_dir = self.configs.dump_dir
        else:
            dt = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.dump_dir = opjoin(self.configs.dump_dir, f"infer_{dt}")
        self.work_dir = tempfile.TemporaryDirectory(prefix="sparcmd_inference_")
        self.error_dir = opjoin(self.work_dir.name, "ERR")
        os.makedirs(self.dump_dir, exist_ok=True)
        os.makedirs(self.error_dir, exist_ok=True)

    def init_model(self) -> None:
        """
        Initialize the Protenix model and move it to the appropriate device.
        """
        self.model = Protenix(self.configs).to(self.device)

    def load_checkpoint(self) -> None:
        """
        Load model weights from a checkpoint file.

        Raises:
            FileNotFoundError: If the checkpoint path does not exist.
        """
        checkpoint_path = self.configs.load_checkpoint_path
        if not checkpoint_path:
            checkpoint_path = opjoin(
                self.configs.load_checkpoint_dir, f"{self.configs.model_name}.pt"
            )
        if not opexists(checkpoint_path):
            raise FileNotFoundError(
                f"Given checkpoint path not exist [{checkpoint_path}]"
            )

        self.print(
            f"Loading from {checkpoint_path}, strict: {self.configs.load_strict}"
        )
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

        state = checkpoint["model"]
        if state and all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        if not any(name in state for name, _ in self.model.named_parameters()):
            raise ValueError(f"No compatible model parameters in {checkpoint_path}")
        self.model.load_state_dict(state, strict=self.configs.load_strict)
        if self.configs.get("diffusion_use_compile", False):
            self.print("Compiling diffusion components after checkpoint loading")
            self.model.diffusion_module.compile_components()
        self.model.eval()
        self.print("Finish loading checkpoint.")

        def count_parameters(model: torch.nn.Module) -> float:
            """Count total parameters in millions."""
            total_params = sum(p.numel() for p in model.parameters())
            return total_params / 1e6

        self.print(f"Model parameters: {count_parameters(self.model):.2f}M")

    def init_dumper(
        self, need_atom_confidence: bool = False, sorted_by_ranking_score: bool = True
    ) -> None:
        """
        Initialize the data dumper for saving predictions.

        Args:
            need_atom_confidence (bool): Whether to dump atom-level confidence.
            sorted_by_ranking_score (bool): Whether to sort results by ranking score.
        """
        self.dumper = DataDumper(
            base_dir=self.dump_dir,
            need_atom_confidence=need_atom_confidence,
            sorted_by_ranking_score=sorted_by_ranking_score,
        )

    # Adapted from runner.train.AF3Trainer.evaluate
    @torch.no_grad()
    def predict(self, data: Mapping[str, Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        """
        Run model prediction on the provided data.

        Args:
            data (Mapping[str, Mapping[str, Any]]): Input data dictionary.

        Returns:
            dict[str, torch.Tensor]: Prediction results.
        """
        eval_precision = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.configs.dtype]

        enable_amp = (
            torch.autocast(device_type="cuda", dtype=eval_precision)
            if torch.cuda.is_available()
            else nullcontext()
        )

        data = to_device(data, self.device)
        data["input_feature_dict"]["frame0_coordinate"] = data["label_dict"][
            "coordinate_0"
        ]

        with enable_amp:
            prediction, _, _, _, _ = self.model(
                input_feature_dict=data["input_feature_dict"],
                label_full_dict=None,
                label_dict=None,
                mode="inference",
                mc_dropout_apply_rate=self.configs.mc_dropout_apply_rate,
            )

        return prediction

    def print(self, msg: str) -> None:
        """
        Print message only on the master rank (rank 0).

        Args:
            msg (str): Message to print.
        """
        if DIST_WRAPPER.rank == 0:
            logger.info(msg)

    def update_model_configs(self, new_configs: Any) -> None:
        """
        Update the model's configuration.

        Args:
            new_configs (Any): New configuration object.
        """
        self.model.configs = new_configs


def progress_callback(block_num: int, block_size: int, total_size: int) -> None:
    """Callback for tracking download progress."""
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 / total_size)
    bar_length = 30
    filled_length = int(bar_length * percent // 100)
    bar = "=" * filled_length + "-" * (bar_length - filled_length)

    status = f"\r[{bar}] {percent:.1f}%"
    print(status, end="", flush=True)

    if downloaded >= total_size:
        print()


def download_from_url(
    tos_url: str, checkpoint_path: str, check_weight: bool = True
) -> None:
    """Internal helper to download from URL and verify weight files."""
    urllib.request.urlretrieve(tos_url, checkpoint_path, reporthook=progress_callback)
    if check_weight:
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            del ckpt
        except Exception as e:
            if opexists(checkpoint_path):
                os.remove(checkpoint_path)
            raise RuntimeError(
                f"Download model checkpoint failed: {e}. Please download "
                f"manually with: wget {tos_url} -O {checkpoint_path}"
            ) from e


def download_inference_cache(configs: Any) -> None:
    """
    Download necessary data and model checkpoints for inference.

    Args:
        configs (Any): Configuration object containing paths and model names.
    """

    if configs.load_checkpoint_path:
        return

    for cache_name in (
        "ccd_components_file",
        "ccd_components_rdkit_mol_file",
        "pdb_cluster_file",
        "obsolete_release_data_csv",
    ):
        cur_cache_fpath = configs["data"][cache_name]
        if not opexists(cur_cache_fpath):
            os.makedirs(os.path.dirname(cur_cache_fpath), exist_ok=True)
            tos_url = URL[cache_name]
            assert os.path.basename(tos_url) == os.path.basename(cur_cache_fpath), (
                f"{cache_name} file name is incorrect, `{tos_url}` and "
                f"`{cur_cache_fpath}`. Please check and try again."
            )
            logger.info(
                f"Downloading data cache from\n {tos_url}...\n to {cur_cache_fpath}"
            )
            download_from_url(tos_url, cur_cache_fpath, check_weight=False)

    if configs.use_template:
        for cache_name in (
            "obsolete_pdbs_path",
            "release_dates_path",
        ):
            cur_cache_fpath = configs["data"]["template"][cache_name]
            if not opexists(cur_cache_fpath):
                os.makedirs(os.path.dirname(cur_cache_fpath), exist_ok=True)
                tos_url = URL[cache_name]
                assert os.path.basename(tos_url) == os.path.basename(cur_cache_fpath), (
                    f"{cache_name} file name is incorrect, `{tos_url}` and "
                    f"`{cur_cache_fpath}`. Please check and try again."
                )
                logger.info(
                    f"Downloading data cache from\n {tos_url}...\n to {cur_cache_fpath}"
                )
                download_from_url(tos_url, cur_cache_fpath, check_weight=False)
            else:
                logger.info(f"{cache_name} already exists at {cur_cache_fpath}")

    checkpoint_path = f"{configs.load_checkpoint_dir}/{configs.model_name}.pt"
    checkpoint_dir = configs.load_checkpoint_dir

    if not opexists(checkpoint_path):
        os.makedirs(checkpoint_dir, exist_ok=True)
        tos_url = URL[configs.model_name]
        logger.info(
            f"Downloading model checkpoint from\n {tos_url}...\n to {checkpoint_path}"
        )
        download_from_url(tos_url, checkpoint_path)

    if "esm" in configs.model_name:  # currently esm only support 3b model
        esm_3b_ckpt_path = f"{checkpoint_dir}/esm2_t36_3B_UR50D.pt"
        if not opexists(esm_3b_ckpt_path):
            tos_url = URL["esm2_t36_3B_UR50D"]
            logger.info(
                f"Downloading model checkpoint from\n {tos_url}...\n to {esm_3b_ckpt_path}"
            )
            download_from_url(tos_url, esm_3b_ckpt_path)
        esm_3b_ckpt_path2 = f"{checkpoint_dir}/esm2_t36_3B_UR50D-contact-regression.pt"
        if not opexists(esm_3b_ckpt_path2):
            tos_url = URL["esm2_t36_3B_UR50D-contact-regression"]
            logger.info(
                f"Downloading model checkpoint from\n {tos_url}...\n to {esm_3b_ckpt_path2}"
            )
            download_from_url(tos_url, esm_3b_ckpt_path2)
    if "ism" in configs.model_name:
        esm_3b_ism_ckpt_path = f"{checkpoint_dir}/esm2_t36_3B_UR50D_ism.pt"

        if not opexists(esm_3b_ism_ckpt_path):
            tos_url = URL["esm2_t36_3B_UR50D_ism"]
            logger.info(
                f"Downloading model checkpoint from\n {tos_url}...\n to {esm_3b_ism_ckpt_path}"
            )
            download_from_url(tos_url, esm_3b_ism_ckpt_path)

        esm_3b_ism_ckpt_path2 = (
            f"{checkpoint_dir}/esm2_t36_3B_UR50D_ism-contact-regression.pt"
        )
        if not opexists(esm_3b_ism_ckpt_path2):
            tos_url = URL["esm2_t36_3B_UR50D_ism-contact-regression"]
            logger.info(
                f"Downloading model checkpoint from\n {tos_url}...\n to {esm_3b_ism_ckpt_path2}"
            )
            download_from_url(tos_url, esm_3b_ism_ckpt_path2)


def update_inference_configs(configs: Any, n_token: int) -> Any:
    """
    Adjust inference configurations based on the number of tokens to avoid OOM.

    Args:
        configs (Any): Original configurations.
        n_token (int): Number of tokens in the sample.

    Returns:
        Any: Updated configurations.
    """
    # Adjust configurations based on sequence length to manage memory usage
    if n_token > 2560 and configs.model_name in ["protenix-v2"]:
        raise AssertionError(
            "protenix-v2 model does not support n_token > 2560. It might cause OOM."
        )

    if n_token > 3840:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = False
    elif n_token > 2560:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = True
    else:
        if configs.model_name in ["protenix-v2"]:
            configs.skip_amp.confidence_head = False
        else:
            configs.skip_amp.confidence_head = True
        configs.skip_amp.sample_diffusion = True

    return configs


def save_trajectory_xtc(
    coordinates: torch.Tensor,
    dump_dir: str,
    sample_name: str,
    topology_file: Optional[str] = None,
) -> None:
    """
    Save a predicted rollout as a matching heavy-atom PDB/XTC pair.

    Args:
        coordinates (torch.Tensor): Predicted coordinates, shape
            [N_frame, N_sample, N_atom, 3] (or [N_frame, N_atom, 3]) in Angstrom.
        dump_dir (str): Directory to write the trajectory into.
        sample_name (str): Base name for the output files.
        topology_file (str, optional): Heavy-atom PDB defining atom metadata.
    """
    from biotite.structure.io.pdb import PDBFile
    from biotite.structure.io.xtc import XTCFile

    coords = coordinates.detach().to(torch.float32).cpu().numpy()
    if coords.ndim == 3:
        coords = coords[:, None]  # [N_frame, 1, N_atom, 3]
    n_sample = coords.shape[1]

    if topology_file is not None:
        topology = PDBFile.read(topology_file).get_structure(model=1)
        if len(topology) != coords.shape[2]:
            raise ValueError(
                f"Topology has {len(topology)} atoms but trajectory has "
                f"{coords.shape[2]}"
            )
        topology.coord = coords[0, 0]
        topology_pdb = PDBFile()
        topology_pdb.set_structure(topology)
        topology_pdb.write(opjoin(dump_dir, f"{sample_name}.pdb"))

    for s in range(n_sample):
        xtc = XTCFile()
        xtc.set_coord(np.ascontiguousarray(coords[:, s]))  # [N_frame, N_atom, 3]
        suffix = "" if n_sample == 1 else f"_sample_{s}"
        xtc.write(opjoin(dump_dir, f"{sample_name}{suffix}.xtc"))


def coordinates_to_pdb_order(
    coordinates: torch.Tensor,
    input_file: str,
    parsed_atom_array: Any,
) -> torch.Tensor:
    """Map model coordinates back to the input PDB atom order."""
    from protenix.data.pipeline import md_io

    template = md_io.read_topology_pdb(input_file)
    raw_keys = md_io.raw_atom_keys(template)
    parsed_to_raw = md_io.build_coord_index_map_auth(
        raw_keys, parsed_atom_array,
    )
    coords = coordinates.detach().to(torch.float32).cpu().numpy()
    if coords.ndim == 3:
        coords = coords[:, None]
    n_frame, n_sample = coords.shape[:2]
    raw_coords = np.broadcast_to(
        template.coord, (n_frame, n_sample, len(template), 3),
    ).copy()
    valid = parsed_to_raw >= 0
    raw_coords[:, :, parsed_to_raw[valid], :] = coords[:, :, valid, :]
    mapped_raw = np.zeros(len(template), dtype=bool)
    mapped_raw[parsed_to_raw[valid]] = True
    if np.any(~mapped_raw):
        raise ValueError(
            f"Cannot export trajectory: {(~mapped_raw).sum()} input atoms "
            "are absent from the model output"
        )
    return torch.from_numpy(raw_coords)


def prepare_pdb_input(input_file: str, dump_dir: str) -> str:
    """Canonicalize a PDB, remove hydrogens, and fill blank chain IDs."""
    if not input_file.lower().endswith(".pdb"):
        return input_file

    from protenix.data.pipeline import md_io
    from biotite.structure.io.pdb import PDBFile

    atom_array = md_io.read_topology_pdb(input_file)
    atom_array = atom_array[atom_array.element != "H"]
    blank_chain = atom_array.chain_id == ""
    stem = os.path.splitext(os.path.basename(input_file))[0]
    candidate = stem.rsplit("_", 1)[-1]
    chain_id = candidate if len(candidate) == 1 else "A"
    atom_array.chain_id[blank_chain] = chain_id

    input_dir = opjoin(dump_dir, "input")
    os.makedirs(input_dir, exist_ok=True)
    normalized_path = opjoin(input_dir, os.path.basename(input_file))
    normalized_pdb = PDBFile()
    normalized_pdb.set_structure(atom_array)
    normalized_pdb.write(normalized_path)
    if np.any(blank_chain):
        logger.info(f"Assigned blank PDB chains to {chain_id}: {normalized_path}")
    else:
        logger.info(f"Canonicalized PDB input: {normalized_path}")
    return normalized_path


def infer_predict(runner: InferenceRunner, configs: Any) -> None:
    """
    Run the full inference process for the given runner and configurations.
    Processes all samples in the dataloader for each specified seed.

    Args:
        runner (InferenceRunner): The initialized runner instance.
        configs (Any): Inference configurations.
    """
    # Data loading
    if configs.input_file:
        configs.input_file = prepare_pdb_input(
            configs.input_file, runner.work_dir.name,
        )
    input_source = configs.input_file or configs.input_json_path
    logger.info(f"Loading data from {input_source}")
    final_dump_dir = configs.dump_dir
    try:
        configs.dump_dir = runner.work_dir.name
        *_, dataloader_all = get_dataloaders(
            configs=configs,
            world_size=1,
            seed=42,
            error_dir=runner.error_dir,
        )
    finally:
        configs.dump_dir = final_dump_dir

    t0_start = time.time()
    for dataloader in list(dataloader_all.values()):
        num_data = len(dataloader.dataset)
        for seed in configs.seeds:
            seed_everything(seed=seed, deterministic=configs.deterministic)
            t1_start = time.time()
            for sample_index, batch in enumerate(dataloader):
                sample_name = "unknown"
                try:
                    t2_start = time.time()
                    data = batch
                    basic = batch["basic"]
                    sample_name = basic["pdb_id"]

                    if configs.flat_output_dir:
                        dump_dir = runner.dump_dir
                    else:
                        dump_dir = runner.dumper._get_dump_dir("", sample_name, seed)
                    if not configs.flat_output_dir and os.path.exists(dump_dir):
                        logger.info(f"already exists: {dump_dir}")
                        continue

                    logger.info(
                        f"[Rank {DIST_WRAPPER.rank} ({sample_index + 1}/{num_data})] "
                        f"{sample_name} [seed:{seed}]: "
                        f"N_asym {basic['N_asym'].item()}, N_token {basic['N_token'].item()}, "
                        f"N_atom {basic['N_atom'].item()}, N_msa {basic['N_msa'].item()}"
                    )
                    new_configs = update_inference_configs(
                        configs, basic["N_token"].item()
                    )
                    runner.update_model_configs(new_configs)
                    prediction = runner.predict(data)
                    trajectory = prediction["coordinate"]
                    if configs.input_file and configs.input_file.lower().endswith(".pdb"):
                        trajectory = coordinates_to_pdb_order(
                            trajectory, configs.input_file, batch["cropped_atom_array"],
                        )

                    os.makedirs(dump_dir, exist_ok=True)
                    trajectory_name = sample_name
                    if configs.flat_output_dir:
                        trajectory_name = os.path.basename(os.path.normpath(dump_dir))
                    save_trajectory_xtc(
                        coordinates=trajectory,
                        dump_dir=dump_dir,
                        sample_name=trajectory_name,
                        topology_file=configs.input_file,
                    )
                    t2_end = time.time()
                    logger.info(
                        f"[Rank {DIST_WRAPPER.rank}] {sample_name} [seed:{seed}] succeeded. "
                        f"Model forward time: {t2_end - t2_start:.2f}s. "
                        f"Results saved to {configs.dump_dir}"
                    )
                    torch.cuda.empty_cache()
                except Exception:
                    logger.exception(f"Prediction failed for {sample_name} with seed {seed}")
                    raise
            t1_end = time.time()
            logger.info(
                f"[Rank {DIST_WRAPPER.rank}] Seed {seed} completed in {t1_end - t1_start:.2f}s."
            )
    # Remove the error directory if it's empty
    if opexists(runner.error_dir):
        try:
            if not os.listdir(runner.error_dir):
                os.rmdir(runner.error_dir)
        except Exception:
            pass

    t0_end = time.time()
    logger.info(
        f"[Rank {DIST_WRAPPER.rank}] Job completed in {t0_end - t0_start:.2f}s."
    )


def main(configs: Any) -> None:
    """
    Inference entry point.

    Args:
        configs (Any): Inference configurations.
    """
    runner = InferenceRunner(configs)
    try:
        infer_predict(runner, configs)
    finally:
        runner.work_dir.cleanup()


def update_gpu_compatible_configs(configs: Any) -> Any:
    """
    Update configurations to ensure compatibility with specific GPU architectures (e.g., V100).

    Args:
        configs (Any): Original configurations.

    Returns:
        Any: Updated configurations.
    """

    def is_gpu_capability_between_7_and_8() -> bool:
        # Check if 7.0 <= device_capability < 8.0
        if not torch.cuda.is_available():
            return False
        capability = torch.cuda.get_device_capability()
        major, minor = capability
        cc = major + minor / 10.0
        return 7.0 <= cc < 8.0

    if is_gpu_capability_between_7_and_8():
        # V100 and similar architectures don't support some kernels or BF16 effectively
        configs.dtype = "fp32"
        configs.triangle_attention = "torch"
        configs.triangle_multiplicative = "torch"
        logger.info(
            "Enforcing FP32 and torch kernels for compatibility with detected "
            "GPU (Compute Capability 7.x)."
        )
    return configs


def run() -> None:
    """
    Initialize and execute the inference pipeline.
    """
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

    arg_str = parse_sys_args()
    configs = {**configs_base, **{"data": data_configs}, **inference_configs}
    # 1. First pass to get model_name
    configs = parse_configs(
        configs=configs,
        arg_str=arg_str,
        fill_required_with_null=True,
    )
    model_name = configs.model_name

    # 2. Get model specifics and merge into base defaults
    base_configs = {**configs_base, **{"data": data_configs}, **inference_configs}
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
    logger.info(
        f"Using params for model {model_name}: "
        f"cycle={configs.model.N_cycle}, step={configs.sample_diffusion.N_step}"
    )
    model_name_parts = model_name.split("_", 3)
    if len(model_name_parts) == 4:
        _, model_size, model_feature, model_version = model_name_parts
    elif model_name == "protenix-v2":
        # The model naming convention has been simplified for newer versions.
        # Hardcoding these values here to maintain backward compatibility.
        model_size = "464M"
        model_feature = "default"
        model_version = "v2"
    else:
        model_size = "unknown"
        model_feature = "unknown"
        model_version = "unknown"
        logger.warning(
            "Unexpected model_name format '%s'; expected protenix_<size>_<feature>_<version>.",
            model_name,
        )
    logger.info(
        f"Inference by Protenix: model_size: {model_size}, "
        f"with_feature: {model_feature.replace('-', ', ')}, "
        f"model_version: {model_version}, dtype: {configs.dtype}"
    )
    configs = update_gpu_compatible_configs(configs)
    logger.info(
        f"Triangle kernels: multiplicative={configs.triangle_multiplicative}, "
        f"attention={configs.triangle_attention}"
    )
    logger.info(
        f"Optimization: shared_vars_cache={configs.enable_diffusion_shared_vars_cache}, "
        f"efficient_fusion={configs.enable_efficient_fusion}, tf32={configs.enable_tf32}"
    )
    download_inference_cache(configs)
    main(configs)


if __name__ == "__main__":
    configs_base["model"]["N_cycle"] = 10
    configs_base["sample_diffusion"]["N_sample"] = 5
    configs_base["sample_diffusion"]["N_step"] = 200
    run()
