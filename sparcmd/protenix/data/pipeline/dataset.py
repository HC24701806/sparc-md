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

import csv
import glob
import json
import os
import random
import math
import re
import tempfile
import traceback
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from biotite.structure.atoms import AtomArray
from ml_collections.config_dict import ConfigDict
from torch.utils.data import Dataset

from protenix.data.constants import EvaluationChainInterface
from protenix.data.constraint.constraint_featurizer import ConstraintFeatureGenerator
from protenix.data.core.featurizer import Featurizer
from protenix.data.msa.msa_featurizer import MSAFeaturizer
from protenix.data.pipeline import md_io
from protenix.data.pipeline.data_pipeline import DataPipeline
from protenix.data.template.template_featurizer import TemplateFeaturizer
from protenix.data.tokenizer import TokenArray
from protenix.data.utils import (
    data_type_transform,
    get_antibody_clusters,
    make_dummy_feature,
)
from protenix.utils.cropping import CropData
from protenix.utils.file_io import (
    dump_gzip_pickle,
    load_gzip_pickle,
    read_indices_csv,
)
from protenix.utils.logger import get_logger
from protenix.utils.torch_utils import dict_to_tensor


logger = get_logger(__name__)



class BaseSingleDataset(Dataset):
    """Source-independent processing for one molecular trajectory dataset.

    Concrete subclasses provide indices, topology data, and coordinates. This
    class applies filtering, cropping, featurization, and temporal sampling and
    returns a feature/label dictionary from each ``__getitem__`` call.
    """

    def __init__(
        self,
        bioassembly_dict_dir: Optional[Union[str, Path]],
        indices_fpath: Union[str, Path],
        cropping_configs: dict[str, Any],
        mmcif_dir: Optional[Union[str, Path]] = None,
        msa_featurizer: Optional[MSAFeaturizer] = None,
        template_featurizer: Optional[TemplateFeaturizer] = None,
        name: str = None,
        **kwargs,
    ) -> None:
        super(BaseSingleDataset, self).__init__()

        # Configs
        self.mmcif_dir = mmcif_dir
        self.bioassembly_dict_dir = bioassembly_dict_dir
        self.indices_fpath = indices_fpath
        self.cropping_configs = cropping_configs
        self.name = name
        self.stage = kwargs.get("stage", None)
        # General dataset configs
        self.ref_pos_augment = kwargs.get("ref_pos_augment", True)
        self.lig_atom_rename = kwargs.get("lig_atom_rename", False)
        self.reassign_continuous_chain_ids = kwargs.get(
            "reassign_continuous_chain_ids", False
        )
        self.shuffle_mols = kwargs.get("shuffle_mols", False)
        self.shuffle_sym_ids = kwargs.get("shuffle_sym_ids", False)

        # Typically used for test sets
        self.find_pocket = kwargs.get("find_pocket", False)
        self.find_all_pockets = kwargs.get("find_all_pockets", False)  # for dev
        self.find_eval_chain_interface = kwargs.get("find_eval_chain_interface", False)
        self.group_by_pdb_id = kwargs.get("group_by_pdb_id", False)  # for test set
        self.sort_by_n_token = kwargs.get("sort_by_n_token", False)

        # Typically used for training set
        self.random_sample_if_failed = kwargs.get("random_sample_if_failed", False)
        self.max_retries = kwargs.get("max_retries")
        self.use_reference_chains_only = kwargs.get("use_reference_chains_only", False)
        self.is_distillation = kwargs.get("is_distillation", False)

        # MD trajectory configs
        self.downsample = kwargs.get("downsample", -1)
        self.dump_embeddings = kwargs.get("dump_embeddings", False)
        self.phase = kwargs.get("phase", "base")
        self.W_H = kwargs.get("W_H", 30)
        self.block_size = kwargs.get("block_size", 4)
        self.min_time_interval = kwargs.get("min_time_interval", None)
        self.max_time_interval = kwargs.get("max_time_interval", None)

        self.frame_interval = kwargs.get("frame_interval", None)
        if self.frame_interval is None or float(self.frame_interval) <= 0:
            raise ValueError(
                f"[{self.name}] frame_interval must be set to a positive value "
                "(native ns between stored frames) in the dataset's base_info."
            )
        self.frame_interval = float(self.frame_interval)
        self.std_time_interval = kwargs.get("std_int", None)
        self.std_int = self.std_time_interval if self.stage == "val" or self.phase == "pt" else None

        # Configs for data filters
        self.max_n_token = kwargs.get("max_n_token", -1)
        self.min_n_token = kwargs.get("min_n_token", -1)
        self.pdb_list = kwargs.get("pdb_list", None)
        if len(self.pdb_list) == 0:
            self.pdb_list = None
        # Used for removing rows in the indices list. Column names and excluded values are specified in this dict.
        self.exclusion_dict = kwargs.get("exclusion", {})
        self.limits = kwargs.get(
            "limits", -1
        )  # Limit number of indices rows, mainly for test
        # Configs for constraint
        self.constraint = kwargs.get("constraint", {})
        if self.constraint.get("enable", False):
            logger.info(f"[{self.name}] constraint config: {self.constraint}")
            # Do not rely on new files for users who do not use constraint feature
            self.ab_top2_clusters = get_antibody_clusters()
            self.constraint_generator = ConstraintFeatureGenerator(
                self.constraint, self.ab_top2_clusters
            )

        self.error_dir = kwargs.get("error_dir", None)
        if self.error_dir is not None:
            os.makedirs(self.error_dir, exist_ok=True)

        self.msa_featurizer = msa_featurizer
        self.template_featurizer = template_featurizer

        # Concrete subclasses load source-specific indices.
        self.indices_list = self.read_indices_list(indices_fpath)

        self.indices_list = self.indices_list.reset_index(drop=True)
        self.preprocess_indices_list(kwargs)
        self.indices_list["frame_id"] = self.indices_list["frame_id"].astype(int)

        # Map each trajectory name to its positional row in indices_list so
        # __getitem__ can fetch the sample_indice / bioassembly for a traj_name.
        self._traj_to_rowidx = {
            t: i for i, t in enumerate(self.indices_list["traj_name"].tolist())
        }

    @staticmethod
    def read_pdb_list(pdb_list: Union[list, str]) -> Optional[list]:
        """
        Reads a list of PDB IDs from a file or directly from a list.

        Args:
            pdb_list: A list of PDB IDs or a file path containing PDB IDs.

        Returns:
            A list of PDB IDs if the input is valid, otherwise None.
        """
        if pdb_list is None:
            return None

        if isinstance(pdb_list, list):
            return pdb_list

        with open(pdb_list, "r") as f:
            pdb_filter_list = []
            for l in f.readlines():
                l = l.strip()
                if l:
                    pdb_filter_list.append(l)
        return pdb_filter_list

    def read_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        """Load source-specific sample indices in a concrete dataset class."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement read_indices_list()"
        )

    def _get_bioassembly(self, traj_name: str) -> dict:
        """Load source-specific topology data in a concrete dataset class."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _get_bioassembly()"
        )

    def _load_coords(self, traj_name: str) -> np.ndarray:
        """Load source-specific trajectory coordinates in a concrete class."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _load_coords()"
        )

    def _process_indices_list(self, indices_list: pd.DataFrame) -> pd.DataFrame:
        """
        Apply source-independent filtering and ordering to loaded indices.

        Args:
            indices_list: Source-specific indices to filter and order.

        Returns:
            A DataFrame containing the processed indices.
        """
        num_data = len(indices_list)
        self.check_indices_list(indices_list, "initial loading")
        logger.info(f"#Rows in indices list: {num_data}")
        # Filter by pdb_list
        if self.pdb_list is not None:
            pdb_filter_list = set(self.read_pdb_list(pdb_list=self.pdb_list))
            indices_list = indices_list[indices_list["pdb_id"].isin(pdb_filter_list)]
            logger.info(f"[filtered by pdb_list] #Rows: {len(indices_list)}")
            self.check_indices_list(indices_list, "pdb_list filtering")

        # Filter by max_n_token
        if self.max_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) <= self.max_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by n_token ({self.max_n_token})] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"max_n_token ({self.max_n_token}) filtering"
            )

        if self.min_n_token > 0:
            valid_mask = indices_list["num_tokens"].astype(int) >= self.min_n_token
            removed_list = indices_list[~valid_mask]
            indices_list = indices_list[valid_mask]
            logger.info(f"[removed] #Rows: {len(removed_list)}")
            logger.info(f"[removed] #PDB: {removed_list['pdb_id'].nunique()}")
            logger.info(
                f"[filtered by min_n_token ({self.min_n_token})] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"min_n_token ({self.min_n_token}) filtering"
            )

        # Filter by exclusion_dict
        for col_name, exclusion_list in self.exclusion_dict.items():
            cols = col_name.split("|")
            exclusion_set = {tuple(excl.split("|")) for excl in exclusion_list}

            def is_valid(row):
                return tuple(row[col] for col in cols) not in exclusion_set

            valid_mask = indices_list.apply(is_valid, axis=1)
            indices_list = indices_list[valid_mask].reset_index(drop=True)
            logger.info(
                f"[Excluded by {col_name} -- {exclusion_list}] #Rows: {len(indices_list)}"
            )
            self.check_indices_list(
                indices_list, f"exclusion_dict ({col_name}) filtering"
            )
        self.print_data_stats(indices_list)

        # Group by pdb_id
        # A list of dataframe. Each contains one pdb with multiple rows.
        if self.group_by_pdb_id:
            indices_list = [
                df.reset_index() for _, df in indices_list.groupby("pdb_id", sort=True)
            ]

        if self.sort_by_n_token:
            # Sort the dataset in a descending order, so that if OOM it will raise Error at an early stage.
            if self.group_by_pdb_id:
                indices_list = sorted(
                    indices_list,
                    key=lambda df: int(df["num_tokens"].iloc[0]),
                    reverse=True,
                )
            else:
                indices_list = indices_list.sort_values(
                    by="num_tokens", key=lambda x: x.astype(int), ascending=False
                ).reset_index(drop=True)

        if self.find_eval_chain_interface:
            # Remove data that does not contain eval_type in the EvaluationChainInterface list
            if self.group_by_pdb_id:
                indices_list = [
                    df
                    for df in indices_list
                    if len(
                        set(df["eval_type"].to_list()).intersection(
                            set(EvaluationChainInterface)
                        )
                    )
                    > 0
                ]
            else:
                # Vectorized equivalent of:
                #   indices_list[indices_list["eval_type"].apply(lambda x: x in EvaluationChainInterface)]
                # .isin() checks each element of the Series against the set, same semantics as the lambda.
                indices_list = indices_list[
                    indices_list["eval_type"].isin(EvaluationChainInterface)
                ]
            self.check_indices_list(indices_list, "find_eval_chain_interface filtering")
        if self.limits > 0 and len(indices_list) > self.limits:
            logger.info(
                f"Limit indices list size from {len(indices_list)} to {self.limits}"
            )
            indices_list = indices_list[: self.limits]
            self.check_indices_list(indices_list, "limits filtering")
        return indices_list

    def filter_traj_list(self):
        if self.downsample > 0:
            random.seed(66)
            if self.downsample < len(self.traj_name_list):
                random_index = random.sample(
                    range(len(self.traj_name_list)), self.downsample
                )
                self.traj_name_list = [
                    self.traj_name_list[i] for i in random_index
                ]

    def preprocess_indices_list(self, kwargs):
        # traj_name is assigned during discovery (one row per trajectory); there
        # is no per-frame pdb_id suffix to parse anymore.
        if "traj_name" not in self.indices_list.columns:
            self.indices_list["traj_name"] = self.indices_list["pdb_id"]
        self.indices_list["frame_id"] = 0
        traj_name2num_tokens = pd.Series(
            self.indices_list["num_tokens"].values,
            index=self.indices_list["traj_name"].values,
        ).to_dict()
        token_crop_size = kwargs.get("token_crop_size", 800)

        self.traj_name_list = sorted(list(set(self.indices_list.traj_name)))
        random.seed(66)
        random.shuffle(self.traj_name_list)
        self.traj_name_list = [x for x in self.traj_name_list if "16pk_A" not in x]
        if not self.dump_embeddings:
            self.traj_name_list = [x for x in self.traj_name_list if int(traj_name2num_tokens[x]) <= token_crop_size]
        precomputed_emb_dir = kwargs.get("precomputed_emb_dir", None)
        self.precomputed_emb_dir = (
            Path(precomputed_emb_dir) if precomputed_emb_dir else None
        )
        if self.precomputed_emb_dir is not None:
            # load universal embedding across dataset
            # Interrupted atomic writes leave .pt.tmp files; these are not
            # complete embeddings and must never hide a missing system.
            saved_traj_names = {
                p.stem for p in self.precomputed_emb_dir.glob("*.pt") if p.is_file()
            }
            if self.dump_embeddings:
                self.traj_name_list = [
                    x for x in self.traj_name_list if self._get_system_name(x) not in saved_traj_names
                ]
            else:
                self.traj_name_list = [
                    x for x in self.traj_name_list if self._get_system_name(x) in saved_traj_names
                ]

        self.filter_traj_list()
        self.traj_name_list = sorted(self.traj_name_list)
        split_id = kwargs.get("split_id", -1)
        total_split = kwargs.get("total_split", -1)
        if split_id >= 0 and total_split > 0:
            import math

            total_len = len(self.traj_name_list)
            split_num = math.ceil(total_len / total_split)
            self.traj_name_list = self.traj_name_list[
                split_id * split_num : (split_id + 1) * split_num
            ]

    def check_indices_list(self, indices_list, step_name: str = ""):
        if len(indices_list) == 0:
            msg = "After filtering, the dataset is empty."
            if step_name:
                msg = f"After {step_name}, the dataset is empty."
            raise ValueError(msg)

    def print_data_stats(self, df: pd.DataFrame) -> None:
        """
        Prints statistics about the dataset, including the distribution of molecular group types.

        Args:
            df: A DataFrame containing the indices list.
        """
        if self.name:
            logger.info("-" * 10 + f" Dataset {self.name}" + "-" * 10)
        if "mol_1_type" not in df.columns or "mol_2_type" not in df.columns:
            logger.info(f"Final pdb ids: {len(set(df.pdb_id.tolist()))}")
            logger.info("-" * 30)
            return
        col1 = df["mol_1_type"].astype(str)
        col2 = df["mol_2_type"].astype(str).str.replace("nan", "intra", regex=False)
        lo = np.where(col1.values <= col2.values, col1.values, col2.values)
        hi = np.where(col1.values <= col2.values, col2.values, col1.values)
        df["mol_group_type"] = np.char.add(np.char.add(lo, "_"), hi)

        group_size_dict = dict(df["mol_group_type"].value_counts())
        for i, n_i in group_size_dict.items():
            logger.info(f"{i}: {n_i}/{len(df)}({round(n_i*100/len(df), 2)}%)")

        logger.info("-" * 30)
        if "cluster_id" in df.columns:
            n_cluster = df["cluster_id"].nunique()
            for i in group_size_dict:
                n_i = df[df["mol_group_type"] == i]["cluster_id"].nunique()
                logger.info(f"{i}: {n_i}/{n_cluster}({round(n_i*100/n_cluster, 2)}%)")
            logger.info("-" * 30)

        logger.info(f"Final pdb ids: {len(set(df.pdb_id.tolist()))}")
        logger.info("-" * 30)

    def __len__(self) -> int:
        return len(self.traj_name_list)

    def save_error_data(self, idx: int, error_message: str) -> None:
        """
        Saves the error data for a specific index to a JSON file in the error directory.

        Args:
            idx: The index of the data sample that caused the error.
            error_message: The error message to be saved.
        """
        if self.error_dir is not None:
            sample_indice = self._get_sample_indice(idx=idx)
            data = sample_indice.to_dict()
            data["error"] = error_message

            chain_1_id = sample_indice.get("chain_1_id", "NA")
            chain_2_id = sample_indice.get("chain_2_id", "NA")
            filename = f"{sample_indice.pdb_id}-{chain_1_id}-{chain_2_id}.json"
            fpath = os.path.join(self.error_dir, filename)
            if not os.path.exists(fpath):
                with open(fpath, "w") as f:
                    json.dump(data, f)

    def get_time_interval(self, traj_name: str, spacing: float, **kwargs) -> float:
        # Physical ns between the selected (subsampled) frames.
        return self.frame_interval * spacing

    def get_spacing(self, traj_name: str, traj_length: int, **kwargs) -> int:
        if self.std_int is not None:
            return max(round(self.std_int / self.frame_interval), 1)

        t = math.exp(random.uniform(math.log(self.min_time_interval), math.log(self.max_time_interval)))
        spacing = int(t // self.frame_interval)
        return max(spacing, 1)

    def _get_system_name(self, traj_name: str) -> str:
        """Strip replicate suffix to get the system identifier."""
        parts = traj_name.rsplit("_", 1)
        if len(parts) == 2:
            return parts[0]
        return traj_name

    def __getitem__(self, idx: int):
        """
        Retrieves a single (unbatched) data sample, capping the window length by its own atom count.
        If an error occurs, it either raises or randomly samples another index.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A dictionary containing the processed data sample.
        """
        retries = 0
        while True:
            item = self._load_traj(idx)
            max_len = (300000 // item["coords_cropped"].shape[1]) // self.block_size * self.block_size + 1
            try:
                return self._build_windows(item, max_len)
            except Exception:
                if not self.random_sample_if_failed or (self.max_retries is not None and retries >= self.max_retries):
                    raise
                retries += 1
                idx = random.choice(range(len(self.traj_name_list)))

    def _load_traj(self, idx: int) -> dict[str, Any]:
        """Load features, cropped coordinates and frame spacing for one trajectory, resampling on failure.

        Args:
            idx: The index of the trajectory to load.

        Returns:
            dict with data, coords_cropped, traj_length, spacing, traj_name.
        """
        retries = 0
        while True:
            try:
                traj_name = self.traj_name_list[idx]
                row_idx = self._traj_to_rowidx[traj_name]

                data = self.process_one(row_idx, return_atom_token_array=True)
                selected_token_indices = data["basic"]["selected_token_indices"]
                if selected_token_indices is not None:
                    assert selected_token_indices.shape[0] == selected_token_indices.max() - selected_token_indices.min() + 1

                full_parsed = self._get_bioassembly(traj_name)["bioassembly_dict"]["atom_array"]
                crop_map = md_io.build_coord_index_map(md_io.raw_atom_keys(full_parsed), data["cropped_atom_array"])

                coords = self._load_coords(traj_name)
                traj_length = coords.shape[0]
                spacing = self.get_spacing(traj_name, traj_length)
                coords_cropped = coords[:, crop_map, :]

                if traj_length == 1:
                    raise ValueError(f"training traj length must be larger than 1")

                return dict(data=data, coords_cropped=coords_cropped, traj_length=traj_length, spacing=spacing, traj_name=traj_name)

            except Exception as e:
                if self.random_sample_if_failed:
                    if self.max_retries is not None and retries >= self.max_retries:
                        raise
                    retries += 1
                    idx = random.choice(range(len(self.traj_name_list)))
                    continue
                else:
                    raise Exception(e)

    def _build_windows(self, item: dict[str, Any], max_len: int) -> dict[str, Any]:
        """Sample one window from a loaded trajectory and write its frames into the label dict.

        Args:
            item: output of _load_traj.
            max_len: upper bound on the window length (frames), set by the padded atom count.

        Returns:
            dict: the data sample.
        """
        data = item["data"]
        coords_cropped = item["coords_cropped"]
        traj_length = item["traj_length"]
        spacing = item["spacing"]
        traj_name = item["traj_name"]
        block_sampled_len = (traj_length - 1) // (spacing * self.block_size) * self.block_size + 1
        if self.stage == "train":
            min_len = 2 * self.block_size + 1
            chosen_len = (self.W_H + 2 * self.block_size - 1) // self.block_size * self.block_size + 1
            chosen_len = min(chosen_len, min(max_len, block_sampled_len))
            if chosen_len < min_len:
                raise ValueError(f"chosen_len ({chosen_len}) cannot be smaller than min_len ({min_len}); reduce frame interval")
            last_start = traj_length - (chosen_len - 1) * spacing
            start = random.choice(range(0, max(last_start, 1), max(1, self.block_size // 2)))
        else:
            chosen_len = block_sampled_len
            start = 0

        for i in range(chosen_len):
            frame = torch.tensor(coords_cropped[start + i * spacing].astype(np.float32))
            data["label_dict"][f"coordinate_{i}"] = frame[None] if self.stage == "train" else frame

        data["label_dict"]["traj_len"] = chosen_len
        data["input_feature_dict"]["time_interval"] = self.get_time_interval(traj_name, spacing, traj_length=traj_length)
        data["input_feature_dict"]["frame0_coordinate_mask"] = data["label_dict"]["coordinate_mask"]

        return data

    def _get_bioassembly_data(
        self, idx: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sample_indice = self._get_sample_indice(idx=idx)
        traj_name = sample_indice["traj_name"]
        entry = self._get_bioassembly(traj_name)
        bioassembly_dict = deepcopy(entry["bioassembly_dict"])
        bioassembly_dict["pdb_id"] = sample_indice.pdb_id
        bioassembly_dict_fpath = entry.get("bioassembly_dict_fpath")

        entity_pair_to_chain_pairs = bioassembly_dict.get("entity_pair_to_chain_pairs")
        if sample_indice["type"] == "interface" and entity_pair_to_chain_pairs:
            entity1 = sample_indice.entity_1_id
            entity2 = sample_indice.entity_2_id
            chain_pairs = entity_pair_to_chain_pairs.get((entity1, entity2))
            chain1, chain2 = random.choice(chain_pairs)
            new_sample_indice = deepcopy(sample_indice)
            new_sample_indice["chain_1_id"] = chain1
            new_sample_indice["chain_2_id"] = chain2
            return new_sample_indice, bioassembly_dict, bioassembly_dict_fpath
        else:
            return sample_indice, bioassembly_dict, bioassembly_dict_fpath

    @staticmethod
    def _reassign_atom_array_chain_id(atom_array: AtomArray):
        """
        In experiments conducted to observe overfitting effects using training sets,
        the pre-stored AtomArray in the training set may experience issues with discontinuous chain IDs due to filtering.
        Consequently, a temporary patch has been implemented to resolve this issue.

        e.g. 3x6u asym_id_int = [0, 1, 2, ... 18, 20] -> reassigned_asym_id_int [0, 1, 2, ..., 18, 19]
        """

        def _get_contiguous_array(array):
            array_uniq = np.sort(np.unique(array))
            return np.searchsorted(array_uniq, array)

        atom_array.asym_id_int = _get_contiguous_array(atom_array.asym_id_int)
        atom_array.entity_id_int = _get_contiguous_array(atom_array.entity_id_int)
        atom_array.sym_id_int = _get_contiguous_array(atom_array.sym_id_int)
        return atom_array

    @staticmethod
    def _shuffle_array_based_on_mol_id(token_array: TokenArray, atom_array: AtomArray):
        """
        Shuffle both token_array and atom_array.
        Atoms/tokens with the same mol_id will be shuffled as a integrated component.
        """

        # Get token mol_id
        centre_atom_indices = token_array.get_annotation("centre_atom_index")
        token_mol_id = atom_array[centre_atom_indices].mol_id

        # Get unique molecule IDs and shuffle them in place
        shuffled_mol_ids = np.unique(token_mol_id).copy()
        np.random.shuffle(shuffled_mol_ids)

        # Get shuffled token indices
        original_token_indices = np.arange(len(token_mol_id))
        shuffled_token_indices = []
        for mol_id in shuffled_mol_ids:
            mol_token_indices = original_token_indices[token_mol_id == mol_id]
            shuffled_token_indices.append(mol_token_indices)
        shuffled_token_indices = np.concatenate(shuffled_token_indices)

        # Get shuffled token and atom array
        # Use `CropData.select_by_token_indices` to shuffle safely
        (
            token_array,
            atom_array,
        ) = CropData.select_by_token_indices(
            token_array=token_array,
            atom_array=atom_array,
            selected_token_indices=shuffled_token_indices,
        )

        return token_array, atom_array

    @staticmethod
    def _assign_random_sym_id(atom_array: AtomArray):
        """
        Assign random sym_id for chains of the same entity_id
        e.g.
        when entity_id = 0
            sym_id_int = [0, 1, 2] -> random_sym_id_int = [2, 0, 1]
        when entity_id = 1
            sym_id_int = [0, 1, 2, 3] -> random_sym_id_int = [3, 0, 1, 2]
        """

        def _shuffle(x):
            x_unique = np.sort(np.unique(x))
            x_shuffled = x_unique.copy()
            np.random.shuffle(x_shuffled)  # shuffle in-place
            indices = np.searchsorted(x_unique, x)
            return x_shuffled[indices].copy()

        for entity_id in np.unique(atom_array.label_entity_id):
            mask = atom_array.label_entity_id == entity_id
            atom_array.sym_id_int[mask] = _shuffle(atom_array.sym_id_int[mask])
        return atom_array

    def process_one(
        self,
        idx: int,
        return_atom_token_array: bool = False,
        only_return_label: bool = False,
    ) -> dict[str, dict]:
        """
        Processes a single data sample by retrieving bioassembly data, applying various transformations, and cropping the data.
        It then extracts features and labels, and optionally returns the processed atom and token arrays.

        Args:
            idx: The index of the data sample to process.
            return_atom_token_array: Whether to return the processed atom and token arrays.

        Returns:
            A dict containing the input features, labels, basic_info and optionally the processed atom and token arrays.
        """

        (
            sample_indice,
            bioassembly_dict,
            bioassembly_dict_fpath,
        ) = self._get_bioassembly_data(idx=idx)

        if self.use_reference_chains_only:
            # Get the reference chains
            ref_chain_ids = [sample_indice.chain_1_id, sample_indice.chain_2_id]
            if sample_indice.type == "chain":
                ref_chain_ids.pop(-1)
            # Remove other chains from the bioassembly_dict
            # Remove them safely using the crop method
            token_centre_atom_indices = bioassembly_dict["token_array"].get_annotation(
                "centre_atom_index"
            )
            token_chain_id = bioassembly_dict["atom_array"][
                token_centre_atom_indices
            ].chain_id
            is_ref_chain = np.isin(token_chain_id, ref_chain_ids)
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
            ) = CropData.select_by_token_indices(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
                selected_token_indices=np.arange(len(is_ref_chain))[is_ref_chain],
            )

        if self.shuffle_mols:
            (
                bioassembly_dict["token_array"],
                bioassembly_dict["atom_array"],
            ) = self._shuffle_array_based_on_mol_id(
                token_array=bioassembly_dict["token_array"],
                atom_array=bioassembly_dict["atom_array"],
            )

        if self.shuffle_sym_ids:
            bioassembly_dict["atom_array"] = self._assign_random_sym_id(
                bioassembly_dict["atom_array"]
            )

        if self.reassign_continuous_chain_ids:
            bioassembly_dict["atom_array"] = self._reassign_atom_array_chain_id(
                bioassembly_dict["atom_array"]
            )

        if hasattr(bioassembly_dict["atom_array"], "entity_mol_id"):
            max_entity_mol_id = bioassembly_dict["atom_array"].entity_mol_id.max()
        else:
            max_entity_mol_id = 0

        # Crop
        (
            crop_method,
            cropped_token_array,
            cropped_atom_array,
            cropped_msa_features,
            cropped_template_features,
            reference_token_index,
        ) = self.crop(
            sample_indice=sample_indice,
            bioassembly_dict=bioassembly_dict,
            **self.cropping_configs,
        )

        feat, label, label_full = self.get_feature_and_label(
            idx=idx,
            token_array=cropped_token_array,
            atom_array=cropped_atom_array,
            msa_features=cropped_msa_features,
            template_features=cropped_template_features,
            full_atom_array=bioassembly_dict["atom_array"],
            is_spatial_crop="spatial" in crop_method.lower(),
            max_entity_mol_id=max_entity_mol_id,
        )

        # Basic info, e.g. dimension related items
        basic_info = {
            "pdb_id": (
                bioassembly_dict["pdb_id"]
                if self.is_distillation is False
                else sample_indice["pdb_id"]
            ),
            "N_asym": torch.tensor([len(torch.unique(feat["asym_id"]))]),
            "N_token": torch.tensor([feat["token_index"].shape[0]]),
            "N_atom": torch.tensor([feat["atom_to_token_idx"].shape[0]]),
            "N_msa": torch.tensor([feat["msa"].shape[0]]),
            "bioassembly_dict_fpath": bioassembly_dict_fpath,
            "N_msa_prot_pair": torch.tensor([feat["prot_pair_num_alignments"]]),
            "N_msa_prot_unpair": torch.tensor([feat["prot_unpair_num_alignments"]]),
            "N_msa_rna_pair": torch.tensor([feat["rna_pair_num_alignments"]]),
            "N_msa_rna_unpair": torch.tensor([feat["rna_unpair_num_alignments"]]),
        }

        if only_return_label:
            return label, basic_info

        for mol_type in ("protein", "ligand", "rna", "dna"):
            abbr = {"protein": "prot", "ligand": "lig"}
            abbr_type = abbr.get(mol_type, mol_type)
            mol_type_mask = feat[f"is_{mol_type}"].bool()
            n_atom = int(mol_type_mask.sum(dim=-1).item())
            n_token = len(torch.unique(feat["atom_to_token_idx"][mol_type_mask]))
            basic_info[f"N_{abbr_type}_atom"] = torch.tensor([n_atom])
            basic_info[f"N_{abbr_type}_token"] = torch.tensor([n_token])

        # Add chain level chain_id
        asymn_id_to_chain_id = {
            atom.asym_id_int: atom.chain_id for atom in cropped_atom_array
        }
        chain_id_list = [
            asymn_id_to_chain_id[asymn_id_int]
            for asymn_id_int in sorted(asymn_id_to_chain_id.keys())
        ]
        basic_info["chain_id"] = chain_id_list

        data = {
            "input_feature_dict": feat,
            "label_dict": label,
            "label_full_dict": label_full,
            "basic": basic_info,
        }

        if return_atom_token_array:
            data["cropped_atom_array"] = cropped_atom_array
            data["cropped_token_array"] = cropped_token_array

        # precomputed embedding
        if self.precomputed_emb_dir is not None and bioassembly_dict.get("traj_name"):
            traj_name = bioassembly_dict["traj_name"]
            load_path = self.precomputed_emb_dir / f"{self._get_system_name(traj_name)}.pt"
            if os.path.exists(load_path):
                emb = torch.load(
                    load_path, map_location="cpu", weights_only=False
                )
                data["input_feature_dict"].update(emb)
                assert (
                    emb["s"].shape[0]
                    == emb["z"].shape[0]
                    == data["input_feature_dict"]["token_index"].shape[0]
                )

        # SPARC-MD's crop does not return `selected_token_indices`; expose None so
        # the trajectory __getitem__ can skip its contiguity assertion.
        data["basic"]["selected_token_indices"] = None

        return data

    def crop(
        self,
        sample_indice: pd.Series,
        bioassembly_dict: dict[str, Any],
        crop_size: int,
        method_weights: list[float],
        contiguous_crop_complete_lig: bool = True,
        spatial_crop_complete_lig: bool = True,
        drop_last: bool = True,
        remove_metal: bool = True,
    ) -> tuple[str, TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        """
        Crops the bioassembly data based on the specified configurations.

        Returns:
            A tuple containing the cropping method, cropped token array, cropped atom array,
                cropped MSA features, and cropped template features.
        """
        return DataPipeline.crop(
            one_sample=sample_indice,
            bioassembly_dict=bioassembly_dict,
            crop_size=crop_size,
            msa_featurizer=self.msa_featurizer,
            template_featurizer=self.template_featurizer,
            method_weights=method_weights,
            contiguous_crop_complete_lig=contiguous_crop_complete_lig,
            spatial_crop_complete_lig=spatial_crop_complete_lig,
            drop_last=drop_last,
            remove_metal=remove_metal,
        )

    def _get_sample_indice(self, idx: int) -> pd.Series:
        """
        Retrieves the sample indice for a given index. If the dataset is grouped by PDB ID, it returns the first row of the PDB-idx.
        Otherwise, it returns the row at the specified index.

        Args:
            idx: The index of the data sample to retrieve.

        Returns:
            A pandas Series containing the sample indice.
        """
        if self.group_by_pdb_id:
            # Row-0 of PDB-idx
            sample_indice = self.indices_list[idx].iloc[0]
        else:
            sample_indice = self.indices_list.iloc[idx]
        return sample_indice

    def _get_pdb_indice(self, idx: int) -> pd.core.series.Series:
        if self.group_by_pdb_id:
            pdb_indice = self.indices_list[idx].copy()
        else:
            pdb_indice = self.indices_list.iloc[idx : idx + 1].copy()
        return pdb_indice

    def _get_eval_chain_interface_mask(
        self, idx: int, atom_array_chain_id: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        """
        Retrieves the evaluation chain/interface mask for a given index.

        Args:
            idx: The index of the data sample.
            atom_array_chain_id: An array containing the chain IDs of the atom array.

        Returns:
            A tuple containing the evaluation type, cluster ID, chain 1 mask, and chain 2 mask.
        """
        if self.group_by_pdb_id:
            df = self.indices_list[idx]
        else:
            df = self.indices_list.iloc[idx : idx + 1]

        # Only consider chain/interfaces defined in EvaluationChainInterface
        df = df[df["eval_type"].isin(EvaluationChainInterface)].copy()
        if len(df) < 1:
            raise ValueError("Cannot find a chain/interface for evaluation in the PDB.")

        def get_atom_mask(row):
            chain_1_mask = atom_array_chain_id == row["chain_1_id"]
            if row["type"] == "chain":
                chain_2_mask = chain_1_mask
            else:
                chain_2_mask = atom_array_chain_id == row["chain_2_id"]
            chain_1_mask = torch.tensor(chain_1_mask).bool()
            chain_2_mask = torch.tensor(chain_2_mask).bool()
            if chain_1_mask.sum() == 0 or chain_2_mask.sum() == 0:
                return None, None
            return chain_1_mask, chain_2_mask

        df["chain_1_mask"], df["chain_2_mask"] = zip(*df.apply(get_atom_mask, axis=1))
        df = df[df["chain_1_mask"].notna()]  # drop NaN

        if len(df) < 1:
            raise ValueError(
                "Cannot find a chain/interface for evaluation in the atom_array."
            )

        eval_type = np.array(df["eval_type"].tolist())
        cluster_id = np.array(df["cluster_id"].tolist())
        # [N_eval, N_atom]
        chain_1_mask = torch.stack(df["chain_1_mask"].tolist())
        # [N_eval, N_atom]
        chain_2_mask = torch.stack(df["chain_2_mask"].tolist())

        return eval_type, cluster_id, chain_1_mask, chain_2_mask

    def get_constraint_feature(
        self,
        idx,
        atom_array,
        token_array,
        msa_features,
        max_entity_mol_id,
        full_atom_array,
    ):
        sample_indice = self._get_sample_indice(idx=idx)
        pdb_indice = self._get_pdb_indice(idx=idx)
        features_dict = {}
        (
            token_array,
            atom_array,
            msa_features,
            constraint_feature_dict,
            feature_info,
            log_dict,
            full_atom_array,
        ) = self.constraint_generator.generate(
            atom_array,
            token_array,
            sample_indice,
            pdb_indice,
            msa_features,
            max_entity_mol_id,
            full_atom_array,
        )
        features_dict["constraint_feature"] = constraint_feature_dict
        features_dict.update(feature_info)
        features_dict["constraint_log_info"] = log_dict
        return token_array, atom_array, features_dict, msa_features, full_atom_array

    def get_feature_and_label(
        self,
        idx: int,
        token_array: TokenArray,
        atom_array: AtomArray,
        msa_features: dict[str, Any],
        template_features: dict[str, Any],
        full_atom_array: AtomArray,
        is_spatial_crop: bool = True,
        max_entity_mol_id: int = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Get feature and label information for a given data point.
        It uses a Featurizer object to obtain input features and labels, and applies several
        steps to add other features and labels. Finally, it returns the feature dictionary, label
        dictionary, and a full label dictionary.

        Args:
            idx: Index of the data point.
            token_array: Token array representing the amino acid sequence.
            atom_array: Atom array containing atomic information.
            msa_features: Dictionary of MSA features.
            template_features: Dictionary of template features.
            full_atom_array: Full atom array containing all atoms.
            is_spatial_crop: Flag indicating whether spatial cropping is applied, by default True.
            max_entity_mol_id: Maximum entity mol ID in the full atom array.
        Returns:
            A tuple containing the feature dictionary and the label dictionary.

        Raises:
            ValueError: If the ligand cannot be found in the data point.
        """
        features_dict = {}
        if self.constraint.get("enable", False):
            (
                token_array,
                atom_array,
                features_dict,
                msa_features,
                full_atom_array,
            ) = self.get_constraint_feature(
                idx,
                atom_array,
                token_array,
                msa_features,
                max_entity_mol_id,
                full_atom_array,
            )

        # Get feature and labels from Featurizer
        feat = Featurizer(
            cropped_token_array=token_array,
            cropped_atom_array=atom_array,
            ref_pos_augment=self.ref_pos_augment,
            lig_atom_rename=self.lig_atom_rename,
        )
        features_dict.update(feat.get_all_input_features())
        labels_dict = feat.get_labels()

        # Permutation list for atom permutation
        features_dict["atom_perm_list"] = feat.get_atom_permutation_list()

        # Labels for multi-chain permutation
        # Note: the returned full_atom_array may contain fewer atoms than the input
        label_full_dict, full_atom_array = Featurizer.get_gt_full_complex_features(
            atom_array=full_atom_array,
            cropped_atom_array=atom_array,
            get_cropped_asym_only=is_spatial_crop,
        )

        # Masks for Pocket Metrics
        if self.find_pocket:
            # Get entity_id of the interested ligand
            sample_indice = self._get_sample_indice(idx=idx)
            if sample_indice.mol_1_type == "ligand":
                lig_entity_id = str(sample_indice.entity_1_id)
                lig_chain_id = str(sample_indice.chain_1_id)
            elif sample_indice.mol_2_type == "ligand":
                lig_entity_id = str(sample_indice.entity_2_id)
                lig_chain_id = str(sample_indice.chain_2_id)
            else:
                raise ValueError("Cannot find ligand from this data point.")
            # Make sure the cropped array contains interested ligand
            assert lig_entity_id in set(atom_array.label_entity_id)
            assert lig_chain_id in set(atom_array.chain_id)

            # Get asym ID of the specific ligand in the `main` pocket
            lig_asym_id = atom_array.label_asym_id[atom_array.chain_id == lig_chain_id]
            assert len(np.unique(lig_asym_id)) == 1
            lig_asym_id = lig_asym_id[0]
            ligands = [lig_asym_id]

            if self.find_all_pockets:
                # Get asym ID of other ligands with the same entity_id
                all_lig_asym_ids = set(
                    full_atom_array[
                        full_atom_array.label_entity_id == lig_entity_id
                    ].label_asym_id
                )
                ligands.extend(list(all_lig_asym_ids - set([lig_asym_id])))

            # Note: the `main` pocket is the 0-indexed one.
            # [N_pocket, N_atom], [N_pocket, N_atom].
            # If not find_all_pockets, then N_pocket = 1.
            interested_ligand_mask, pocket_mask = feat.get_lig_pocket_mask(
                atom_array=full_atom_array, lig_label_asym_id=ligands
            )

            label_full_dict["pocket_mask"] = pocket_mask
            label_full_dict["interested_ligand_mask"] = interested_ligand_mask

        # Masks for Chain/Interface Metrics
        if self.find_eval_chain_interface:
            (
                eval_type,
                cluster_id,
                chain_1_mask,
                chain_2_mask,
            ) = self._get_eval_chain_interface_mask(
                idx=idx, atom_array_chain_id=full_atom_array.chain_id
            )
            labels_dict["eval_type"] = eval_type  # [N_eval]
            labels_dict["cluster_id"] = cluster_id  # [N_eval]
            labels_dict["chain_1_mask"] = chain_1_mask  # [N_eval, N_atom]
            labels_dict["chain_2_mask"] = chain_2_mask  # [N_eval, N_atom]

        # Make dummy features for not implemented features
        dummy_feats = []
        if len(msa_features) == 0:
            dummy_feats.append("msa")
        else:
            msa_features = dict_to_tensor(msa_features)
            features_dict.update(msa_features)
        if len(template_features) == 0:
            dummy_feats.append("template")
        else:
            template_features = dict_to_tensor(template_features)
            features_dict.update(template_features)

        features_dict = make_dummy_feature(
            features_dict=features_dict, dummy_feats=dummy_feats
        )
        # Transform to right data type
        features_dict = data_type_transform(feat_or_label_dict=features_dict)
        labels_dict = data_type_transform(feat_or_label_dict=labels_dict)

        # Is_distillation
        features_dict["is_distillation"] = torch.tensor([self.is_distillation])
        if self.is_distillation is True:
            features_dict["resolution"] = torch.tensor([-1.0])
        return features_dict, labels_dict, label_full_dict


class AtlasSingleDataset(BaseSingleDataset):
    """Dataset backed by raw ATLAS-style PDB/XTC trajectories.

    This class owns filesystem discovery, topology parsing, trajectory loading,
    atom-order mapping, and the associated caches. BaseSingleDataset only
    orchestrates source-independent filtering, featurization, and windowing.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.data_root = kwargs.get("data_root", None)
        self.topology_format = kwargs.get("topology_format", "pdb")
        self.trajectory_format = kwargs.get("trajectory_format", "xtc")
        if self.topology_format != "pdb":
            raise ValueError(
                f"Unsupported topology_format {self.topology_format!r}; expected 'pdb'"
            )
        if self.trajectory_format != "xtc":
            raise ValueError(
                f"Unsupported trajectory_format {self.trajectory_format!r}; expected 'xtc'"
            )
        self.frame_stride = int(kwargs.get("frame_stride", 1) or 1)
        self.max_frames = int(kwargs.get("max_frames", -1))
        self._traj_paths: dict[str, tuple] = {}
        self._bioassembly_cache: dict[str, dict] = {}
        self._coords_cache: dict[str, np.ndarray] = {}
        self._cache_cap = int(kwargs.get("cache_trajectories", 64))
        super().__init__(*args, **kwargs)

    def _cache_put(self, cache: dict, key: str, value: Any) -> None:
        if key not in cache and len(cache) >= self._cache_cap:
            cache.pop(next(iter(cache)))
        cache[key] = value

    def _resolve_trajectories(self, system: str) -> list[tuple[str, tuple]]:
        """Resolve a split entry to topology/trajectory paths."""
        if self.data_root is None:
            raise ValueError(f"[{self.name}] data_root is required")

        root = Path(self.data_root)
        out: list[tuple[str, tuple]] = []
        protein_dir = root / system / "protein"
        pdb_path = protein_dir / f"{system}.pdb"
        if not pdb_path.exists():
            return []
        chain_id = system.split("_")[-1]
        for xtc in sorted(protein_dir.glob(f"{system}_prod_*_fit.xtc")):
            rep = xtc.name[len(f"{system}_prod_") : -len("_fit.xtc")]
            traj_name = f"{system}_{rep}"
            out.append((traj_name, (str(pdb_path), str(xtc), chain_id)))
        return out

    @staticmethod
    def _read_split_names(indices_fpath: Union[str, Path]) -> list[str]:
        df = pd.read_csv(indices_fpath)
        for col in ("name", "pdb_id", "chain", "system"):
            if col in df.columns:
                return df[col].astype(str).tolist()
        df = pd.read_csv(indices_fpath, header=None)
        return df.iloc[:, 0].astype(str).tolist()

    def _discover_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        """Build one index row per resolved raw trajectory."""
        rows = []
        systems = self._read_split_names(indices_fpath)
        for system in tqdm(systems, desc=f"[{self.name}] discovering trajectories"):
            for traj_name, paths in self._resolve_trajectories(system):
                self._traj_paths[traj_name] = paths
                try:
                    entry = self._get_bioassembly(traj_name)
                except Exception:
                    self._traj_paths.pop(traj_name, None)
                    continue
                for sample_index in entry["sample_indices_list"]:
                    row = dict(sample_index)
                    row["pdb_id"] = traj_name
                    row["traj_name"] = traj_name
                    rows.append(row)
        if not rows:
            raise ValueError(
                f"[{self.name}] No trajectories resolved from {indices_fpath} "
                f"under data_root {self.data_root}"
            )
        return pd.DataFrame(rows)

    def read_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        return self._process_indices_list(self._discover_indices_list(indices_fpath))

    def _bioassembly_path(self, traj_name: str) -> Optional[Path]:
        if self.bioassembly_dict_dir is None:
            return None
        key = self._get_system_name(traj_name)
        return Path(self.bioassembly_dict_dir) / f"{key}.pkl.gz"

    def _build_bioassembly(self, traj_name: str) -> dict:
        """Parse a raw PDB topology and create its AF3 bioassembly."""
        top_path, _, chain_id = self._traj_paths[traj_name]
        template = md_io.read_topology_pdb(top_path, chain_id=chain_id)
        raw_keys = md_io.raw_atom_keys(template)
        mmcif_string = md_io.atom_array_to_mmcif_string(template, entry_id=traj_name)
        sample_indices_list, bioassembly_dict = DataPipeline.get_data_from_mmcif(
            mmcif_string=mmcif_string, dataset="WeightedPDB"
        )
        if not sample_indices_list or bioassembly_dict.get("atom_array") is None:
            raise ValueError(f"Failed to build bioassembly for {traj_name}")

        bioassembly_dict["pdb_id"] = traj_name
        bioassembly_dict["traj_name"] = traj_name
        return {
            "bioassembly_dict": bioassembly_dict,
            "sample_indices_list": sample_indices_list,
            "coord_index_map": md_io.build_coord_index_map_auth(
                raw_keys, bioassembly_dict["atom_array"]
            ),
        }

    def _get_bioassembly(self, traj_name: str) -> dict:
        if traj_name in self._bioassembly_cache:
            return self._bioassembly_cache[traj_name]

        path = self._bioassembly_path(traj_name)
        if path is not None and path.exists():
            entry = load_gzip_pickle(path)
        else:
            entry = self._build_bioassembly(traj_name)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
                dump_gzip_pickle(entry, tmp)
                os.replace(tmp, path)

        entry["bioassembly_dict"]["traj_name"] = traj_name
        entry["bioassembly_dict_fpath"] = str(path) if path is not None else None
        self._cache_put(self._bioassembly_cache, traj_name, entry)
        return entry

    def _read_raw_traj(self, traj_name: str) -> np.ndarray:
        top_path, traj_path, _ = self._traj_paths[traj_name]
        return md_io.read_traj_xtc(traj_path, top_path)

    def _load_coords(self, traj_name: str) -> np.ndarray:
        """Load coordinates in parsed bioassembly atom order."""
        if traj_name in self._coords_cache:
            return self._coords_cache[traj_name]

        entry = self._get_bioassembly(traj_name)
        raw = self._read_raw_traj(traj_name)
        if self.frame_stride > 1:
            raw = raw[:: self.frame_stride]
        if self.max_frames > 0:
            raw = raw[: self.max_frames]
        coords = md_io.coords_to_parsed_order(raw, entry["coord_index_map"])
        self._cache_put(self._coords_cache, traj_name, coords)
        return coords


class InferenceDataset(BaseSingleDataset):
    """
    Dataset for inference from a single PDB or CIF file.
    """
    
    def __init__(
        self,
        input_file: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> None:
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
        self.base_time_interval = kwargs.pop("time_interval", 0.1)
        print("time_interval:", self.base_time_interval)
        self.dataset_type = "inference"
        
        # Handle precomputed_emb_path -> precomputed_emb_dir
        precomputed_emb_path = kwargs.pop("precomputed_emb_path", None)
        if precomputed_emb_path and "precomputed_emb_dir" not in kwargs:
            kwargs["precomputed_emb_dir"] = str(Path(precomputed_emb_path).parent)
        
        # Create output directories
        self.bioassembly_output_dir = self.output_dir / "bioassembly"
        self.bioassembly_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process input file
        self.cif_file = self._ensure_cif_format()
        self._generated_bioassembly_dict, self._generated_sample_indices = self._preprocess_cif()
        
        # Save indices to CSV
        self.indices_csv_path = self.output_dir / "indices.csv"
        pd.DataFrame(self._generated_sample_indices).to_csv(
            self.indices_csv_path, index=False, quoting=csv.QUOTE_NONNUMERIC
        )

        kwargs["mmcif_dir"] = str(self.output_dir)
        kwargs["bioassembly_dict_dir"] = str(self.bioassembly_output_dir)
        kwargs["indices_fpath"] = str(self.indices_csv_path)

        super().__init__(**kwargs)
        
        logger.info(f"InferenceDataset initialized: {len(self.traj_name_list)} trajectories from {self.input_file}")
    
    @staticmethod
    def _update_nested_dict(base: dict, update: dict) -> None:
        """Recursively update nested dictionary."""
        for k, v in update.items():
            if k in base and isinstance(base[k], dict) and isinstance(v, dict):
                InferenceDataset._update_nested_dict(base[k], v)
            else:
                base[k] = v

    def _pdb_to_cif(self, pdb_path: Path, cif_path: Path) -> None:
        """Convert PDB to CIF format."""
        from biotite.structure.io import load_structure, save_structure
        pdb_structure = load_structure(str(pdb_path))
        save_structure(str(cif_path), pdb_structure)
        logger.info(f"Converted PDB to CIF: {pdb_path} -> {cif_path}")
        
    def _ensure_cif_format(self) -> Path:
        """Ensure input file is CIF format, convert if necessary."""
        suffix = self.input_file.suffix.lower()
        
        if suffix == ".pdb":
            cif_path = self.output_dir / f"{self.input_file.stem}.cif"
            self._pdb_to_cif(self.input_file, cif_path)
            return cif_path
        elif suffix in [".cif", ".mmcif"]:
            return self.input_file
        elif suffix == ".gz":
            import gzip
            import shutil
            
            if self.input_file.name.endswith(".cif.gz"):
                return self.input_file
            elif self.input_file.name.endswith(".pdb.gz"):
                decompressed = self.output_dir / self.input_file.stem
                with gzip.open(self.input_file, 'rb') as f_in:
                    with open(decompressed, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                cif_path = self.output_dir / f"{decompressed.stem}.cif"
                self._pdb_to_cif(decompressed, cif_path)
                return cif_path
        
        raise ValueError(f"Unsupported file format: {suffix}")

    def _preprocess_cif(self) -> tuple[dict[str, Any], list[dict]]:
        """Preprocess CIF file to generate bioassembly data."""
        try:
            sample_indices_list, bioassembly_dict = DataPipeline.get_data_from_mmcif(
                self.cif_file, pdb_cluster_file=None, dataset=self.dataset_type
            )
        except Exception as e:
            logger.error(f"Failed to preprocess {self.cif_file}: {e}")
            raise
        
        if not sample_indices_list or not bioassembly_dict:
            raise ValueError(f"Failed to generate data from {self.cif_file}")
        
        pdb_id = bioassembly_dict.get("pdb_id") or self.cif_file.stem
        bioassembly_dict["pdb_id"] = pdb_id
        
        self.bioassembly_fpath = self.bioassembly_output_dir / f"{pdb_id}.pkl.gz"
        dump_gzip_pickle(bioassembly_dict, self.bioassembly_fpath)
        
        logger.info(f"Preprocessed: {len(sample_indices_list)} samples from {self.cif_file}")
        return bioassembly_dict, sample_indices_list
    
    def read_indices_list(self, indices_fpath: Union[str, Path]) -> pd.DataFrame:
        """Read and filter the per-sample CSV generated from the input file."""
        return self._process_indices_list(read_indices_csv(indices_fpath))

    def preprocess_indices_list(self, kwargs: dict) -> None:
        """Override parent's method for inference."""
        if "traj_name" not in self.indices_list.columns:
            self.indices_list["traj_name"] = self.indices_list["pdb_id"].apply(
                lambda x: "_".join(x.split("_")[:3]) if "_" in x else x
            )
        if "frame_id" not in self.indices_list.columns:
            self.indices_list["frame_id"] = self.indices_list["pdb_id"].apply(
                lambda x: int(x.split("_")[-1]) if "_" in x and x.split("_")[-1].isdigit() else 0
            )
        
        self.traj_name_list = sorted(set(self.indices_list.traj_name))
        self.precomputed_emb_dir = Path(kwargs.get("precomputed_emb_dir")) if kwargs.get("precomputed_emb_dir") else None
    
    def get_time_interval(self, traj_name: str, spacing: float, **kwargs) -> float:
        return self.base_time_interval * spacing
    
    def get_spacing(self, traj_name: str, traj_length: int, **kwargs) -> int:
        return 1

    def _get_bioassembly(self, traj_name: str) -> dict:
        """Return the single preprocessed structure in the base hook format."""
        return {
            "bioassembly_dict": self._generated_bioassembly_dict,
            "sample_indices_list": self._generated_sample_indices,
            "bioassembly_dict_fpath": str(self.bioassembly_fpath),
        }

    def _load_coords(self, traj_name: str) -> np.ndarray:
        """Expose the input structure as a one-frame coordinate array."""
        atom_array = self._generated_bioassembly_dict["atom_array"]
        return np.asarray(atom_array.coord, dtype=np.float32)[None, ...]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Build inference features from a static structure.

        Unlike MD-backed datasets, a PDB/CIF input has no future trajectory.
        Its resolved coordinates therefore form a single initial frame rather
        than passing through BaseSingleDataset's temporal-window sampler.
        """
        traj_name = self.traj_name_list[idx]
        row_idx = self._traj_to_rowidx[traj_name]
        data = self.process_one(row_idx, return_atom_token_array=True)

        labels = data["label_dict"]
        labels["coordinate_0"] = labels["coordinate"]
        labels["traj_len"] = 1
        data["input_feature_dict"]["time_interval"] = self.get_time_interval(
            traj_name, spacing=1
        )
        data["input_feature_dict"]["frame0_coordinate_mask"] = labels[
            "coordinate_mask"
        ]
        return data
    
    def _get_bioassembly_data(self, idx: int) -> tuple[pd.Series, dict[str, Any], str]:
        """Override to use preprocessed bioassembly data."""
        sample_indice = self._get_sample_indice(idx)
        bioassembly_dict = deepcopy(self._generated_bioassembly_dict)
        bioassembly_dict["pdb_id"] = sample_indice.pdb_id
        return sample_indice, bioassembly_dict, str(self.bioassembly_fpath)
    
    def get_bioassembly_dict(self) -> dict[str, Any]:
        """Return the bioassembly dictionary."""
        return self._generated_bioassembly_dict
    
    def get_indices_dataframe(self) -> pd.DataFrame:
        """Return the indices DataFrame."""
        return self.indices_list


def get_msa_featurizer(
    configs, dataset_name: str, stage: str, msa_cache_path: str = ""
) -> Optional[Callable]:
    """
    Creates and returns an MSAFeaturizer object based on the provided configurations.

    Args:
        configs: A dictionary containing the configurations for the MSAFeaturizer.
        dataset_name: The name of the dataset.
        stage: The stage of the dataset (e.g., 'train', 'test').
        msa_cache_path: Per-dataset fallback MSA cache directory.

    Returns:
        An MSAFeaturizer object if MSA is enabled in the configurations, otherwise None.
    """
    msa_info = configs["data"]["msa"]
    msa_args = deepcopy(msa_info)
    msa_args["dataset_name"] = dataset_name
    # If the dataset has special MSA settings, then overwrite the default MSA settings
    if "msa" in (dataset_config := configs["data"][dataset_name]):
        for k, v in dataset_config["msa"].items():
            msa_args[k] = v
    return MSAFeaturizer(
        dataset_name=msa_args.dataset_name,
        prot_seq_or_filename_to_msadir_jsons=msa_args.prot_seq_or_filename_to_msadir_jsons,
        prot_msadir_raw_paths=msa_args.prot_msadir_raw_paths,
        rna_seq_or_filename_to_msadir_jsons=msa_args.rna_seq_or_filename_to_msadir_jsons,
        rna_msadir_raw_paths=msa_args.rna_msadir_raw_paths,
        prot_pairing_dbs=msa_args.prot_pairing_dbs,
        prot_non_pairing_dbs=msa_args.prot_non_pairing_dbs,
        prot_indexing_methods=msa_args.prot_indexing_methods,
        rna_indexing_methods=msa_args.rna_indexing_methods,
        enable_prot_msa=msa_args.enable_prot_msa,
        enable_rna_msa=msa_args.enable_rna_msa,
        msa_cache_path=msa_cache_path,
    )


def get_template_featurizer(
    configs: ConfigDict, dataset_name: str, stage: str
) -> Union[Callable, None]:
    template_info = configs["data"]["template"]
    template_args = deepcopy(template_info)
    template_args["dataset_name"] = dataset_name
    # If the dataset has special template settings, then overwrite the default template settings
    if "template" in (dataset_config := configs["data"][dataset_name]):
        for k, v in dataset_config["template"].items():
            template_args[k] = v
    template_args.update(
        {
            "stage": stage,
        }
    )
    # Skip building the template featurizer when disabled, so no
    # template data is required.
    if not template_args.get("enable_prot_template", False):
        return None
    return TemplateFeaturizer(**template_args)


class WeightedMultiDatasetMD(Dataset):
    """
    Merges multiple datasets based on a specified repetition weight for each sample
    within each dataset.

    How it works:
    For the i-th dataset in the `datasets` list, `datasets[i]`, all of its samples
    will be duplicated `dataset_sample_weights[i]` times. Finally, all the duplicated
    sample indices are concatenated and randomly shuffled to form a new, unified dataset.

    Args:
        datasets (List[Dataset]): A list of PyTorch Dataset objects.
        dataset_names (List[str]): A list of dataset names for debugging and logging.
        dataset_sample_weights (List[int]): A list of integers, where each integer
                                           corresponds to a dataset and specifies how
                                           many times each of its samples should be
                                           duplicated.
    """
    def __init__(self, 
                 datasets: list[Dataset], 
                 dataset_names: list[str], 
                 dataset_sample_weights: list[int]):
        
        # Validate that the input lists have the same length
        if not (len(datasets) == len(dataset_names) == len(dataset_sample_weights)):
            raise ValueError("The lengths of datasets, dataset_names, and dataset_sample_weights must be the same.")

        self.datasets = datasets
        self.dataset_names = dataset_names
        self.weights = dataset_sample_weights
        
        # self.indices will store pointers to the original samples as (dataset_index, sample_index)
        self.indices = []

        print("--- WeightedMultiDatasetMD Initialization ---")
        total_new_samples = 0

        # Iterate over each dataset to build the index map
        for i, dataset in enumerate(self.datasets):
            weight = self.weights[i]
            if not isinstance(weight, int) or weight < 0:
                raise TypeError(f"Weight must be a non-negative integer, but dataset '{self.dataset_names[i]}' has a weight of {weight}.")
            
            num_original_samples = len(dataset)
            num_new_samples = num_original_samples * weight
            total_new_samples += num_new_samples

            print(f"  - Dataset '{self.dataset_names[i]}':")
            print(f"    Original size: {num_original_samples}, Weight per sample: {weight}")
            print(f"    Generating {num_new_samples} new sample indices.")

            # For each sample in this dataset, add its index 'weight' times
            for sample_idx in range(num_original_samples):
                self.indices.extend([(i, sample_idx)] * weight)
        
        # Shuffle all indices to ensure the data is well-mixed
        random.seed(66)
        random.shuffle(self.indices)
        
        print(f"------------------------------------")
        print(f"Initialization complete. Total size of the new dataset: {len(self.indices)}")
        assert len(self.indices) == total_new_samples

    def __len__(self):
        """Returns the total length of the new dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int):
        """Retrieves a data sample based on the index."""
        # Look up the pre-built list of indices
        dataset_idx, sample_idx = self.indices[idx]
        
        # Fetch the data from the corresponding original dataset
        return self.datasets[dataset_idx][sample_idx]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        """Load a batch of trajectories, possibly from different systems and datasets.

        The window length cap is set by the batch's padded (max) atom count, so every
        trajectory shares the same frame budget. A trajectory whose window would be
        shorter than the minimum is replaced by a random one from the same dataset.
        """
        refs = [self.indices[i] for i in indices]
        loaded = [self.datasets[d]._load_traj(s) for d, s in refs]
        retries = [0] * len(refs)
        while True:
            n_atom = max(item["coords_cropped"].shape[1] for item in loaded)
            out = []
            for k, ((d, _), item) in enumerate(zip(refs, loaded)):
                ds = self.datasets[d]
                max_len = (300000 // n_atom) // ds.block_size * ds.block_size + 1
                try:
                    out.append(ds._build_windows(item, max_len))
                except Exception:
                    if not ds.random_sample_if_failed or (ds.max_retries is not None and retries[k] >= ds.max_retries):
                        raise
                    retries[k] += 1
                    loaded[k] = ds._load_traj(random.randrange(len(ds)))
                    break
            else:
                return out


MD_ATOM_KEYS = ("ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "ref_space_uid", "is_protein", "is_ligand", "is_rna", "is_dna", "pae_rep_atom_mask", "distogram_rep_atom_mask")
MD_TOKEN_KEYS = ("asym_id", "residue_index", "entity_id", "token_index", "sym_id", "s_inputs", "s")


def _pad_to(x: torch.Tensor, shape: list[int], value: Union[int, float] = 0) -> torch.Tensor:
    """Right-pad every dim of x to the given shape with a constant value."""
    out = x.new_full(shape, value)
    out[tuple(slice(0, s) for s in x.shape)] = x
    return out


def collate_md_batch(items: list[dict]) -> dict:
    """Pad and stack trajectory windows from different systems into one batch.

    Atoms and tokens are right-padded to the batch max; padded atoms map to a padded
    token so they never pollute real token aggregates. Frames are right-padded with
    zeros, which is exact under the right-aligned block-causal mask (real frames never
    attend to later frames). Every per-sample tensor gets a leading batch dim.

    Args:
        items: outputs of BaseSingleDataset._build_windows (one window each).

    Returns:
        dict: batch with input_feature_dict, label_dict, label_full_dict and basic.
    """
    n_atoms = [it["label_dict"]["coordinate_mask"].shape[0] for it in items]
    n_toks = [it["input_feature_dict"]["token_index"].shape[0] for it in items]
    traj_lens = [it["label_dict"]["traj_len"] for it in items]
    N_atom = max(n_atoms)
    N_tok = max(t + int(a < N_atom) for t, a in zip(n_toks, n_atoms))
    N_frame = max(traj_lens)
    feats = [it["input_feature_dict"] for it in items]
    labels = [it["label_dict"] for it in items]

    feat = {}
    for key in MD_ATOM_KEYS:
        feat[key] = torch.stack([_pad_to(f[key], [N_atom, *f[key].shape[1:]]) for f in feats])
    for key in MD_TOKEN_KEYS:
        feat[key] = torch.stack([_pad_to(f[key], [N_tok, *f[key].shape[1:]]) for f in feats])
    feat["z"] = torch.stack([_pad_to(f["z"], [N_tok, N_tok, f["z"].shape[-1]]) for f in feats])
    feat["atom_to_token_idx"] = torch.stack([_pad_to(f["atom_to_token_idx"], [N_atom], value=t) for f, t in zip(feats, n_toks)])
    feat["time_interval"] = torch.tensor([float(f["time_interval"]) for f in feats])
    feat["resolution"] = feats[0]["resolution"]
    feat["atom_pad_mask"] = torch.stack([torch.arange(N_atom) < n for n in n_atoms])
    feat["token_pad_mask"] = torch.stack([torch.arange(N_tok) < n for n in n_toks])

    label = {}
    for key in ("coordinate", "coordinate_mask"):
        label[key] = torch.stack([_pad_to(lb[key], [N_atom, *lb[key].shape[1:]]) for lb in labels])
    for i in range(N_frame):
        frames = [_pad_to(lb[f"coordinate_{i}"], [1, N_atom, 3]) if i < L else torch.zeros(1, N_atom, 3) for lb, L in zip(labels, traj_lens)]
        label[f"coordinate_{i}"] = torch.cat(frames)
    label["traj_len"] = N_frame
    label["traj_lens"] = torch.tensor(traj_lens)
    label["atom_pad_mask"] = feat["atom_pad_mask"]
    feat["frame0_coordinate_mask"] = label["coordinate_mask"]

    basic = {"pdb_id": [it["basic"]["pdb_id"] for it in items]}
    return {"input_feature_dict": feat, "label_dict": label, "label_full_dict": {}, "basic": basic}


def get_weighted_pdb_weight(
    data_type: str,
    cluster_size: int,
    chain_count: dict,
    eps: float = 1e-9,
    beta_dict: Optional[dict] = None,
    alpha_dict: Optional[dict] = None,
) -> float:
    """
    Get sample weight for each example in a weighted PDB dataset.

        data_type (str): Type of data, either 'chain' or 'interface'.
        cluster_size (int): Cluster size of this chain/interface.
        chain_count (dict): Count of each kind of chains, e.g., {"prot": int, "nuc": int, "ligand": int}.
        eps (float, optional): A small epsilon value to avoid division by zero. Default is 1e-9.
        beta_dict (Optional[dict], optional): Dictionary containing beta values for 'chain' and 'interface'.
        alpha_dict (Optional[dict], optional): Dictionary containing alpha values for different chain types.

    Returns:
         float: Calculated weight for the given chain/interface.
    """
    if not beta_dict:
        beta_dict = {
            "chain": 0.5,
            "interface": 1,
        }
    if not alpha_dict:
        alpha_dict = {
            "prot": 3,
            "nuc": 3,
            "ligand": 1,
        }

    assert cluster_size > 0
    assert data_type in ["chain", "interface"]
    beta = beta_dict[data_type]
    assert set(chain_count.keys()).issubset(set(alpha_dict.keys()))
    weight = (
        beta
        * sum(
            [alpha * chain_count[data_mode] for data_mode, alpha in alpha_dict.items()]
        )
        / (cluster_size + eps)
    )
    return weight


def calc_weights_for_df(
    indices_df: pd.DataFrame,
    beta_dict: dict[str, Any],
    alpha_dict: dict[str, Any],
    eps: float = 1e-9,
) -> pd.DataFrame:
    """
    Calculate weights for each example in the dataframe.

    Args:
        indices_df: A pandas DataFrame containing the indices.
        beta_dict: A dictionary containing beta values for different data types.
        alpha_dict: A dictionary containing alpha values for different data types.

    Returns:
        A pandas DataFrame with an column 'weights' containing the calculated weights.
    """
    # Specific to assembly, and entities (chain or interface)
    df = indices_df.copy()

    df[["entity_1_id", "entity_2_id"]] = (
        df[["entity_1_id", "entity_2_id"]].astype(object).fillna("None")
    )

    s = df["pdb_id"].astype(str)
    if "assembly_id" in df.columns:
        s = s.str.cat(df["assembly_id"].astype(str), sep="_")

    e1s = df["entity_1_id"].astype(str)
    e2s = df["entity_2_id"].astype(str)
    emin = e1s.where(e1s <= e2s, e2s)
    emax = e2s.where(e1s <= e2s, e1s)
    df["pdb_sorted_entity_id"] = s.str.cat(emin, sep="_").str.cat(emax, sep="_")

    df["pdb_sorted_entity_id_member_num"] = df.groupby("pdb_sorted_entity_id")[
        "pdb_id"
    ].transform("size")

    df["cluster_size"] = df.groupby("cluster_id")["pdb_sorted_entity_id"].transform(
        "nunique"
    )
    beta_dict_bytes = {k.encode(): v for k, v in beta_dict.items()}
    df["beta"] = df["type"].map({**beta_dict, **beta_dict_bytes}).astype(float)

    weighted_count = np.zeros(len(df), dtype=np.float64)
    mol1 = df["mol_1_type"]
    mol2 = df["mol_2_type"]
    for t, alpha in alpha_dict.items():
        c_t = mol1.eq(t).to_numpy(dtype=np.int8) + mol2.eq(t).to_numpy(dtype=np.int8)
        weighted_count += float(alpha) * c_t

    tmp_weights = (
        df["beta"].to_numpy() * weighted_count / (df["cluster_size"].to_numpy() + eps)
    )

    df["tmp_weights"] = tmp_weights  # do not use this
    df["weights"] = df["tmp_weights"] / df["pdb_sorted_entity_id_member_num"]
    return df


def get_sample_weights(
    sampler_type: str,
    indices_df: pd.DataFrame = None,
    beta_dict: dict = {
        "chain": 0.5,
        "interface": 1,
    },
    alpha_dict: dict = {
        "prot": 3,
        "nuc": 3,
        "ligand": 1,
    },
    force_recompute_weight: bool = False,
) -> Union[pd.Series, list[float]]:
    """
    Computes sample weights based on the specified sampler type.

    Args:
        sampler_type: The type of sampler to use ('weighted' or 'uniform').
        indices_df: A pandas DataFrame containing the indices.
        beta_dict: A dictionary containing beta values for different data types.
        alpha_dict: A dictionary containing alpha values for different data types.
        force_recompute_weight: Whether to force recomputation of weights even if they already exist.

    Returns:
        A list of sample weights.

    Raises:
        ValueError: If an unknown sampler type is provided.
    """
    if sampler_type == "weighted":
        assert indices_df is not None
        if "weights" not in indices_df.columns or force_recompute_weight:
            indices_df = calc_weights_for_df(
                indices_df=indices_df,
                beta_dict=beta_dict,
                alpha_dict=alpha_dict,
            )
        return indices_df["weights"].astype("float32")
    elif sampler_type == "uniform":
        assert indices_df is not None
        return [1 / len(indices_df) for _ in range(len(indices_df))]
    else:
        raise ValueError(f"Unknown sampler type: {sampler_type}")


def get_datasets(
    configs: ConfigDict, error_dir: Optional[str], phase: str = "base"
) -> tuple[WeightedMultiDatasetMD, dict[str, BaseSingleDataset]]:
    """
    Get training and testing datasets given configs

    Args:
        configs: A ConfigDict containing the dataset configurations.
        error_dir: The directory where error logs will be saved.

    Returns:
        A tuple containing the training dataset and a dictionary of testing datasets.
    """

    def _get_dataset_param(config_dict, dataset_name: str, stage: str):
        # Template_featurizer is under development
        # Lig_atom_rename/shuffle_mols/shuffle_sym_ids do not affect the performance very much
        return {
            "name": dataset_name,
            "stage": stage,
            **config_dict["base_info"],
            "cropping_configs": config_dict["cropping_configs"],
            "error_dir": error_dir,
            "msa_featurizer": get_msa_featurizer(
                configs, dataset_name, stage, config_dict.get("msa_cache_path", "")
            ),
            "template_featurizer": get_template_featurizer(
                configs, dataset_name, stage
            ),
            "lig_atom_rename": config_dict.get("lig_atom_rename", False),
            "shuffle_mols": config_dict.get("shuffle_mols", False),
            "shuffle_sym_ids": config_dict.get("shuffle_sym_ids", False),
            "constraint": config_dict.get("constraint", {}),
        }

    data_config = configs.data
    train_sets = [] if configs.get("eval_only", False) else data_config.train_sets
    logger.info(f"Using train sets {train_sets}")
    if train_sets and len(train_sets) != len(data_config.train_sampler.train_sample_weights):
        raise ValueError("Expected one sampling weight per training set")
    train_datasets = []
    for train_name in train_sets:
        config_dict = data_config[train_name].to_dict()
        dataset_param = _get_dataset_param(
            config_dict, dataset_name=train_name, stage="train"
        )
        dataset_param["ref_pos_augment"] = data_config.get("train_ref_pos_augment", True)
        dataset_param["limits"] = data_config.get("limits", -1)
        dataset_param["split_id"] = configs.split_id
        dataset_param["total_split"] = configs.total_split
        dataset_param["precomputed_emb_dir"] = config_dict["base_info"].get("embeddings_dir", "")
        dataset_param["token_crop_size"] = configs.train_crop_size
        dataset_param["dump_embeddings"] = configs.get("dump_embeddings", False)
        dataset_param["debug"] = configs.get("debug", False)
        dataset_param["W_H"] = configs.get("W_H", 30)
        dataset_param["block_size"] = configs.get("block_size", 4)
        dataset_param["phase"] = phase

        if "inference" in train_name.lower():
            continue
        else:
            train_dataset = AtlasSingleDataset(**dataset_param)

        if not len(train_dataset):
            raise ValueError(f"No usable trajectories in {train_name} after filtering")
        train_datasets.append(train_dataset)

    train_dataset = None
    if train_datasets:
        train_sample_weights = data_config.train_sampler.get("train_sample_weights", [1.] * len(train_datasets))
        sample_weights = [float(weight) / len(dataset) for weight, dataset in zip(train_sample_weights, train_datasets)]
        sample_weights = [math.ceil(x / np.min(sample_weights)) for x in sample_weights]
        train_dataset = WeightedMultiDatasetMD(
            datasets=train_datasets,
            dataset_names=data_config.train_sets,
            dataset_sample_weights=sample_weights,
        )

    test_datasets = {}
    test_sets = data_config.test_sets
    for test_name in test_sets:
        config_dict = data_config[test_name].to_dict()
        dataset_param = _get_dataset_param(
            config_dict, dataset_name=test_name, stage="val"
        )
        dataset_param["ref_pos_augment"] = data_config.get("test_ref_pos_augment", True)
        dataset_param["precomputed_emb_dir"] = config_dict["base_info"].get("embeddings_dir", "")
        dataset_param["split_id"] = configs.split_id
        dataset_param["total_split"] = configs.total_split
        dataset_param["token_crop_size"] = configs.eval_crop_size
        dataset_param["dump_embeddings"] = configs.get("dump_embeddings", False)
        dataset_param["debug"] = configs.get("debug", False)
        dataset_param["time_interval"] = configs.get("time_interval", False)
        dataset_param["W_H"] = configs.get("W_H", 30)
        dataset_param["block_size"] = configs.get("block_size", 4)
        dataset_param["phase"] = phase

        if "inference" in test_name.lower():
            test_dataset = InferenceDataset(
                input_file=configs.get("input_file", None),
                output_dir=configs.get("dump_dir", None),
                **dataset_param,
            )
        else:
            test_dataset = AtlasSingleDataset(**dataset_param)
            
        if isinstance(test_dataset, AtlasSingleDataset) and not test_dataset.dump_embeddings and not len(test_dataset):
            raise ValueError(f"No usable trajectories in {test_name}. Check embeddings and crop size.")
        test_datasets[test_name] = test_dataset
        
    return train_dataset, test_datasets
