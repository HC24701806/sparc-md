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
import math
from typing import Iterator, Optional, Sequence

import torch
import torch.distributed as dist
from ml_collections.config_dict import ConfigDict
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from protenix.data.pipeline.dataset import Dataset, collate_md_batch, get_datasets

from protenix.utils.logger import get_logger
from protenix.utils.torch_utils import collate_fn_first

logger = get_logger(__name__)


class WeightedSampler(Sampler):
    """
    A weighted sampler for single node.

    Args:
        weights (list or numpy array): A list or numpy array of weights.
        num_samples (int): The number of samples to be drawn.
        replacement (bool): Whether sampling is done with replacement.
        seed (int): The seed for the random number generator.
    """

    def __init__(
        self,
        weights: Sequence[float],
        num_samples: int,
        replacement: bool,
        seed: int = 0,
    ):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        self.seed = seed
        self.epoch = 0
        self.num_samples = num_samples

    def __iter__(self) -> Iterator[int]:
        """
        Generates an iterator over the sampled indices.

        This method uses a random number generator to sample indices based on the provided weights.
        The generator is seeded with the current seed and epoch to ensure reproducibility.

        Returns:
            iter: An iterator over the sampled indices.
        """
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=g
        ).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class DistributedWeightedSampler(DistributedSampler):
    """
    A distributed weighted sampler for multiple nodes.

    Args:
        dataset (Dataset): The dataset to be loaded.
        weights (list): The weights associated with the dataset.
        num_samples (int): The total number of samples to be drawn.
        num_replicas (int, optional): The number of replicas to use for distributed sampling. Defaults to None.
        rank (int, optional): The rank of the current process in a distributed environment. Defaults to None.
        replacement (bool, optional): Whether to sample with replacement. Defaults to True.
        seed (int, optional): The random seed for reproducibility. Defaults to 0.
    """

    def __init__(
        self,
        dataset: Dataset,
        weights: Sequence[float],
        num_samples: int,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        replacement: bool = True,
        seed: int = 0,
    ):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=False)
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        self.seed = seed
        self.epoch = 0
        self.num_samples = num_samples

        self.num_samples_per_replica = int(
            math.ceil(self.num_samples / self.num_replicas)
        )
        self.total_size = self.num_samples_per_replica * self.num_replicas

    def __iter__(self) -> Iterator[int]:
        """
        Generates an iterator over the sampled indices for the current process in a distributed environment.

        This method uses a random number generator to sample indices based on the provided weights.
        The generator is seeded with the current seed and epoch to ensure reproducibility.
        The sampled indices are then distributed across the replicas according to the rank of the current process.

        Returns:
            iter: An iterator over the sampled indices for the current process.
        """
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=g
        ).tolist()
        indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class KeySumBalancedSampler(Sampler):
    """
    This class implements the KeySumBalancedSampler.
    It calls the `get_balanced_assignments` method to distribute the dataset indices across workers based on the key sum.

    Args:
        dataset (Dataset): The dataset to sample from.
        key (str): The key by which data will be balanced (integer value).
        value_scale (float): The multiplier of key value when computing the worker assignment weight
        num_replicas (int, optional): Number of processes participating in distributed training.
        rank (int, optional): Rank of the current process within num_replicas.
    """

    def __init__(
        self,
        dataset: Dataset,
        key: str,
        value_scale: float = 1.0,
        seed: Optional[int] = None,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
    ):
        self.dataset = dataset
        self.key = key
        self.value_scale = value_scale
        self.seed = seed
        self.num_replicas = num_replicas or dist.get_world_size()
        self.rank = rank or dist.get_rank()

        # Get indices for this process after balancing by key sum
        worker_assignments = self.get_balanced_assignments()
        self.indices = worker_assignments[self.rank]

    def get_balanced_assignments(self):
        """
        Distribute dataset indices across workers such that the sum of key values
        assigned to each worker is as balanced as possible.
        """
        if self.seed is not None:
            # deterministically shuffle based on seed
            g = torch.Generator()
            g.manual_seed(self.seed)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))

        # pad for len(dataset) to self.num_replicas if len(dataset) < self.num_replicas
        while len(indices) < self.num_replicas:
            indices += indices[: (self.num_replicas - len(indices))]

        if isinstance(self.dataset.indices_list, list):
            # e.g. recentPDB test set
            dataset_values = [
                x[self.key].astype(int)[0] for x in self.dataset.indices_list
            ]
        else:
            # e.g. posebuster test set
            dataset_values = self.dataset.indices_list[self.key].astype(int).to_numpy()

        # Sort indices by key value
        key_value_pairs = [(idx, dataset_values[idx]) for idx in indices]
        key_value_pairs.sort(key=lambda x: x[1], reverse=True)

        # Calculate the target number of samples per worker
        num_samples_per_worker = len(self.dataset) // self.num_replicas

        # Initialize containers for worker assignments and their current key sum
        worker_assignments = [[] for _ in range(self.num_replicas)]
        worker_sums = [0] * self.num_replicas
        total_samples = num_samples_per_worker * self.num_replicas

        # Distribute samples using a greedy strategy to balance the key sum
        for idx, key_value in key_value_pairs[:total_samples]:
            # Find the worker with the smallest sum that hasn't exceeded its target sample count
            min_worker = min(
                range(self.num_replicas),
                key=lambda i: (
                    worker_sums[i]
                    if len(worker_assignments[i]) < num_samples_per_worker
                    else float("inf")
                ),
            )
            worker_assignments[min_worker].append(idx)
            worker_sums[min_worker] += key_value**2

        # Fix any discrepancies in the number of samples
        all_indices = [idx for idx, _ in key_value_pairs]

        # Assign remaining samples if the dataset isn't divisible perfectly
        if len(all_indices) > total_samples:
            for i in range(len(all_indices) - total_samples):
                worker_assignments[i % self.num_replicas].append(
                    all_indices[total_samples + i]
                )

        # Return the indices assigned to the current worker
        return worker_assignments

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class IterDataLoader(DataLoader):
    """
    Iterative dataloader for single node.
    """

    def __init__(self, *args, **kwargs):
        super(IterDataLoader, self).__init__(*args, **kwargs)
        assert self.sampler is not None
        self.counter = 0

    def __iter__(self):
        self.sampler.set_epoch(self.counter)
        self.counter += 1
        _iterator = super(IterDataLoader, self).__iter__()
        return _iterator


class DistributedDataLoader(DataLoader):
    """
    Distributed dataloader for multiple nodes.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_workers: int = 0,
        collate_fn=None,
        seed: int = 42,
        drop_last: bool = True,
        shuffle: bool = True,
        sampler: Sampler = None,
    ):
        if sampler is not None:
            self.sampler = sampler
        else:
            self.sampler = DistributedSampler(
                dataset, shuffle=shuffle, seed=seed, drop_last=drop_last
            )

        super(DistributedDataLoader, self).__init__(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            sampler=self.sampler,
            shuffle=False,
            collate_fn=collate_fn,
        )
        self.counter = 0

    def __iter__(self):
        self.sampler.set_epoch(self.counter)
        self.counter += 1
        _iterator = super(DistributedDataLoader, self).__iter__()
        return _iterator


class DeterministicRandomSampler(torch.utils.data.Sampler):
    """
    A plain shuffled sampler whose order is deterministic per epoch.

    Used with WeightedMultiDatasetMD, where sampling weights are already baked
    into the (duplicated) index list, so no per-datapoint weighting is needed.
    The epoch length equals len(dataset).
    """

    def __init__(self, data_source, seed=42):
        self.data_source = data_source
        self.num_samples = len(data_source)
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.generator = torch.Generator().manual_seed(self.seed + epoch)

    def __iter__(self):
        indices = torch.randperm(
            self.num_samples, generator=self.generator
        ).tolist()
        return iter(indices)

    def __len__(self):
        return self.num_samples


def get_dataloaders(
    configs: ConfigDict,
    world_size: int,
    seed: int,
    error_dir: Optional[str] = None,
    phase: str = "base",
    val_sample_size: Optional[int] = None,
):
    """
    Generate data loaders for training and testing based on the given configurations and seed.

    Args:
        configs (ConfigDict): An object containing the data configuration information.
        world_size (int): The number of processes in the distributed environment.
        seed (int): The random seed used for data sampling.
        error_dir (str, optional): The directory to store error information. Defaults to None.
        val_sample_size (int, optional): Number of validation windows
            (drawn from test_sets) used globally for eval_ls losses.

    Returns:
        tuple: Training, validation (eval_ls), and test data loaders.

    """
    def _build_train_dataloader(dataset, loader_configs):
        if dataset is None:
            return None
        if world_size > 1:
            sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
            return DistributedDataLoader(
                dataset=dataset,
                batch_size=loader_configs.batch_size,
                shuffle=False,
                num_workers=loader_configs.data.num_dl_workers,
                collate_fn=collate_md_batch,
                sampler=sampler,
            )
        sampler = DeterministicRandomSampler(dataset, seed=seed)
        return IterDataLoader(
            dataset=dataset,
            batch_size=loader_configs.batch_size,
            shuffle=False,
            num_workers=loader_configs.data.num_dl_workers,
            collate_fn=collate_md_batch,
            sampler=sampler,
        )

    train_dataset, test_datasets = get_datasets(configs, error_dir, phase=phase)
    train_dl = _build_train_dataloader(train_dataset, configs)

    val_dl = None
    if val_sample_size is not None:
        val_configs = copy.deepcopy(configs)
        val_sets = configs.data.test_sets
        with val_configs.unlocked():
            for val_name in val_sets:
                val_config = configs.data[val_name].to_dict()
                val_config["base_info"]["std_int"] = None
                val_config["base_info"]["random_sample_if_failed"] = True
                val_config["base_info"]["max_retries"] = 16
                val_configs.data[val_name] = val_config
            val_configs.data.train_sets = val_sets
            val_configs.data.train_sampler.train_sample_weights = [1.0] * len(val_sets)
            val_configs.data.test_sets = []
            if val_sample_size < world_size:
                raise ValueError("Validation needs at least one window per rank")
            windows_per_rank = val_sample_size // world_size
            val_configs.batch_size = min(4, windows_per_rank)
            if windows_per_rank % val_configs.batch_size != 0:
                raise ValueError(
                    f"val windows per rank ({windows_per_rank}) must be divisible by the val batch size ({val_configs.batch_size})"
                )
        val_dataset, _ = get_datasets(val_configs, error_dir, phase=phase)
        val_dl = _build_train_dataloader(val_dataset, val_configs)

    test_dls = {}
    test_dataset_sizes = {}
    for test_name, test_dataset in test_datasets.items():
        test_dataset_sizes[test_name] = len(test_dataset)
        test_sampler = (
            KeySumBalancedSampler(
                test_dataset, key="num_tokens", seed=configs.seed
            )
            if world_size > 1 and len(test_dataset) >= world_size
            else None
        )
        test_dls[test_name] = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=configs.data.num_dl_workers,
            sampler=test_sampler,
            collate_fn=collate_fn_first,
        )

    logger.info(
        f"train data size: {len(train_dataset) if train_dataset is not None else 0}, "
        f"test size: {test_dataset_sizes}"
    )
    return train_dl, val_dl, test_dls
