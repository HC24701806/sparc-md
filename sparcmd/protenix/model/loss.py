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

from functools import lru_cache
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from rdkit.Chem import GetPeriodicTable

from protenix.model.modules.frames import (
    expressCoordinatesInFrame,
    gather_frame_atom_by_indices,
)
from protenix.model.utils import expand_at_dim, get_checkpoint_fn
from protenix.utils.logger import get_logger
from protenix.utils.torch_utils import cdist

logger = get_logger(__name__)

COVALENT_RADII = torch.tensor([GetPeriodicTable().GetRcovalent(z) for z in range(1, 119)] + [0.0] * 10)
VDW_RADII = torch.tensor([GetPeriodicTable().GetRvdw(z) for z in range(1, 119)] + [0.0] * 10)


@lru_cache(maxsize=8)
def _get_off_diagonal_mask(
    n: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Cached (1 - eye(n)) tensor. Avoids repeated allocation and CPU-GPU transfer."""
    return 1 - torch.eye(n, device=device, dtype=dtype)


def loss_reduction(loss: torch.Tensor, method: str = "mean") -> torch.Tensor:
    """reduction wrapper

    Args:
        loss (torch.Tensor): loss
            [...]
        method (str, optional): reduction method. Defaults to "mean".

    Returns:
        torch.Tensor: reduced loss
            [] or [...]
    """

    if method is None:
        return loss
    assert method in ["mean", "sum", "add", "max", "min"]
    if method == "add":
        method = "sum"
    return getattr(torch, method)(loss)


def reduce_except_sample(loss: torch.Tensor, sample_dim: int) -> torch.Tensor:
    """Average every loss dimension except the diffusion-sample dimension."""
    loss = loss.movedim(sample_dim, 0)
    if loss.ndim == 1:
        return loss
    return loss.flatten(start_dim=1).mean(dim=1)


class SmoothLDDTLoss(nn.Module):
    """
    Implements Algorithm 27 [SmoothLDDTLoss] in AF3

    Args:
        eps (float, optional): avoid nan. Defaults to 1e-10.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        eps: float = 1e-10,
        reduction: str = "mean",
        pp_weight: float = 1.0,
        pl_weight: float = 5.0,
        ll_weight: float = 10.0,
    ) -> None:
        super(SmoothLDDTLoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        # Per-interaction-type weights for the MD-trajectory dense path
        # (protein-protein / protein-ligand / ligand-ligand). Only used when
        # ``is_ligand`` is supplied to ``dense_forward``.
        self.pp_weight = pp_weight
        self.pl_weight = pl_weight
        self.ll_weight = ll_weight

    def _chunk_forward(
        self,
        pred_distance: torch.Tensor,
        true_distance: torch.Tensor,
        c_lm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dist_diff = torch.abs(pred_distance - true_distance)
        # For save cuda memory we use inplace op
        dist_diff_epsilon = 0
        for threshold in [0.5, 1, 2, 4]:
            dist_diff_epsilon += 0.25 * torch.sigmoid(threshold - dist_diff)

        # Compute mean
        if c_lm is not None:
            lddt = torch.sum(c_lm * dist_diff_epsilon, dim=(-1, -2)) / (
                torch.sum(c_lm, dim=(-1, -2)) + self.eps
            )  # [..., N_sample]
        else:
            # It's for sparse forward mode
            lddt = torch.mean(dist_diff_epsilon, dim=-1)
        return lddt

    def forward(
        self,
        pred_distance: torch.Tensor,
        true_distance: torch.Tensor,
        distance_mask: torch.Tensor,
        lddt_mask: torch.Tensor,
        diffusion_chunk_size: Optional[int] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """SmoothLDDTLoss

        Args:
            pred_distance (torch.Tensor): the diffusion denoised atom-atom distance
                [..., N_sample, N_atom, N_atom]
            true_distance (torch.Tensor): the ground truth coordinates
                [..., N_atom, N_atom]
            distance_mask (torch.Tensor): whether true coordinates exist.
                [N_atom, N_atom]
            lddt_mask (torch.Tensor, optional): whether true distance is within radius (30A for nuc and 15A for others)
                [N_atom, N_atom]
            diffusion_chunk_size (Optional[int]): Chunk size over the N_sample dimension. Defaults to None.

        Returns:
            torch.Tensor: the smooth lddt loss
                [...] if reduction is None else []
        """
        c_lm = lddt_mask.bool().unsqueeze(dim=-3).detach()  # [..., 1, N_atom, N_atom]
        # Compute distance error
        # [...,  N_sample , N_atom, N_atom]
        if diffusion_chunk_size is None:
            lddt = self._chunk_forward(
                pred_distance=pred_distance, true_distance=true_distance, c_lm=c_lm
            )
        else:
            # Default use checkpoint for saving memory
            checkpoint_fn = get_checkpoint_fn()
            lddt = []
            N_sample = pred_distance.shape[-3]
            no_chunks = N_sample // diffusion_chunk_size + (
                N_sample % diffusion_chunk_size != 0
            )
            for i in range(no_chunks):
                lddt_i = checkpoint_fn(
                    self._chunk_forward,
                    pred_distance[
                        ...,
                        i * diffusion_chunk_size : (i + 1) * diffusion_chunk_size,
                        :,
                        :,
                    ],
                    true_distance,
                    c_lm,
                )
                lddt.append(lddt_i)
            lddt = torch.cat(lddt, dim=-1)

        lddt_loss = 1 - lddt
        if reduce:
            return loss_reduction(lddt_loss.mean(dim=-1), method=self.reduction)
        return reduce_except_sample(lddt_loss, sample_dim=-1)

    def sparse_forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        lddt_mask: torch.Tensor,
        diffusion_chunk_size: Optional[int] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """SmoothLDDTLoss sparse implementation

        Args:
            pred_coordinate (torch.Tensor): the diffusion denoised atom coordinates
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): the ground truth atom coordinates
                [..., N_atom, 3]
            lddt_mask (torch.Tensor, optional): whether true distance is within radius (30A for nuc and 15A for others)
                [N_atom, N_atom]
            diffusion_chunk_size (Optional[int]): Chunk size over the N_sample dimension. Defaults to None.

        Returns:
            torch.Tensor: the smooth lddt loss
                [...] if reduction is None else []
        """
        lddt_indices = torch.nonzero(lddt_mask, as_tuple=True)
        true_coords_l = true_coordinate.index_select(-2, lddt_indices[0])
        true_coords_m = true_coordinate.index_select(-2, lddt_indices[1])
        true_distance_sparse_lm = torch.linalg.vector_norm(
            true_coords_l - true_coords_m, ord=2, dim=-1
        )
        if diffusion_chunk_size is None:
            pred_coords_l = pred_coordinate.index_select(-2, lddt_indices[0])
            pred_coords_m = pred_coordinate.index_select(-2, lddt_indices[1])
            # \delta x_{lm} and \delta x_{lm}^{GT} in the Algorithm 27
            pred_distance_sparse_lm = torch.linalg.vector_norm(
                pred_coords_l - pred_coords_m, ord=2, dim=-1
            )
            lddt = self._chunk_forward(
                pred_distance_sparse_lm, true_distance_sparse_lm, c_lm=None
            )
        else:
            checkpoint_fn = get_checkpoint_fn()
            lddt = []
            N_sample = pred_coordinate.shape[-3]
            no_chunks = N_sample // diffusion_chunk_size + (
                N_sample % diffusion_chunk_size != 0
            )
            for i in range(no_chunks):
                pred_coords_i_l = pred_coordinate[
                    i * diffusion_chunk_size : (i + 1) * diffusion_chunk_size, :, :
                ].index_select(-2, lddt_indices[0])
                pred_coords_i_m = pred_coordinate[
                    i * diffusion_chunk_size : (i + 1) * diffusion_chunk_size, :, :
                ].index_select(-2, lddt_indices[1])

                # \delta x_{lm} and \delta x_{lm}^{GT} in the Algorithm 27
                pred_distance_sparse_i_lm = torch.linalg.vector_norm(
                    pred_coords_i_l - pred_coords_i_m, ord=2, dim=-1
                )
                lddt_i = checkpoint_fn(
                    self._chunk_forward,
                    pred_distance_sparse_i_lm,
                    true_distance_sparse_lm,
                )
                lddt.append(lddt_i)
            lddt = torch.cat(lddt, dim=-1)

        lddt_loss = 1 - lddt
        if reduce:
            return loss_reduction(lddt_loss.mean(dim=-1), method=self.reduction)
        return reduce_except_sample(lddt_loss, sample_dim=-1)

    def dense_forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        lddt_mask: torch.Tensor,
        num_windows: int,
        is_ligand: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """SmoothLDDTLoss, gathering each window's valid atom pairs densely.

        Args:
            pred_coordinate (torch.Tensor): the diffusion denoised atom coordinates
                [N_frame, num_windows * N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): the ground truth atom coordinates
                [N_frame, num_windows * N_sample, N_atom, 3]
            lddt_mask (torch.Tensor): per-frame mask for whether true distance is within radius (30A for nuc and 15A for others)
                [N_frame, num_windows * N_sample, N_atom, N_atom]
            num_windows (int): number of trajectory windows in the batch. Each
                window has its own trajectory crop and per-frame lddt_mask.
            is_ligand (Optional[torch.Tensor]): per-atom ligand mask [N_atom]. When
                provided, pairs are weighted per interaction type (pp/pl/ll).
            loss_mask (Optional[torch.Tensor]): optional multiplicative mask
                applied to the per-element loss before reduction.

        Returns:
            torch.Tensor: the smooth lddt loss (scalar)
        """
        N_sample = pred_coordinate.shape[-3] // num_windows
        window_lddts = []
        for w in range(num_windows):
            window = slice(w * N_sample, (w + 1) * N_sample)
            lddt_mask_w = lddt_mask[:, w * N_sample].bool()
            indices = torch.where(lddt_mask_w.any(dim=0))
            pair_mask = lddt_mask_w[:, indices[0], indices[1]].float()

            pred_coordinate_w = pred_coordinate[:, window]
            true_coordinate_w = true_coordinate[:, window]
            pred_coords_l = pred_coordinate_w.index_select(-2, indices[0])
            pred_coords_m = pred_coordinate_w.index_select(-2, indices[1])
            true_coords_l = true_coordinate_w.index_select(-2, indices[0])
            true_coords_m = true_coordinate_w.index_select(-2, indices[1])
            pred_distance_lm = torch.linalg.vector_norm(pred_coords_l - pred_coords_m, dim=-1).unsqueeze(-2)
            true_distance_lm = torch.linalg.vector_norm(true_coords_l - true_coords_m, dim=-1).unsqueeze(-2)

            if is_ligand is not None:
                is_ligand_l = is_ligand.index_select(-1, indices[0])
                is_ligand_m = is_ligand.index_select(-1, indices[1])
                prot_ligand_mask = torch.logical_xor(is_ligand_l == 1, is_ligand_m == 1).float()
                ligand_ligand_mask = ((is_ligand_l == 1) & (is_ligand_m == 1)).float()
                prot_prot_mask = ((is_ligand_l == 0) & (is_ligand_m == 0)).float()
                pair_weight = (
                    prot_ligand_mask * self.pl_weight
                    + ligand_ligand_mask * self.ll_weight
                    + prot_prot_mask * self.pp_weight
                )
            else:
                pair_weight = torch.ones_like(pred_distance_lm[0, 0, 0])

            c_lm = (pair_mask[:, None, :] * pair_weight).unsqueeze(-2)
            lddt_w = self._chunk_forward(pred_distance_lm, true_distance_lm, c_lm)
            window_lddts.append(lddt_w)

        if not window_lddts:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0
        lddt = torch.cat(window_lddts, dim=-1)  # [N_frame, num_windows * N_sample]
        lddt_loss = 1 - lddt
        if loss_mask is not None:
            lddt_loss = lddt_loss * loss_mask
        return lddt_loss.mean() if reduce else reduce_except_sample(lddt_loss, sample_dim=-1)


class BondLoss(nn.Module):
    """
    Implements Formula 5 [BondLoss] in AF3

    Args:
        eps (float, optional): avoid nan. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean") -> None:
        super(BondLoss, self).__init__()
        self.eps = eps
        self.reduction = reduction

    def _chunk_forward(
        self,
        pred_distance: torch.Tensor,
        true_distance: torch.Tensor,
        bond_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Distance squared error
        # [...,  N_sample , N_atom, N_atom]
        dist_squared_err = (pred_distance - true_distance.unsqueeze(dim=-3)) ** 2
        bond_loss = torch.sum(dist_squared_err * bond_mask, dim=(-1, -2)) / torch.sum(
            bond_mask + self.eps, dim=(-1, -2)
        )  # [..., N_sample]
        return bond_loss

    def forward(
        self,
        pred_distance: torch.Tensor,
        true_distance: torch.Tensor,
        distance_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        per_sample_scale: torch.Tensor = None,
        diffusion_chunk_size: Optional[int] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """BondLoss

        Args:
            pred_distance (torch.Tensor): the diffusion denoised atom-atom distance
                [..., N_sample, N_atom, N_atom]
            true_distance (torch.Tensor): the ground truth coordinates
                [..., N_atom, N_atom]
            distance_mask (torch.Tensor): whether true coordinates exist.
                [N_atom, N_atom] or [..., N_atom, N_atom]
            bond_mask (torch.Tensor): bonds considered in this loss
                [N_atom, N_atom] or [..., N_atom, N_atom]
            per_sample_scale (torch.Tensor, optional): whether to scale the loss by the per-sample noise-level.
                [..., N_sample]
            diffusion_chunk_size (Optional[int]): Chunk size over the N_sample dimension. Defaults to None.

        Returns:
            torch.Tensor: the bond loss
                [...] if reduction is None else []
        """

        bond_mask = (bond_mask * distance_mask).unsqueeze(
            dim=-3
        )  # [1, N_atom, N_atom] or [..., 1, N_atom, N_atom]
        # Bond Loss
        if diffusion_chunk_size is None:
            bond_loss = self._chunk_forward(
                pred_distance=pred_distance,
                true_distance=true_distance,
                bond_mask=bond_mask,
            )
        else:
            checkpoint_fn = get_checkpoint_fn()
            bond_loss = []
            N_sample = pred_distance.shape[-3]
            no_chunks = N_sample // diffusion_chunk_size + (
                N_sample % diffusion_chunk_size != 0
            )
            for i in range(no_chunks):
                bond_loss_i = checkpoint_fn(
                    self._chunk_forward,
                    pred_distance[
                        ...,
                        i * diffusion_chunk_size : (i + 1) * diffusion_chunk_size,
                        :,
                        :,
                    ],
                    true_distance,
                    bond_mask,
                )
                bond_loss.append(bond_loss_i)
            bond_loss = torch.cat(bond_loss, dim=-1)
        if per_sample_scale is not None:
            bond_loss = bond_loss * per_sample_scale

        if reduce:
            return loss_reduction(bond_loss.mean(dim=-1), method=self.reduction)
        return reduce_except_sample(bond_loss, sample_dim=-1)

    def sparse_forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        distance_mask: torch.Tensor,
        bond_mask: torch.Tensor,
        per_sample_scale: torch.Tensor = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """BondLoss sparse implementation

        Args:
            pred_coordinate (torch.Tensor): the diffusion denoised atom coordinates
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): the ground truth atom coordinates
                [..., N_atom, 3]
            distance_mask (torch.Tensor): whether true coordinates exist.
                [N_atom, N_atom] or [..., N_atom, N_atom]
            bond_mask (torch.Tensor): bonds considered in this loss
                [N_atom, N_atom] or [..., N_atom, N_atom]
            per_sample_scale (torch.Tensor, optional): whether to scale the loss by the per-sample noise-level.
                [..., N_sample]
        Returns:
            torch.Tensor: the bond loss
                [...] if reduction is None else []
        """

        bond_mask = bond_mask * distance_mask
        bond_indices = torch.nonzero(bond_mask, as_tuple=True)
        pred_coords_i = pred_coordinate.index_select(-2, bond_indices[0])
        pred_coords_j = pred_coordinate.index_select(-2, bond_indices[1])
        true_coords_i = true_coordinate.index_select(-2, bond_indices[0])
        true_coords_j = true_coordinate.index_select(-2, bond_indices[1])

        pred_distance_sparse = torch.linalg.vector_norm(
            pred_coords_i - pred_coords_j, ord=2, dim=-1
        )
        true_distance_sparse = torch.linalg.vector_norm(
            true_coords_i - true_coords_j, ord=2, dim=-1
        )
        dist_squared_err_sparse = (pred_distance_sparse - true_distance_sparse) ** 2
        # Protecting special data that has size: tensor([], size=(x, 0), grad_fn=<PowBackward0>)
        if dist_squared_err_sparse.numel() == 0:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=-3) * 0.0
        bond_loss = torch.mean(dist_squared_err_sparse, dim=-1)  # [..., N_sample]
        if per_sample_scale is not None:
            bond_loss = bond_loss * per_sample_scale

        unreduced_bond_loss = bond_loss
        if reduce:
            bond_loss = bond_loss.mean(dim=-1)  # [...]
        if not self.training:
            del (
                true_distance_sparse,
                pred_distance_sparse,
                dist_squared_err_sparse,
                bond_mask,
            )
            torch.cuda.empty_cache()
        if reduce:
            return loss_reduction(bond_loss, method=self.reduction)
        return reduce_except_sample(unreduced_bond_loss, sample_dim=-1)


def compute_lddt_mask(
    true_distance: torch.Tensor,
    distance_mask: torch.Tensor,
    is_nucleotide: torch.Tensor,
    is_nucleotide_threshold: float = 30.0,
    is_not_nucleotide_threshold: float = 15.0,
) -> torch.Tensor:
    """calculate the atom pair mask with the bespoke radius

    Args:
        true_distance (torch.Tensor): the ground truth coordinates
            [..., N_atom, N_atom]
        distance_mask (torch.Tensor): whether true coordinates exist.
            [..., N_atom, N_atom] or [N_atom, N_atom]
        is_nucleotide (torch.Tensor): Indicator for nucleotide atoms.
            [..., N_atom] or [N_atom]
        is_nucleotide_threshold (float): Threshold distance for nucleotide atoms. Defaults to 30.0.
        is_not_nucleotide_threshold (float): Threshold distance for non-nucleotide atoms. Defaults to 15.0.

    Returns:
        c_lm (torch.Tenson): the atom pair mask c_lm, not symmetric
            [..., N_atom, N_atom]
    """
    # Restrict to bespoke inclusion radius
    is_nucleotide_mask = is_nucleotide.bool()
    c_lm = (true_distance < is_nucleotide_threshold) * is_nucleotide_mask[..., None] + (
        true_distance < is_not_nucleotide_threshold
    ) * (
        ~is_nucleotide_mask[..., None]
    )  # [..., N_atom, N_atom]

    # Zero-out diagonals of c_lm and cast to float
    c_lm = c_lm * _get_off_diagonal_mask(c_lm.size(-1), c_lm.device, true_distance.dtype)
    # Zero-out atom pairs without true coordinates
    # Note: the sparsity of c_lm is ~10% in 5000 atom-pairs,
    # and becomes more sparse as the number of atoms increases,
    # change to sparse implementation can reduce cuda memory
    c_lm = c_lm * distance_mask  # [..., N_atom, N_atom]
    return c_lm


def softmax_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Softmax cross entropy

    Args:
        logits (torch.Tensor): classification logits
            [..., num_class]
        labels (torch.Tensor): classification labels (value = probability)
            [..., num_class]

    Returns:
        torch.Tensor: softmax cross entropy
            [...]
    """
    loss = -1 * torch.sum(
        labels * F.log_softmax(logits, dim=-1),
        dim=-1,
    )
    return loss


class DistogramLoss(nn.Module):
    """
    Implements DistogramLoss in AF3

    This head and loss are identical to AlphaFold 2, where the pairwise token distances use the representative atom for each token:
        Cβ for protein residues (Cα for glycine),
        C4 for purines and C2 for pyrimidines.
        All ligands already have a single atom per token.

    Args:
        min_bin (float, optional): min boundary of bins. Defaults to 2.3125.
        max_bin (float, optional): max boundary of bins. Defaults to 21.6875.
        no_bins (int, optional): number of bins. Defaults to 64.
        eps (float, optional): small number added to denominator. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        min_bin: float = 2.3125,
        max_bin: float = 21.6875,
        no_bins: int = 64,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(DistogramLoss, self).__init__()
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.no_bins = no_bins
        self.eps = eps
        self.reduction = reduction

    def calculate_label(
        self,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        rep_atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """calculate the label as bins

        Args:
            true_coordinate (torch.Tensor): true coordinates.
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist.
                [N_atom] or [..., N_atom]
            rep_atom_mask (torch.Tensor): representative atom mask
                [N_atom]

        Returns:
            true_bins (torch.Tensor): distance error assigned into bins (one-hot).
                [..., N_token, N_token, no_bins]
            pair_coordinate_mask (torch.Tensor): whether the coordinates of representative atom pairs exist.
                [N_token, N_token] or [..., N_token, N_token]
        """

        boundaries = torch.linspace(
            start=self.min_bin,
            end=self.max_bin,
            steps=self.no_bins - 1,
            device=true_coordinate.device,
        )

        # Compute label: the true bins
        # True distance
        rep_atom_mask = rep_atom_mask.bool()
        true_coordinate = true_coordinate[..., rep_atom_mask, :]  # [..., N_token, 3]
        gt_dist = cdist(true_coordinate, true_coordinate)  # [..., N_token, N_token]
        # Assign distance to bins
        true_bins = torch.sum(
            gt_dist.unsqueeze(dim=-1) > boundaries, dim=-1
        )  # range in [0, no_bins-1], shape = [..., N_token, N_token]

        # Mask
        token_mask = coordinate_mask[..., rep_atom_mask]
        pair_mask = token_mask[..., None] * token_mask[..., None, :]

        return F.one_hot(true_bins, self.no_bins), pair_mask

    def forward(
        self,
        logits: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        rep_atom_mask: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Distogram loss

        Args:
            logits (torch.Tensor): logits.
                [..., N_token, N_token, no_bins]
            true_coordinate (torch.Tensor): true coordinates.
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist.
                [N_atom] or [..., N_atom]
            rep_atom_mask (torch.Tensor): representative atom mask.
                [N_atom]

        Returns:
            torch.Tensor: the return loss.
                [...] if self.reduction is not None else []
        """

        with torch.no_grad():
            true_bins, pair_mask = self.calculate_label(
                true_coordinate=true_coordinate,
                coordinate_mask=coordinate_mask,
                rep_atom_mask=rep_atom_mask,
            )

        errors = softmax_cross_entropy(
            logits=logits,
            labels=true_bins,
        )  # [..., N_token, N_token]

        denom = self.eps + torch.sum(pair_mask, dim=(-1, -2))
        loss = torch.sum(errors * pair_mask, dim=(-1, -2))
        loss = loss / denom
        if not self.training:
            del true_bins, logits
            torch.cuda.empty_cache()
        if reduce:
            return loss_reduction(loss, method=self.reduction)
        return reduce_except_sample(loss, sample_dim=-1)


class PDELoss(nn.Module):
    """
    Implements Predicted distance loss in AF3

    This loss are between representative token atoms i and j in the mini-rollout prediction

    Args:
        min_bin (float, optional): min boundary of bins. Defaults to 0.
        max_bin (float, optional): max boundary of bins. Defaults to 32.
        no_bins (int, optional): number of bins. Defaults to 64.
        eps (float, optional): small number added to denominator. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        min_bin: float = 0,
        max_bin: float = 32,
        no_bins: int = 64,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(PDELoss, self).__init__()
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.no_bins = no_bins
        self.eps = eps
        self.reduction = reduction

    def calculate_label(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        rep_atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """calculate the label as bins

        Args:
            pred_coordinate (torch.Tensor): predicted coordinates.
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): true coordinates.
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist.
                [N_atom] or [..., N_atom]
            rep_atom_mask (torch.Tensor):
                [N_atom]

        Returns:
            true_bins (torch.Tensor): distance error assigned into bins (one-hot).
                [..., N_sample, N_token, N_token, no_bins]
            pair_coordinate_mask (torch.Tensor): whether the coordinates of representative atom pairs exist.
                [N_token, N_token] or [..., N_token, N_token]
        """

        boundaries = torch.linspace(
            start=self.min_bin,
            end=self.max_bin,
            steps=self.no_bins + 1,
            device=pred_coordinate.device,
        )

        # Compute label: the true bins
        # True distance
        rep_atom_mask = rep_atom_mask.bool()
        true_coordinate = true_coordinate[..., rep_atom_mask, :]  # [..., N_token, 3]
        gt_dist = cdist(true_coordinate, true_coordinate)  # [..., N_token, N_token]
        # Predicted distance
        pred_coordinate = pred_coordinate[..., rep_atom_mask, :]
        pred_dist = cdist(
            pred_coordinate, pred_coordinate
        )  # [..., N_sample, N_token, N_token]
        # Distance error
        dist_error = torch.abs(pred_dist - gt_dist.unsqueeze(dim=-3))

        # Assign distance error to bins
        true_bins = torch.sum(
            dist_error.unsqueeze(dim=-1) > boundaries, dim=-1
        )  # range in [1, no_bins + 1], shape = [..., N_sample, N_token, N_token]
        true_bins = torch.clamp(
            true_bins, min=1, max=self.no_bins
        )  # just in case bin=0 occurs

        # Mask
        token_mask = coordinate_mask[..., rep_atom_mask]
        pair_mask = token_mask[..., None] * token_mask[..., None, :]

        return F.one_hot(true_bins - 1, self.no_bins).detach(), pair_mask.detach()

    def forward(
        self,
        logits: torch.Tensor,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        rep_atom_mask: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """PDELoss

        Args:
            logits (torch.Tensor): logits
                [..., N_sample, N_token, N_token, no_bins]
            pred_coordinate: (torch.Tensor): predict coordinates
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): true coordinates
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist
                [N_atom] or [..., N_atom]
            rep_atom_mask (torch.Tensor): representative atom mask for this loss
                [N_atom]

        Returns:
            torch.Tensor: the return loss
                [...] if reduction is None else []
        """

        with torch.no_grad():
            true_bins, pair_mask = self.calculate_label(
                pred_coordinate=pred_coordinate,
                true_coordinate=true_coordinate,
                coordinate_mask=coordinate_mask,
                rep_atom_mask=rep_atom_mask,
            )

        errors = softmax_cross_entropy(
            logits=logits,
            labels=true_bins,
        )  # [..., N_sample, N_token, N_token]

        denom = self.eps + torch.sum(pair_mask, dim=(-1, -2))  # [...]
        loss = errors * pair_mask.unsqueeze(dim=-3)  # [..., N_sample, N_token, N_token]
        loss = torch.sum(loss, dim=(-1, -2))  # [..., N_sample]
        loss = loss / denom.unsqueeze(dim=-1)  # [..., N_sample]
        if reduce:
            loss = loss.mean(dim=-1)  # [...]
        if not self.training:
            del true_bins, errors, logits
            torch.cuda.empty_cache()
        if reduce:
            return loss_reduction(loss, method=self.reduction)
        return reduce_except_sample(loss, sample_dim=-1)


# Algorithm 30 Compute alignment error
def compute_alignment_error_squared(
    pred_coordinate: torch.Tensor,
    true_coordinate: torch.Tensor,
    pred_frames: torch.Tensor,
    true_frames: torch.Tensor,
) -> torch.Tensor:
    """Implements Algorithm 30 Compute alignment error, but do not take the square root

    Args:
        pred_coordinate (torch.Tensor): the predict coords [frame center]
            [..., N_sample, N_token, 3]
        true_coordinate (torch.Tensor): the ground truth coords [frame center]
            [..., N_token, 3]
        pred_frames (torch.Tensor): the predict frame
            [..., N_sample, N_frame, 3, 3]
        true_frames (torch.Tensor): the ground truth frame
            [..., N_frame, 3, 3]

    Returns:
        torch.Tensor: the computed alignment error
            [..., N_sample, N_frame, N_token]
    """
    x_transformed_pred = expressCoordinatesInFrame(
        coordinate=pred_coordinate, frames=pred_frames
    )  # [..., N_sample, N_frame, N_token, 3]
    x_transformed_true = expressCoordinatesInFrame(
        coordinate=true_coordinate, frames=true_frames
    )  # [..., N_frame, N_token, 3]
    squared_pae = torch.sum(
        (x_transformed_pred - x_transformed_true.unsqueeze(dim=-4)) ** 2, dim=-1
    )  # [..., N_sample, N_frame, N_token]
    return squared_pae


class PAELoss(nn.Module):
    """
    Implements Predicted Aligned distance loss in AF3

    This loss are between representative token atoms i and j in the mini-rollout prediction

    Args:
        min_bin (float, optional): min boundary of bins. Defaults to 0.
        max_bin (float, optional): max boundary of bins. Defaults to 32.
        no_bins (int, optional): number of bins. Defaults to 64.
        eps (float, optional): small number added to denominator. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        min_bin: float = 0,
        max_bin: float = 32,
        no_bins: int = 64,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(PAELoss, self).__init__()
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.no_bins = no_bins
        self.eps = eps
        self.reduction = reduction

    def calculate_label(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        rep_atom_mask: torch.Tensor,
        frame_atom_index: torch.Tensor,
        has_frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """calculate true PAE (squared) and true bins

        Args:
            pred_coordinate: (torch.Tensor): predict coordinates.
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): true coordinates.
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist
                [N_atom]
            rep_atom_mask (torch.Tensor): masks of the representative atom for each token.
                [N_atom]
            frame_atom_index (torch.Tensor): indices of frame atoms (three atoms per token(=per frame)).
                [N_token, 3[three atom]]
            has_frame (torch.Tensor): indicates whether token_i has a valid frame.
                [N_token]
        Returns:
            squared_pae (torch.Tensor): pairwise alignment error squared
                [..., N_sample, N_frame, N_token] where N_token = rep_atom_mask.sum()
            true_bins (torch.Tensor): the true bins
                [..., N_sample, N_frame, N_token, no_bins]
            frame_token_pair_mask (torch.Tensor): whether frame_i token_j both have true coordinates.
                [N_frame, N_token]
        """

        coordinate_mask = coordinate_mask.bool()
        rep_atom_mask = rep_atom_mask.bool()
        has_frame = has_frame.bool()

        # NOTE: to support frame_atom_index with batch_dims, need to expand its dims before constructing frames.
        assert len(frame_atom_index.shape) == 2

        # Take valid frames: N_token -> N_frame
        frame_atom_index = frame_atom_index[has_frame, :]  # [N_frame, 3[three atom]]

        # Get predicted frames and true frames
        pred_frames = gather_frame_atom_by_indices(
            coordinate=pred_coordinate, frame_atom_index=frame_atom_index, dim=-2
        )  # [..., N_sample, N_frame, 3[three atom], 3[coordinates]]
        true_frames = gather_frame_atom_by_indices(
            coordinate=true_coordinate, frame_atom_index=frame_atom_index, dim=-2
        )  # [..., N_frame, 3[three atom], 3[coordinates]]

        # Get pair_mask for computing the loss
        true_frame_coord_mask = gather_frame_atom_by_indices(
            coordinate=coordinate_mask, frame_atom_index=frame_atom_index, dim=-1
        )  # [N_frame, 3[three atom]]
        true_frame_coord_mask = (
            true_frame_coord_mask.sum(dim=-1) >= 3
        )  # [N_frame] whether all atoms in the frame has coordinates
        token_mask = coordinate_mask[rep_atom_mask]  # [N_token]
        frame_token_pair_mask = (
            true_frame_coord_mask[..., None] * token_mask[..., None, :]
        )  # [N_frame, N_token]

        squared_pae = (
            compute_alignment_error_squared(
                pred_coordinate=pred_coordinate[..., rep_atom_mask, :],
                true_coordinate=true_coordinate[..., rep_atom_mask, :],
                pred_frames=pred_frames,
                true_frames=true_frames,
            )
            * frame_token_pair_mask
        )  # [..., N_sample, N_frame, N_token]

        # Compute true bins
        boundaries = torch.linspace(
            start=self.min_bin,
            end=self.max_bin,
            steps=self.no_bins + 1,
            device=pred_coordinate.device,
        )
        boundaries = boundaries**2

        true_bins = torch.sum(
            squared_pae.unsqueeze(dim=-1) > boundaries, dim=-1
        )  # range [1, no_bins + 1]
        true_bins = torch.where(
            frame_token_pair_mask,
            true_bins,
            torch.ones_like(true_bins) * self.no_bins,
        )
        true_bins = torch.clamp(
            true_bins, min=1, max=self.no_bins
        )  # just in case bin=0 occurs

        return (
            squared_pae.detach(),
            F.one_hot(true_bins - 1, self.no_bins).detach(),
            frame_token_pair_mask.detach(),
        )

    def forward(
        self,
        logits: torch.Tensor,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        frame_atom_index: torch.Tensor,
        rep_atom_mask: torch.Tensor,
        has_frame: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """PAELoss

        Args:
            logits (torch.Tensor): logits
                [..., N_sample, N_token, N_token, no_bins]
            pred_coordinate: (torch.Tensor): predict coordinates
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): true coordinates
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist
                [N_atom]
            rep_atom_mask (torch.Tensor): masks of the representative atom for each token.
                [N_atom]
            frame_atom_index (torch.Tensor): indices of frame atoms (three atoms per token(=per frame)).
                [N_token, 3[three atom]]
            has_frame (torch.Tensor): indicates whether token_i has a valid frame.
                [N_token]
        Returns:
            torch.Tensor: the return loss
                [] if reduce
                [..., n] else
        """

        has_frame = has_frame.bool()
        rep_atom_mask = rep_atom_mask.bool()
        assert len(has_frame.shape) == 1
        assert len(frame_atom_index.shape) == 2

        with torch.no_grad():
            # true_bins: [..., N_sample, N_frame, N_token, no_bins]
            # pair_mask: [N_frame, N_token]
            _, true_bins, pair_mask = self.calculate_label(
                pred_coordinate=pred_coordinate,
                true_coordinate=true_coordinate,
                frame_atom_index=frame_atom_index,
                rep_atom_mask=rep_atom_mask,
                coordinate_mask=coordinate_mask,
                has_frame=has_frame,
            )

        loss = softmax_cross_entropy(
            logits=logits[
                ..., has_frame, :, :
            ],  # [..., N_sample, N_frame, N_token, no_bins]
            labels=true_bins,
        )  # [..., N_sample, N_frame, N_token]

        denom = self.eps + torch.sum(pair_mask, dim=(-1, -2))  # []
        loss = loss * pair_mask.unsqueeze(dim=-3)  # [..., N_sample, N_token, N_token]
        loss = torch.sum(loss, dim=(-1, -2))  # [..., N_sample]
        loss = loss / denom.unsqueeze(dim=-1)  # [..., N_sample]
        if reduce:
            loss = loss.mean(dim=-1)  # [...]
        if not self.training:
            del true_bins, pair_mask, logits
            torch.cuda.empty_cache()
        if reduce:
            return loss_reduction(loss, self.reduction)
        return reduce_except_sample(loss, sample_dim=-1)


class ExperimentallyResolvedLoss(nn.Module):
    """
    Args:
        eps (float, optional): avoid nan. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(ExperimentallyResolvedLoss, self).__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        coordinate_mask: torch.Tensor,
        atom_mask: torch.Tensor = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            logits (torch.Tensor): logits
                [..., N_sample, N_atom, no_bins:=2]
            coordinate_mask (torch.Tensor): whether true coordinates exist
                [..., N_atom] | [N_atom]
            atom_mask (torch.Tensor, optional): whether to conside the atom in the loss
                [..., N_atom]
        Returns:
            torch.Tensor: the experimentally resolved loss
        """
        is_resolved = F.one_hot(
            coordinate_mask.long(), 2
        )  # [..., N_atom, 2] or [N_atom, 2]
        errors = softmax_cross_entropy(
            logits=logits, labels=is_resolved.unsqueeze(dim=-3)
        )  # [..., N_sample, N_atom]
        if atom_mask is None:
            loss = errors.mean(dim=-1)  # [..., N_sample]
        else:
            loss = torch.sum(
                errors * atom_mask[..., None, :], dim=-1
            )  # [..., N_sample]
            loss = loss / (
                self.eps + torch.sum(atom_mask[..., None, :], dim=-1)
            )  # [..., N_sample]

        if reduce:
            return loss_reduction(loss.mean(dim=-1), method=self.reduction)
        return reduce_except_sample(loss, sample_dim=-1)


class MSELoss(nn.Module):
    """
    Compute weighted MSE in the shared coordinate frame.
    """

    def __init__(
        self,
        weight_mse: float = 1 / 3,
        weight_dna: float = 5.0,
        weight_rna: float = 5.0,
        weight_ligand: float = 10.0,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(MSELoss, self).__init__()
        self.weight_mse = weight_mse
        self.weight_dna = weight_dna
        self.weight_rna = weight_rna
        self.weight_ligand = weight_ligand
        self.eps = eps
        self.reduction = reduction

    def get_weights(
        self,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
        N_sample: int,
    ) -> torch.Tensor:
        """Weight resolved atoms by molecule type and broadcast batched masks over samples."""
        weight = (
            1
            + self.weight_dna * is_dna
            + self.weight_rna * is_rna
            + self.weight_ligand * is_ligand
        )  # [N_atom] or [..., N_atom]

        # Apply coordinate_mask
        weight = weight * coordinate_mask  # [N_atom] or [..., N_atom]
        # Reshape to add "N_sample" dimension
        if len(weight.shape) > 1:
            weight = expand_at_dim(weight, dim=-2, n=N_sample)  # [..., N_sample, N_atom]
        return weight.detach()

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
        per_sample_scale: torch.Tensor = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """MSELoss

        Args:
            pred_coordinate (torch.Tensor): the denoised coordinates from diffusion module.
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): the ground truth coordinates.
                [..., N_sample, N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist.
                [N_atom] or [..., N_atom]
            is_dna / is_rna / is_ligand (torch.Tensor): mol type mask.
                [N_atom] or [..., N_atom]
            per_sample_scale (torch.Tensor, optional): whether to scale the loss by the per-sample noise-level.
                [..., N_sample]

        Returns:
            torch.Tensor: the weighted mse loss.
                A scalar when reduce is True, otherwise one value per sample.
        """
        weight = self.get_weights(
            coordinate_mask=coordinate_mask,
            is_dna=is_dna,
            is_rna=is_rna,
            is_ligand=is_ligand,
            N_sample=pred_coordinate.shape[-3]
        )

        pred_coordinate = pred_coordinate * coordinate_mask[..., None, :, None]
        true_coordinate = true_coordinate * coordinate_mask[..., None, :, None]

        # Calculate MSE loss
        per_atom_se = ((pred_coordinate - true_coordinate) ** 2).sum(dim=-1)  # [..., N_sample, N_atom]
        per_sample_weighted_mse = (weight * per_atom_se).sum(dim=-1) / (coordinate_mask.sum(dim=-1, keepdim=True) + self.eps)  # [..., N_sample]

        if per_sample_scale is not None:
            per_sample_weighted_mse = per_sample_weighted_mse * per_sample_scale

        weighted_mse_loss = self.weight_mse * per_sample_weighted_mse
        if reduce:
            return weighted_mse_loss.mean()
        return reduce_except_sample(weighted_mse_loss, sample_dim=-1)


def calculate_atom_bespoke_lddt(
    pred_coordinate: torch.Tensor,
    true_coordinate: torch.Tensor,
    is_nucleotide: torch.Tensor,
    is_polymer: torch.Tensor,
    rep_atom_mask: torch.Tensor,
    is_nucleotide_threshold: float = 30.0,
    is_not_nucleotide_threshold: float = 15.0,
) -> torch.Tensor:
    """calculate the bespoke lddt as described in Sec 4.3.1.
    Args:
        pred_coordinate (torch.Tensor):
            [..., N_sample, N_atom, 3]
        true_coordinate (torch.Tensor):
            [..., N_atom]
        is_nucleotide (torch.Tensor):
            [N_atom] or [..., N_atom]
        is_polymer (torch.Tensor):
            [N_atom]
        rep_atom_mask (torch.Tensor):
            [N_atom]
    Returns:
        torch.Tensor: per-atom lddt
            [..., N_sample, N_atom, 1]
        torch.Tensor: per-atom lddt weight
            [..., N_sample, N_atom, 1]
    """

    N_atom = true_coordinate.size(-2)
    atom_m_mask = (rep_atom_mask * is_polymer).bool()  # [N_atom]
    # Distance: d_lm
    pred_d_lm = torch.cdist(
        pred_coordinate, pred_coordinate[..., atom_m_mask, :]
    )  # [..., N_sample, N_atom, N_atom(m)]
    true_d_lm = torch.cdist(
        true_coordinate, true_coordinate[..., atom_m_mask, :]
    )  # [..., N_atom, N_atom(m)]
    delta_d_lm = torch.abs(
        pred_d_lm - true_d_lm.unsqueeze(dim=-3)
    )  # [..., N_sample, N_atom, N_atom(m)]
    # Pair-wise lddt: fused threshold comparison (avoids 5D stack intermediate)
    lddt_lm = (
        (delta_d_lm < 0.5).to(dtype=delta_d_lm.dtype)
        + (delta_d_lm < 1.0)
        + (delta_d_lm < 2.0)
        + (delta_d_lm < 4.0)
    ) * 0.25  # [..., N_sample, N_atom, N_atom(m)]
    # Select atoms that are within certain threshold to l in ground truth
    # Restrict to bespoke inclusion radius
    is_nucleotide = is_nucleotide[
        ..., atom_m_mask
    ].bool()  # [N_atom(m)] or [..., N_atom(m)]
    locality_mask = (true_d_lm < is_nucleotide_threshold) * is_nucleotide.unsqueeze(
        dim=-2
    ) + (true_d_lm < is_not_nucleotide_threshold) * (
        ~is_nucleotide.unsqueeze(dim=-2)
    )  # [..., N_atom, N_atom(m)]
    # Remove self-distance computation
    diagonal_mask = _get_off_diagonal_mask(N_atom, true_d_lm.device, true_d_lm.dtype).bool()[
        ..., atom_m_mask
    ]  # [N_atom, N_atom(m)]
    pair_mask = (locality_mask * diagonal_mask).unsqueeze(
        dim=-3
    )  # [..., 1, N_atom, N_atom(m)]
    per_atom_lddt = torch.sum(
        lddt_lm * pair_mask, dim=-1, keepdim=True
    )  # [...,  N_sample, N_atom, 1]
    per_atom_weight = torch.sum(pair_mask.to(dtype=lddt_lm.dtype), dim=-1, keepdim=True)
    return per_atom_lddt, per_atom_weight


class PLDDTLoss(nn.Module):
    """
    Implements PLDDT Loss in AF3, different from the paper description.

    This loss are between atoms l and m (has some filters) in the mini-rollout prediction.

    Main changes:
    1. use difference of distance instead of predicted distance when calculating plddt
    2. normalize each plddt score within 0-1

    Args:
        min_bin (float, optional): min boundary of bins. Defaults to 0.
        max_bin (float, optional): max boundary of bins. Defaults to 1.
        no_bins (int, optional): number of bins. Defaults to 50.
        is_nucleotide_threshold (float, optional): threshold for nucleotide atoms. Defaults 30.0.
        is_not_nucleotide_threshold (float, optional): threshold for non-nucleotide atoms. Defaults 15.0
        eps (float, optional): small number added to denominator. Defaults to 1e-6.
        reduction (str, optional): reduction method for the batch dims. Defaults to mean.
    """

    def __init__(
        self,
        min_bin: float = 0,
        max_bin: float = 1,
        no_bins: int = 50,
        is_nucleotide_threshold: float = 30.0,
        is_not_nucleotide_threshold: float = 15.0,
        eps: float = 1e-6,
        normalize: bool = True,
        reduction: str = "mean",
    ) -> None:
        super(PLDDTLoss, self).__init__()
        self.normalize = normalize
        self.min_bin = min_bin
        self.max_bin = max_bin
        self.no_bins = no_bins
        self.eps = eps
        self.reduction = reduction
        self.is_nucleotide_threshold = is_nucleotide_threshold
        self.is_not_nucleotide_threshold = is_not_nucleotide_threshold

    def bins_from_lddt(
        self,
        per_atom_lddt: torch.Tensor,
        per_atom_weight: torch.Tensor,
    ) -> torch.Tensor:
        if self.normalize:
            per_atom_lddt = per_atom_lddt / (per_atom_weight + self.eps)
        # Distribute into bins
        boundaries = torch.linspace(
            start=self.min_bin,
            end=self.max_bin,
            steps=self.no_bins + 1,
            device=per_atom_lddt.device,
        )  # [N_bins]

        true_bins = torch.sum(
            per_atom_lddt > boundaries, dim=-1
        )  # [...,  N_sample, N_atom], range in [1, no_bins]
        true_bins = torch.clamp(
            true_bins, min=1, max=self.no_bins
        )  # just in case bin=0/no_bins+1 occurs
        true_bins = F.one_hot(
            true_bins - 1, self.no_bins
        )  # [...,  N_sample, N_atom, N_bins]

        return true_bins

    def forward_given_atom_lddt(
        self,
        logits: torch.Tensor,
        per_atom_lddt: torch.Tensor,
        per_atom_weight: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            logits (torch.Tensor): predicted plddt logits [..., N_sample, N_atom, N_bins]
            per_atom_lddt (torch.Tensor): [..., N_sample, N_atom, 1]
            per_atom_weight (torch.Tensor): [..., N_sample, N_atom, 1]
        Returns:
            torch.Tensor: plddt loss
        """
        with torch.no_grad():
            true_bins = self.bins_from_lddt(per_atom_lddt, per_atom_weight).detach()
        plddt_loss = softmax_cross_entropy(
            logits=logits,
            labels=true_bins,
        )  # [..., N_sample, N_atom_with_coords]
        # Average over atoms
        plddt_loss = plddt_loss.mean(dim=-1)  # [..., N_sample]
        # Average over samples
        if reduce:
            return loss_reduction(plddt_loss.mean(dim=-1), method=self.reduction)
        return reduce_except_sample(plddt_loss, sample_dim=-1)

    def forward(
        self,
        logits: torch.Tensor,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        is_nucleotide: torch.Tensor,
        is_polymer: torch.Tensor,
        rep_atom_mask: torch.Tensor,
        reduce: bool = True,
    ) -> torch.Tensor:
        """PLDDT loss

        Args:
            logits (torch.Tensor): logits
                [..., N_sample, N_atom, no_bins:=50]
            pred_coordinate (torch.Tensor): predicted coordinates
                [..., N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): true coordinates
                [..., N_atom, 3]
            coordinate_mask (torch.Tensor): whether true coordinates exist
                [N_atom]
            is_nucleotide (torch.Tensor): "is_rna" or "is_dna"
                [N_atom]
            is_polymer (torch.Tensor): not "is_ligand"
                [N_atom]
            rep_atom_mask (torch.Tensor): representative atom of each token
                [N_atom]

        Returns:
            torch.Tensor: the return loss
                [...] if self.reduction is None else []
        """
        assert (
            is_nucleotide.shape
            == is_polymer.shape
            == rep_atom_mask.shape
            == coordinate_mask.shape
            == coordinate_mask.view(-1).shape
        )

        coordinate_mask = coordinate_mask.bool()
        rep_atom_mask = rep_atom_mask.bool()
        is_nucleotide = is_nucleotide.bool()
        is_polymer = is_polymer.bool()

        with torch.no_grad():
            per_atom_lddt, per_atom_weight = calculate_atom_bespoke_lddt(
                pred_coordinate=pred_coordinate[..., coordinate_mask, :],
                true_coordinate=true_coordinate[..., coordinate_mask, :],
                is_nucleotide=is_nucleotide[coordinate_mask],
                is_polymer=is_polymer[coordinate_mask],
                rep_atom_mask=rep_atom_mask[coordinate_mask],
                is_nucleotide_threshold=self.is_nucleotide_threshold,
                is_not_nucleotide_threshold=self.is_not_nucleotide_threshold,
            )

        loss = self.forward_given_atom_lddt(
            logits=logits[..., coordinate_mask, :],
            per_atom_lddt=per_atom_lddt,
            per_atom_weight=per_atom_weight,
            reduce=reduce,
        )

        return loss


class RelRMSFLoss(nn.Module):
    """Relative RMSF loss on representative-atom pairwise distance fluctuations."""

    def __init__(
        self,
        eps=1e-6,
        reduction: str = "mean",
        pp_weight: float = 1.0,
        pl_weight: float = 5.0,
        ll_weight: float = 10.0,
    ) -> None:
        super(RelRMSFLoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.min_std = 1
        self.pp_weight = pp_weight
        self.pl_weight = pl_weight
        self.ll_weight = ll_weight
        self.lamda = 0.5

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        is_ligand: torch.Tensor,
        atom_to_tokatom_idx: torch.Tensor,
        lddt_mask: torch.Tensor,
        num_windows: int,
        per_sample_scale: Optional[int] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Penalize differences between predicted/true pairwise-distance std.

        Args:
            pred_coordinate (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, 3]
            lddt_mask (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, N_atom]
            num_windows (int): number of trajectory windows in the batch. lddt_mask
                varies per window (a different trajectory crop) but is repeated
                identically across each window's N_sample diffusion copies.
        """

        atom_is_ca = atom_to_tokatom_idx == 1
        atom_is_token = atom_is_ca | is_ligand.bool()
        mask = atom_is_token.unsqueeze(dim=-2) & atom_is_token.unsqueeze(dim=-1)

        N_sample = pred_coordinate.shape[-3] // num_windows
        window_losses = []
        for w in range(num_windows):
            window = slice(w * N_sample, (w + 1) * N_sample)
            lddt_mask_w = lddt_mask[:, w * N_sample]
            indices = torch.where(mask & (lddt_mask_w.sum(dim=0) == lddt_mask_w.shape[0]))
            if indices[0].numel() == 0:
                continue

            pred_coordinate_w = pred_coordinate[:, window]
            true_coordinate_w = true_coordinate[:, window]
            pred_coords_i = pred_coordinate_w.index_select(-2, indices[0])
            pred_coords_j = pred_coordinate_w.index_select(-2, indices[1])
            true_coords_i = true_coordinate_w.index_select(-2, indices[0])
            true_coords_j = true_coordinate_w.index_select(-2, indices[1])
            is_ligand_i = is_ligand.index_select(-1, indices[0]).bool()
            is_ligand_j = is_ligand.index_select(-1, indices[1]).bool()

            lig_lig_mask = torch.logical_and(is_ligand_i, is_ligand_j).float()
            prot_lig_mask = torch.logical_xor(is_ligand_i, is_ligand_j).float()
            prot_prot_mask = torch.logical_and(~is_ligand_i, ~is_ligand_j).float()
            weight = lig_lig_mask * self.ll_weight + prot_lig_mask * self.pl_weight + prot_prot_mask * self.pp_weight

            pred_dist = torch.linalg.vector_norm(pred_coords_i - pred_coords_j, dim=-1)
            true_dist = torch.linalg.vector_norm(true_coords_i - true_coords_j, dim=-1)

            pred_std = pred_dist.std(dim=0)
            true_std = true_dist.std(dim=0)
            true_dist_mean = true_dist.mean(dim=0)

            dist_weight = torch.ones_like(true_dist_mean)
            dist_weight[true_dist_mean <= 5] = 4
            dist_weight[(true_dist_mean > 5) & (true_dist_mean <= 10)] = 2
            dist_weight = (dist_weight / dist_weight.sum(dim=-1)[:, None]) * dist_weight.shape[-1]

            rel_rmsf_loss_w = (pred_std - true_std) ** 2
            rel_rmsf_loss_w = rel_rmsf_loss_w * weight[None, :]
            rel_rmsf_loss_w = rel_rmsf_loss_w * dist_weight

            if per_sample_scale is not None:
                rel_rmsf_loss_w = rel_rmsf_loss_w * per_sample_scale[..., window].unsqueeze(-1)

            window_losses.append(rel_rmsf_loss_w)

        if not window_losses:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0
        loss = torch.cat(window_losses, dim=0)
        return loss.mean() if reduce else reduce_except_sample(loss, sample_dim=0)


class LocalRMSFLoss(nn.Module):
    """RMSF loss on intra-residue (same-token) pairwise distance fluctuations."""

    def __init__(
        self,
        eps=1e-6,
        reduction: str = "mean",
    ) -> None:
        super(LocalRMSFLoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.min_std = 1

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        is_ligand: torch.Tensor,
        atom_to_token_idx: torch.Tensor,
        lddt_mask: torch.Tensor,
        num_windows: int,
        per_sample_scale: Optional[int] = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Args:
            pred_coordinate (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, 3]
            true_coordinate (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, 3]
            lddt_mask (torch.Tensor): [N_frame, num_windows * N_sample, N_atom, N_atom]
            num_windows (int): number of trajectory windows in the batch. lddt_mask
                varies per window (a different trajectory crop) but is repeated
                identically across each window's N_sample diffusion copies.
        """

        mask = atom_to_token_idx.unsqueeze(dim=-2) == atom_to_token_idx.unsqueeze(dim=-1)

        N_sample = pred_coordinate.shape[-3] // num_windows
        window_losses = []
        for w in range(num_windows):
            window = slice(w * N_sample, (w + 1) * N_sample)
            lddt_mask_w = lddt_mask[:, w * N_sample]
            indices = torch.where(mask & (lddt_mask_w.sum(dim=0) == lddt_mask_w.shape[0]))
            if indices[0].numel() == 0:
                continue

            pred_coordinate_w = pred_coordinate[:, window]
            true_coordinate_w = true_coordinate[:, window]
            pred_coords_i = pred_coordinate_w.index_select(-2, indices[0])
            pred_coords_j = pred_coordinate_w.index_select(-2, indices[1])
            true_coords_i = true_coordinate_w.index_select(-2, indices[0])
            true_coords_j = true_coordinate_w.index_select(-2, indices[1])

            pred_dist = torch.linalg.vector_norm(pred_coords_i - pred_coords_j, dim=-1)
            true_dist = torch.linalg.vector_norm(true_coords_i - true_coords_j, dim=-1)

            pred_std = pred_dist.std(dim=0)
            true_std = true_dist.std(dim=0)

            local_rmsf_loss_w = (pred_std - true_std) ** 2
            if per_sample_scale is not None:
                local_rmsf_loss_w = local_rmsf_loss_w * per_sample_scale[..., window].unsqueeze(-1)

            window_losses.append(local_rmsf_loss_w)

        if not window_losses:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0
        local_rmsf_loss = torch.cat(window_losses, dim=0)
        if reduce:
            local_rmsf_loss = local_rmsf_loss.mean()
        else:
            local_rmsf_loss = reduce_except_sample(local_rmsf_loss, sample_dim=0)
        local_rmsf_loss = torch.nan_to_num(local_rmsf_loss, nan=0.0)
        return local_rmsf_loss


class RMSFLoss(nn.Module):
    """Per-atom RMSF loss across the trajectory frame dimension."""

    def __init__(
        self,
        weight_mse: float = 1.0,
        weight_dna: float = 5.0,
        weight_rna: float = 5.0,
        weight_ligand: float = 10.0,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super(RMSFLoss, self).__init__()
        self.weight_rmsf = weight_mse
        self.weight_dna = weight_dna
        self.weight_rna = weight_rna
        self.weight_ligand = weight_ligand
        self.eps = eps
        self.reduction = reduction

    def get_atom_weight(
        self,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
    ) -> torch.Tensor:
        weight = (
            1
            + self.weight_dna * is_dna
            + self.weight_rna * is_rna
            + self.weight_ligand * is_ligand
        )
        weight = weight * coordinate_mask
        return weight.detach()

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
        per_sample_scale: torch.Tensor = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        with torch.no_grad():
            weight = self.get_atom_weight(
                coordinate_mask=coordinate_mask,
                is_dna=is_dna,
                is_rna=is_rna,
                is_ligand=is_ligand,
            )

        eps = 1e-6
        pred_deviation = pred_coordinate - pred_coordinate.mean(dim=0)
        pred_square_deviation = (pred_deviation ** 2).sum(dim=-1)  # [N_frame, N_sample, N_atom]
        pred_rmsf = torch.sqrt(pred_square_deviation.mean(dim=0) + eps)  # [N_sample, N_atom]

        true_deviation = true_coordinate - true_coordinate.mean(dim=0)
        true_square_deviation = (true_deviation ** 2).sum(dim=-1)
        true_rmsf = torch.sqrt(true_square_deviation.mean(dim=0) + eps)

        per_atom_rmsf_loss = weight[None, ...] * (pred_rmsf - true_rmsf) ** 2

        if per_sample_scale is not None:
            per_atom_rmsf_loss = per_atom_rmsf_loss * per_sample_scale.unsqueeze(-1)

        rmsf_loss = self.weight_rmsf * per_atom_rmsf_loss
        if reduce:
            return rmsf_loss.mean()
        return reduce_except_sample(rmsf_loss, sample_dim=0)


class RMSFDistLoss(nn.Module):
    """
    Cramer distance between the across-atom distributions of predicted and
    true per-atom RMSF, both standardized by the true across-atom statistics.
    """

    def __init__(self, num_stds: int = 8, t: float = 0.1, eps: float = 1e-6):
        super(RMSFDistLoss, self).__init__()
        self.num_stds = num_stds
        self.num_bins = 2 * num_stds
        self.t = t
        self.eps = eps

    def get_freqs(self, clamped_rmsf, bins):
        dists = -torch.abs(clamped_rmsf.unsqueeze(-1) + self.num_stds - bins[None, None, :])  # [N_sample, N_atom, num_bins]
        soft_one_hots = torch.softmax(dists / self.t, dim=-1)
        bin_freqs = soft_one_hots.sum(dim=-2)  # [N_sample, num_bins]
        bin_freqs = bin_freqs / (bin_freqs.sum(dim=-1, keepdim=True) + self.eps)
        return bin_freqs

    def forward(
        self,
        pred_coordinate: torch.Tensor,  # [N_frame, N_sample, N_atom, 3]
        true_coordinate: torch.Tensor,  # [N_frame, N_sample, N_atom, 3]
        coordinate_mask: torch.Tensor,  # [N_atom]
        reduce: bool = True,
    ) -> torch.Tensor:
        mask = coordinate_mask.bool()
        pred_coordinate = pred_coordinate[:, :, mask, :].float()
        true_coordinate = true_coordinate[:, :, mask, :].float()

        pred_rmsf = torch.sqrt(((pred_coordinate - pred_coordinate.mean(dim=0)) ** 2).sum(dim=-1).mean(dim=0) + self.eps)  # [N_sample, N_atom]
        true_rmsf = torch.sqrt(((true_coordinate - true_coordinate.mean(dim=0)) ** 2).sum(dim=-1).mean(dim=0) + self.eps)  # [N_sample, N_atom]

        true_rmsf_mean = true_rmsf.mean(dim=-1, keepdim=True)
        true_rmsf_std = true_rmsf.std(dim=-1, keepdim=True)
        normalized_pred_rmsf = (pred_rmsf - true_rmsf_mean) / (true_rmsf_std + self.eps)
        normalized_true_rmsf = (true_rmsf - true_rmsf_mean) / (true_rmsf_std + self.eps)

        # account for all rmsfs within self.num_stds stds (self.num_bins unit-width bins)
        bins = torch.arange(self.num_bins, device=pred_coordinate.device)
        pred_clamped_rmsf = torch.clamp(normalized_pred_rmsf, min=-self.num_stds, max=self.num_stds-1)
        true_clamped_rmsf = torch.clamp(normalized_true_rmsf, min=-self.num_stds, max=self.num_stds-1)
        pred_freqs = self.get_freqs(pred_clamped_rmsf, bins)
        true_freqs = self.get_freqs(true_clamped_rmsf, bins)

        dist = ((torch.cumsum(pred_freqs, dim=-1) - torch.cumsum(true_freqs, dim=-1)) ** 2).sum(dim=-1)
        return dist.mean() if reduce else reduce_except_sample(dist, sample_dim=0)


class VelocityLoss(nn.Module):
    """Per-atom velocity-magnitude loss across consecutive trajectory frames."""

    def __init__(
        self,
        weight_mse: float = 1.0,
        weight_dna: float = 5.0,
        weight_rna=5.0,
        weight_ligand=10.0,
        eps=1e-6,
        reduction: str = "mean",
    ) -> None:
        super(VelocityLoss, self).__init__()
        # See RMSFLoss: built from ``configs.loss.diffusion.mse`` (key weight_mse).
        self.weight_vel = weight_mse
        self.weight_dna = weight_dna
        self.weight_rna = weight_rna
        self.weight_ligand = weight_ligand
        self.eps = eps
        self.reduction = reduction
        self.lamda = 0.5

    def get_atom_weight(
        self,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
    ) -> torch.Tensor:
        weight = (
            1
            + self.weight_dna * is_dna
            + self.weight_rna * is_rna
            + self.weight_ligand * is_ligand
        )
        weight = weight * coordinate_mask
        return weight.detach()

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        is_dna: torch.Tensor,
        is_rna: torch.Tensor,
        is_ligand: torch.Tensor,
        per_sample_scale: torch.Tensor = None,
        reduce: bool = True,
    ) -> torch.Tensor:
        with torch.no_grad():
            weight = self.get_atom_weight(
                coordinate_mask=coordinate_mask,
                is_dna=is_dna,
                is_rna=is_rna,
                is_ligand=is_ligand,
            )

        eps = 1e-6
        pred_velocity = pred_coordinate[1:] - pred_coordinate[:-1]
        pred_velocity_square = (pred_velocity ** 2).sum(dim=-1)  # [N_frame-1, N_sample, N_atom]
        pred_velocity_l2 = torch.sqrt(pred_velocity_square + eps)

        true_velocity = true_coordinate[1:] - true_coordinate[:-1]
        true_velocity_square = (true_velocity ** 2).sum(dim=-1)
        true_velocity_l2 = torch.sqrt(true_velocity_square + eps)

        true_velocity_mean = true_velocity_l2.mean(dim=0)  # [N_sample, N_atom]
        pred_velocity_mean = pred_velocity_l2.mean(dim=0)

        per_atom_v_loss = weight[None, ...] * (pred_velocity_mean - true_velocity_mean) ** 2

        if per_sample_scale is not None:
            per_atom_v_loss = per_atom_v_loss * per_sample_scale.unsqueeze(-1)

        v_loss = self.weight_vel * per_atom_v_loss
        if reduce:
            return v_loss.mean()
        return reduce_except_sample(v_loss, sample_dim=0)


class ACFLoss(nn.Module):
    """
    Lag-k autocorrelation function (ACF) loss on Cα backbone coordinates.

    Penalizes deviation of the predicted trajectory's normalized Cα ACF from the
    ground truth ACF at lag-k. This directly supervises the
    temporal correlation structure.

    Both pred_coordinate and true_coordinate are expected to be in the same
    augmented frame ([N_frame, N_sample, N_atom, 3]).
    """

    def __init__(self, eps: float = 1e-4, min_frames: int = 3):
        super().__init__()
        self.eps = eps
        self.min_frames = min_frames

    def _normalized_acf(self, flat: torch.Tensor, lag: int) -> torch.Tensor:
        """
        Compute normalized lag-τ ACF for a flattened trajectory.

        Args:
            flat: [N_frame, N_sample, D]  (already mean-subtracted over frames)
            lag:  integer lag

        Returns:
            acf: [N_sample]  — normalized autocorrelation at the given lag
        """
        N_frame = flat.shape[0]
        num = (flat[:N_frame - lag] * flat[lag:]).sum(dim=(0, 2))   # [N_sample]
        den = (flat ** 2).sum(dim=(0, 2)) + self.eps                 # [N_sample]
        return num / den

    def forward(
        self,
        pred_coordinate: torch.Tensor,      # [N_frame, N_sample, N_atom, 3]
        true_coordinate: torch.Tensor,      # [N_frame, N_sample, N_atom, 3]
        coordinate_mask: torch.Tensor,      # [N_atom]
        atom_to_tokatom_idx: torch.Tensor,  # [N_atom]
        is_ligand: torch.Tensor,            # [N_atom]
        max_lag: int,
        reduce: bool = True,
    ) -> torch.Tensor:
        N_frame = pred_coordinate.shape[0]
        if N_frame < self.min_frames:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0

        # Cα mask: index-1 atom within each residue is Cα (AF3 atom ordering),
        # including ligand atoms and atoms without valid coordinates.
        ca_mask = (
            ( (atom_to_tokatom_idx == 1) | is_ligand.bool() )
            & coordinate_mask.bool()
        )
        if ca_mask.sum() == 0:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0

        # [N_frame, N_sample, N_ca, 3]
        pred_ca = pred_coordinate[:, :, ca_mask, :]
        true_ca = true_coordinate[:, :, ca_mask, :]

        # Center over the time dimension so that ACF measures temporal fluctuations
        pred_ca = pred_ca - pred_ca.mean(dim=0, keepdim=True)
        true_ca = true_ca - true_ca.mean(dim=0, keepdim=True)

        # Flatten spatial dims: [N_frame, N_sample, N_ca*3]
        N_sample = pred_ca.shape[1]
        D = pred_ca.shape[2] * 3
        pred_flat = pred_ca.reshape(N_frame, N_sample, D)
        true_flat = true_ca.reshape(N_frame, N_sample, D)

        total_loss = pred_coordinate.new_zeros(pred_coordinate.shape[1])
        n_lags = 0
        lags = [2 ** i for i in range(int(math.log2(max_lag)) + 1)]
        for lag in lags:
            if N_frame <= lag:
                break
            pred_acf = self._normalized_acf(pred_flat, lag)          # [N_sample]
            true_acf = self._normalized_acf(true_flat, lag).detach()  # [N_sample]
            total_loss = total_loss + (pred_acf - true_acf) ** 2
            n_lags += 1

        if n_lags == 0:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0
        total_loss = total_loss / n_lags
        return total_loss.mean() if reduce else reduce_except_sample(total_loss, sample_dim=0)


class ClashLoss(nn.Module):
    """Penalize non-bonded atom pairs whose van der Waals shells overlap significantly."""

    def __init__(self, overlap: float = 0.6, bond_margin: float = 0.45, exclude_bonds: int = 3, gt_ratio: float = 0.95) -> None:
        super(ClashLoss, self).__init__()
        self.overlap = overlap
        self.bond_margin = bond_margin
        self.exclude_bonds = exclude_bonds
        self.gt_ratio = gt_ratio

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        ref_element: torch.Tensor,
        reduce: bool = True,
        is_ligand: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Squared-hinge clash penalty, summed over pairs, divided by the valid atom count and averaged over frames.

        Args:
            pred_coordinate (torch.Tensor): sampled frames [N_frame, N_window, N_atom, 3]
            true_coordinate (torch.Tensor): GT window frames [N_gt_frame, N_window, N_atom, 3]
            coordinate_mask (torch.Tensor): resolved-atom mask [N_atom]
            ref_element (torch.Tensor): one-hot element, column = atomic number - 1 [N_atom, 128]
            reduce (bool): average to a scalar if True, else keep [N_window]
            is_ligand (torch.Tensor | None): ligand atom mask for excluding cross-interface bonds

        Returns:
            torch.Tensor: clash loss
        """
        N_frame, N_window = pred_coordinate.shape[:2]
        pred = pred_coordinate.flatten(0, 1)
        with torch.no_grad():
            valid = coordinate_mask.bool()
            valid_pair = valid[:, None] & valid[None, :]
            element = ref_element.argmax(dim=-1)
            covalent = COVALENT_RADII.to(pred.device)[element]
            bond_cutoff = covalent[:, None] + covalent[None, :] + self.bond_margin
            bonded = valid_pair.clone()
            if is_ligand is not None:
                bonded &= is_ligand[:, None] == is_ligand[None, :]
            for x in true_coordinate.flatten(0, 1):
                bonded &= torch.cdist(x.double(), x.double()) < bond_cutoff
            nearby = torch.linalg.matrix_power(bonded.float(), self.exclude_bonds) > 0
            pair_mask = torch.triu(valid_pair & ~nearby, diagonal=1)
            vdw = VDW_RADII.to(pred.device)[element]

            cutoff = vdw[:, None] + vdw[None, :] - self.overlap
            pairs = [torch.nonzero(pair_mask & (torch.cdist(x.double(), x.double()) < cutoff)) for x in pred.detach()]
            counts = torch.tensor([len(p) for p in pairs], device=pred.device)
            frame_idx = torch.repeat_interleave(torch.arange(len(pairs), device=pred.device), counts)
            i, j = torch.cat(pairs).unbind(dim=-1)
            window_idx = frame_idx % N_window
            min_gt_dists = torch.stack([torch.linalg.norm(x[window_idx, i] - x[window_idx, j], dim=-1) for x in true_coordinate]).amin(dim=0)
            threshold = torch.minimum(cutoff[i, j], self.gt_ratio * min_gt_dists)
        
        pred_dist = torch.linalg.norm(pred[frame_idx, i] - pred[frame_idx, j], dim=-1)
        penalty = torch.relu(threshold - pred_dist) ** 2
        loss = pred.new_zeros(N_frame * N_window).index_add(0, frame_idx, penalty).view(N_frame, N_window) / valid.sum()
        return loss.mean() if reduce else loss.mean(dim=0)


class PairLoss(nn.Module):
    """Penalize bonds (1-2 pairs) and angles (1-3 pairs) that stretch or compress beyond their GT range during generation. """

    def __init__(
        self,
        margin: float = 0.45,
        l1_ratio: float = 0.93,
        h1_ratio: float = 1.07,
        l2_ratio: float = 0.9,
        h2_ratio: float = 1.1,
    ) -> None:
        super(PairLoss, self).__init__()
        self.margin = margin
        self.l1_ratio = l1_ratio
        self.h1_ratio = h1_ratio
        self.l2_ratio = l2_ratio
        self.h2_ratio = h2_ratio

    def forward(
        self,
        pred_coordinate: torch.Tensor,
        true_coordinate: torch.Tensor,
        coordinate_mask: torch.Tensor,
        ref_element: torch.Tensor,
        reduce: bool = True,
        is_ligand: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Squared-hinge bond/angle stretch/compression penalty, summed over pairs, divided by the valid atom count and averaged over frames.

        Args:
            pred_coordinate (torch.Tensor): sampled frames [N_frame, N_window, N_atom, 3]
            true_coordinate (torch.Tensor): GT window frames [N_gt_frame, N_window, N_atom, 3]
            coordinate_mask (torch.Tensor): resolved-atom mask [N_atom]
            ref_element (torch.Tensor): one-hot element, column = atomic number - 1 [N_atom, 128]
            reduce (bool): average to a scalar if True, else keep [N_window]
            is_ligand (torch.Tensor | None): ligand atom mask for excluding cross-interface bonds

        Returns:
            torch.Tensor: pair loss
        """
        N_frame, N_window = pred_coordinate.shape[:2]
        pred = pred_coordinate.flatten(0, 1)
        with torch.no_grad():
            valid = coordinate_mask.bool()
            radius = COVALENT_RADII.to(pred.device)[ref_element.argmax(dim=-1)]
            cutoff = radius[:, None] + radius[None, :] + self.margin
            bonded = valid[:, None] & valid[None, :]
            if is_ligand is not None:
                bonded &= is_ligand[:, None] == is_ligand[None, :]
            for x in true_coordinate.flatten(0, 1):
                bonded &= torch.cdist(x.double(), x.double()) < cutoff

            i, j = torch.nonzero(torch.triu(bonded.float() @ bonded.float() > 0, diagonal=1)).unbind(dim=-1)
            window_idx = torch.arange(N_window, device=pred.device).repeat_interleave(len(i))
            i, j = i.repeat(N_window), j.repeat(N_window)
            bonded_dists = torch.stack([torch.linalg.norm(x[window_idx, i] - x[window_idx, j], dim=-1) for x in true_coordinate])
            is_bond = bonded[i, j]
            hi_ratio = torch.where(is_bond, self.h1_ratio, self.h2_ratio)
            lo_ratio = torch.where(is_bond, self.l1_ratio, self.l2_ratio)
            pos_limit = torch.maximum(hi_ratio * bonded_dists.mean(dim=0), bonded_dists.amax(dim=0))
            neg_limit = torch.minimum(lo_ratio * bonded_dists.mean(dim=0), bonded_dists.amin(dim=0))
            frame_idx = (torch.arange(N_frame, device=pred.device)[:, None] * N_window + window_idx).flatten()
            i, j, pos_limit, neg_limit = i.repeat(N_frame), j.repeat(N_frame), pos_limit.repeat(N_frame), neg_limit.repeat(N_frame)
        
        pred_dist = torch.linalg.norm(pred[frame_idx, i] - pred[frame_idx, j], dim=-1)
        penalty = torch.relu(pred_dist - pos_limit) ** 2 + torch.relu(neg_limit - pred_dist) ** 2
        loss = pred.new_zeros(N_frame * N_window).index_add(0, frame_idx, penalty).view(N_frame, N_window) / valid.sum()
        return loss.mean() if reduce else loss.mean(dim=0)


class CenterLoss(nn.Module):
    """Penalize the per-frame ligand-center displacement between pred and GT."""

    def __init__(self, reduction: str = "mean"):
        super(CenterLoss, self).__init__()
        self.reduction = reduction

    def forward(
        self,
        pred_coordinate: torch.Tensor,  # [N_frame, N_sample, N_atom, 3]
        true_coordinate: torch.Tensor,  # [N_frame, N_sample, N_atom, 3]
        coordinate_mask: torch.Tensor,  # [N_atom]
        is_ligand: torch.Tensor,        # [N_atom]
        per_sample_scale: torch.Tensor = None,  # [N_frame, N_sample]
        reduce: bool = True,
    ) -> torch.Tensor:
        is_ligand_valid = is_ligand.bool() & coordinate_mask.bool()

        if is_ligand_valid.sum() == 0:
            zero = pred_coordinate.sum() * 0.0
            if reduce:
                return zero
            return reduce_except_sample(pred_coordinate, sample_dim=1) * 0.0

        is_ligand_ = is_ligand_valid[..., None]  # [N_atom, 1]
        lig_center_true = (true_coordinate * is_ligand_).sum(dim=-2) / is_ligand_.sum(dim=-2)
        lig_center_pred = (pred_coordinate * is_ligand_).sum(dim=-2) / is_ligand_.sum(dim=-2)

        center_loss = ((lig_center_true - lig_center_pred) ** 2).sum(dim=-1)

        if per_sample_scale is not None:
            center_loss = center_loss * per_sample_scale

        if reduce:
            return center_loss.mean()
        return reduce_except_sample(center_loss, sample_dim=-1)


class ProtenixLoss(nn.Module):
    """Combine diffusion MSE with clash and pair losses on differentiable rollouts."""

    def __init__(self, configs) -> None:
        super(ProtenixLoss, self).__init__()
        self.configs = configs

        weights = configs.loss.weight
        self.loss_weight = {
            "mse_loss": weights.alpha_diffusion,
            "clash_loss": weights.alpha_clash,
            "pair_loss": weights.alpha_pair,
        }

        self.mse_loss = MSELoss(**configs.loss.diffusion.mse)
        self.clash_loss = ClashLoss()
        self.pair_loss = PairLoss()

    def aggregate_losses(
        self,
        loss_fns: dict[str, Callable],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate each active loss and record its raw and weighted values."""
        cum_loss = 0.0
        all_metrics = {}
        for loss_name, loss_fn in loss_fns.items():
            weight = self.loss_weight[loss_name]
            loss_outputs = loss_fn()
            if isinstance(loss_outputs, tuple):
                loss, metrics = loss_outputs
            else:
                assert isinstance(loss_outputs, torch.Tensor)
                loss, metrics = loss_outputs, {}

            all_metrics.update(
                {f"{loss_name}/{key}": val for key, val in metrics.items()}
            )
            if not torch.isfinite(loss).all():
                logger.warning(f"{loss_name} loss is non-finite. Skipping...")
                loss = torch.zeros_like(loss)

            all_metrics[loss_name] = loss.detach().clone()
            all_metrics[f"weighted_{loss_name}"] = weight * loss.detach().clone()

            cum_loss = cum_loss + weight * loss
        all_metrics["loss"] = cum_loss.detach().clone()

        return cum_loss, all_metrics

    def calculate_losses(
        self,
        feat_dict: dict[str, Any],
        pred_dict: dict[str, torch.Tensor],
        label_dict: dict[str, Any],
        mode: str = "train",
        phase: str = "base",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Build the active loss functions for each unpadded trajectory window."""
        sigma = pred_dict["noise_level"]
        diffusion_per_sample_scale = (sigma ** 2 + self.configs.sigma_data ** 2) / (
            sigma * self.configs.sigma_data
        ) ** 2

        # Multi-system batch: losses run per window on its unpadded frames and atoms
        num_windows = label_dict["coordinate_0"].shape[0]
        N_sample = pred_dict["coordinate"].shape[1] // num_windows
        n_frames = (label_dict["traj_lens"] - 1).tolist()
        n_atoms = label_dict["atom_pad_mask"].sum(dim=-1).tolist()

        def frames(x: torch.Tensor, w: int) -> torch.Tensor:
            """Slice [N_frame, B, N_atom, ...] (or [N_frame, B]) to window w's real frames, samples and atoms."""
            x = x[: n_frames[w], w * N_sample : (w + 1) * N_sample]
            return x[:, :, : n_atoms[w]] if x.dim() > 2 else x

        def atoms(x: torch.Tensor, w: int) -> torch.Tensor:
            """Slice per-window atom features [num_windows, N_atom, ...] to window w's real atoms."""
            return x[w, : n_atoms[w]]

        def per_window(fn: Callable[[int], torch.Tensor]) -> torch.Tensor:
            """Average one scalar loss per trajectory window."""
            out = torch.stack([fn(w) for w in range(num_windows)])
            return out.mean()

        loss_fns = {
            "mse_loss": lambda: per_window(lambda w: self.mse_loss(
                pred_coordinate=frames(pred_dict["coordinate"], w),
                true_coordinate=frames(pred_dict["coordinate_gt"], w),
                coordinate_mask=atoms(label_dict["coordinate_mask"], w),
                is_rna=atoms(feat_dict["is_rna"], w),
                is_dna=atoms(feat_dict["is_dna"], w),
                is_ligand=atoms(feat_dict["is_ligand"], w),
                per_sample_scale=frames(diffusion_per_sample_scale, w),
                reduce=True,
            )),
        }
        if "grad_coordinate" in pred_dict:
            loss_fns["clash_loss"] = lambda: per_window(lambda w: self.clash_loss(
                pred_coordinate=frames(pred_dict["grad_coordinate"], w),
                true_coordinate=frames(pred_dict["coordinate_gt"], w),
                coordinate_mask=atoms(label_dict["coordinate_mask"], w),
                ref_element=atoms(feat_dict["ref_element"], w),
                is_ligand=atoms(feat_dict["is_ligand"], w),
                reduce=True,
            ))
            loss_fns["pair_loss"] = lambda: per_window(lambda w: self.pair_loss(
                pred_coordinate=frames(pred_dict["grad_coordinate"], w),
                true_coordinate=frames(pred_dict["coordinate_gt"], w),
                coordinate_mask=atoms(label_dict["coordinate_mask"], w),
                ref_element=atoms(feat_dict["ref_element"], w),
                is_ligand=atoms(feat_dict["is_ligand"], w),
                reduce=True,
            ))

        return self.aggregate_losses(loss_fns)

    def forward(
        self,
        feat_dict: dict[str, Any],
        pred_dict: dict[str, torch.Tensor],
        label_dict: dict[str, Any],
        mode: str = "train",
        phase: str = "base",
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass for calculating the cumulative loss and aggregated metrics."""
        return self.calculate_losses(
            feat_dict=feat_dict,
            pred_dict=pred_dict,
            label_dict=label_dict,
            mode=mode,
            phase=phase,
        )
