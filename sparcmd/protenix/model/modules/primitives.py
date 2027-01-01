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

import math
from functools import partial
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from esm.rotary_embedding import RotaryEmbedding

from protenix.model.triangular.layers import LayerNorm, trunc_normal_init_
from protenix.model.utils import (
    chunk_layer,
    flatten_final_dims,
    move_final_dim_to_dim,
    pad_at_dim,
    reshape_at_dim,
)

_SDPA_MAX_FLAT_BATCH = 65535


class Linear(nn.Linear):
    """Linear module with customized initialization.

    Args:
        in_features (int): Input dimension.
        out_features (int): Output dimension.
        bias (bool, optional): Whether to use bias. Defaults to True.
        device (torch.device, optional): Device. Defaults to None.
        dtype (torch.dtype, optional): Data type. Defaults to None.
        precision (torch.dtype, optional): Precision for calculation. Defaults to None.
        initializer (str, optional): initializer: choose one from ['default', 'relu', 'zeros']. Defaults to "default".
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        precision: Optional[torch.dtype] = None,
        initializer: str = "default",
    ) -> None:
        self.use_bias = bias
        self.precision = precision
        self.initializer = initializer
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )

        self._init_params()

    @torch.no_grad()
    def _init_params(self):
        if self.use_bias:
            nn.init.zeros_(self.bias)  # zero-init bias

        if self.initializer == "default":
            trunc_normal_init_(self.weight, scale=1.0)
        elif self.initializer == "relu":
            trunc_normal_init_(self.weight, scale=2.0)
        elif self.initializer == "zeros":
            nn.init.zeros_(self.weight)
        else:
            raise ValueError(f"Invalid initializer: {self.initializer}.")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.precision is not None:
            input_dtype = input.dtype
            with torch.amp.autocast("cuda", enabled=False):
                bias = (
                    self.bias.to(dtype=self.precision)
                    if self.bias is not None
                    else None
                )
                return F.linear(
                    input.to(dtype=self.precision),
                    self.weight.to(dtype=self.precision),
                    bias,
                ).to(dtype=input_dtype)
        else:
            return F.linear(input, self.weight, self.bias)


LinearNoBias = partial(Linear, bias=False)


class AdaptiveLayerNorm(nn.Module):
    """
    Implements Algorithm 26 in AF3

    Args:
        c_a (int, optional): the embedding dim of a(single feature aggregated atom info). Defaults to 768.
        c_s (int, optional):  hidden dim [for single embedding]. Defaults to 384.
    """

    def __init__(self, c_a: int = 768, c_s: int = 384) -> None:
        super(AdaptiveLayerNorm, self).__init__()
        self.layernorm_a = LayerNorm(c_a, create_scale=False, create_offset=False)
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_s = Linear(in_features=c_s, out_features=c_a, initializer="zeros")
        self.linear_nobias_s = LinearNoBias(
            in_features=c_s, out_features=c_a, initializer="zeros"
        )

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            a (torch.Tensor): the single feature aggregate per-atom representation
                [..., N_token, c_a]
            s (torch.Tensor): single embedding
                [..., N_token, c_s]

        Returns:
            torch.Tensor: the updated a from AdaLN
                [..., N_token, c_a]
        """
        a = self.layernorm_a(a)
        s = self.layernorm_s(s)
        a = torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)
        return a


class BiasInitLinear(Linear):
    """Support biasinit for nn.Linear Called just like torch.nn.Linear.

    Args:
        in_features (int): Input dimension.
        out_features (int): Output dimension.
        bias (bool, optional): whether add bias. Defaults to True.
        biasinit (float, optional): the initial bias value. Defaults to 0.0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        biasinit: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super(BiasInitLinear, self).__init__(
            in_features=in_features, out_features=out_features, bias=bias, **kwargs
        )
        nn.init.zeros_(tensor=self.weight)
        if bias:
            nn.init.constant_(tensor=self.bias, val=biasinit)


class Transition(nn.Module):
    """
    Implements Algorithm 11 in AF3

    Args:
        c_in (int): the input dimension.
        n (int): factor by which c_in is multiplied to obtain hidden dimension.
    """

    def __init__(self, c_in: int, n: int) -> None:
        super(Transition, self).__init__()
        self.n = n
        self.c_in = c_in
        self.layernorm1 = LayerNorm(c_in)
        self.linear_no_bias_a = LinearNoBias(
            in_features=c_in, out_features=n * c_in, initializer="relu"
        )
        self.linear_no_bias_b = LinearNoBias(
            in_features=c_in, out_features=n * c_in, initializer="relu"
        )
        self.linear_no_bias = LinearNoBias(
            in_features=n * c_in, out_features=c_in, initializer="zeros"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): the input tensor
                [..., c]

        Returns:
            torch.Tensor: the output tensor as the same shape of x
                [..., c]
        """
        if self.training:
            x = self.layernorm1(x)
            a = self.linear_no_bias_a(x)
            b = self.linear_no_bias_b(x)
            x = self.linear_no_bias(F.silu(a) * b)
            return x
        else:
            other_dims = x.shape[:-1]
            dim_size = x.shape[-1]
            size = x.shape[-2]
            x = x.reshape(-1, dim_size)
            chunk_num = 1 if size < 3200 else 8
            chunks = torch.chunk(x, chunk_num, dim=-2)
            outputs = torch.empty(
                (x.shape[0], self.c_in), dtype=x.dtype, device=x.device
            )
            start = 0
            for chunk in chunks:
                y = self.layernorm1(chunk)
                a = self.linear_no_bias_a(y)
                a = F.silu(a, True)
                b = self.linear_no_bias_b(y)
                del y
                b *= a
                del a
                b = self.linear_no_bias(b)
                outputs[start : start + b.shape[0]] = b
                start += b.shape[0]
                del b
            outputs = outputs.reshape(*other_dims, self.c_in)
            return outputs


_SDPA_BIAS_ALIGN = 16


def _sdpa_broadcast_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: torch.Tensor,
) -> Optional[torch.Tensor]:
    """SDPA over [*lead, L, E] inputs without materializing the bias' broadcast dims.

    The leading dims over which ``attn_bias`` has size 1 (e.g. frames for pair bias,
    tokens/atoms for the temporal bias) become SDPA's batch dim and are broadcast with
    stride 0; the remaining leading dims become the head dim. Every (batch, head) slice
    sees exactly the same q/k/v/bias values as the flattened path, so the kernel output is
    unchanged; only the copies are avoided. Returns None when the bias has no broadcast
    leading prefix (the caller then uses the flattened path).
    """
    lead = q.shape[:-2]
    n_lead = len(lead)
    if attn_bias.dim() > n_lead + 2:
        return None
    bias = attn_bias.reshape((1,) * (n_lead + 2 - attn_bias.dim()) + attn_bias.shape)
    n_prefix = 0
    while n_prefix < n_lead and bias.shape[n_prefix] == 1:
        n_prefix += 1
    n_batch = math.prod(lead[:n_prefix])
    if n_batch == 1:
        # nothing to broadcast; keep the original path (it can pass the bias as a strided
        # view, which SDPA handles with a different kernel than the padded copy below)
        return None
    n_head = math.prod(lead[n_prefix:])
    if n_head > _SDPA_MAX_FLAT_BATCH or k.shape[:-2] != lead or v.shape[:-2] != lead:
        return None
    L, S = q.shape[-2], k.shape[-2]
    bias = bias.expand(*bias.shape[:n_prefix], *lead[n_prefix:], L, S).reshape(1, n_head, L, S)
    if bias.stride(-2) % _SDPA_BIAS_ALIGN != 0 or bias.stride(0) % _SDPA_BIAS_ALIGN != 0 or bias.stride(1) % _SDPA_BIAS_ALIGN != 0:
        # pad the (small, un-broadcast) bias once so SDPA does not pad the broadcast one
        pad = (-S) % _SDPA_BIAS_ALIGN
        bias = F.pad(bias, (0, pad))[..., :S] if pad else bias.contiguous()
    q_ = q.reshape(n_batch, n_head, L, q.shape[-1])
    k_ = k.reshape(n_batch, n_head, S, k.shape[-1])
    v_ = v.reshape(n_batch, n_head, S, v.shape[-1])
    if n_batch <= _SDPA_MAX_FLAT_BATCH:
        out = F.scaled_dot_product_attention(query=q_, key=k_, value=v_, attn_mask=bias, scale=1.0)
    else:
        out = torch.cat(
            [
                F.scaled_dot_product_attention(
                    query=q_[i : i + _SDPA_MAX_FLAT_BATCH],
                    key=k_[i : i + _SDPA_MAX_FLAT_BATCH],
                    value=v_[i : i + _SDPA_MAX_FLAT_BATCH],
                    attn_mask=bias,
                    scale=1.0,
                )
                for i in range(0, n_batch, _SDPA_MAX_FLAT_BATCH)
            ]
        )
    return out.reshape(*lead, L, out.shape[-1])


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    use_efficient_implementation: bool = True,
    inplace_safe: bool = False,
    first_frame_weight: bool = False,
) -> torch.Tensor:
    """Attention.

    Args:
        q (torch.Tensor): query tensor of shape [..., n_q, d]
        k (torch.Tensor): key tensor of shape [..., n_kv, d]
        v (torch.Tensor): value tensor of shape[..., n_kv, d]
        attn_bias (torch.Tensor, optional): attention bias tensor of shape [..., n_q, n_kv]. Defaults to None.
        use_efficient_implementation (bool): whether to use the torch.nn.functional.scaled_dot_product_attention, Defaults to True.
        first_frame_weight (bool): whether to redistribute attention probability mass toward the first
            key (the reference frame). Only takes effect in the non-efficient (manual) path. Defaults to False.

    Returns:
        torch.Tensor: output of tensor [..., n_q, d]
    """
    assert k.shape == v.shape

    # Upcast to compute attn_weights
    input_dtype = q.dtype
    q = q.to(dtype=torch.float32)
    k = k.to(dtype=torch.float32)
    if attn_bias is not None:
        attn_bias = attn_bias.to(dtype=torch.float32)

    if use_efficient_implementation:
        try:
            if q.dim() > 4 and attn_bias is not None:
                out = _sdpa_broadcast_bias(q, k, v, attn_bias)
                if out is not None:
                    return out
            if q.dim() > 4:
                q_lead = q.shape[:-2]
                flat_batch = math.prod(q_lead)
                if flat_batch <= _SDPA_MAX_FLAT_BATCH:
                    q_ = q.reshape(1, -1, q.shape[-2], q.shape[-1])
                    k_ = k.reshape(1, -1, k.shape[-2], k.shape[-1])
                    v_ = v.reshape(1, -1, v.shape[-2], v.shape[-1])
                    bias_ = (
                        attn_bias.expand(*q_lead, *attn_bias.shape[-2:]).reshape(
                            1, -1, attn_bias.shape[-2], attn_bias.shape[-1]
                        )
                        if attn_bias is not None
                        else None
                    )
                    attn_output = F.scaled_dot_product_attention(
                        query=q_,
                        key=k_,
                        value=v_,
                        attn_mask=bias_,
                        scale=1.0,
                    )
                    return attn_output.reshape(*q_lead, attn_output.shape[-2], attn_output.shape[-1])

            attn_output = F.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                attn_mask=attn_bias,
                scale=1.0,
            )
            return attn_output
        except Exception as e:
            print(q.size(), k.size(), attn_bias.size())
            print(f"Error: {e}")

    with torch.amp.autocast("cuda", enabled=False):
        # [..., n_kv, d] -> [..., d, n_kv]
        k = k.transpose(-1, -2)

        # [..., n_q, d], [..., d, n_kv] -> [..., n_q, n_kv]
        attn_weights = q @ k

        if attn_bias is not None:
            if inplace_safe:
                attn_weights += attn_bias
            else:
                attn_weights = attn_weights + attn_bias

        # [..., n_q, n_kv]
        attn_weights = F.softmax(attn_weights, dim=-1)

        if first_frame_weight:
            # Increase the first frame (key) weight by adding 0.1 probability mass.
            # We shrink the original distribution to 0.90 and add 0.10 to the first key,
            # so sum(attn_weights, dim=-1) is still 1.0.
            attn_weights = attn_weights * 0.9
            attn_weights[..., 0] = attn_weights[..., 0] + 0.1

    # [..., n_q, n_kv], [..., n_kv, d] -> [..., n_q, d]
    attn_output = attn_weights.to(dtype=input_dtype) @ v

    return attn_output


def rearrange_qk_to_dense_trunk(
    q: Union[torch.Tensor, list[torch.Tensor]],
    k: Union[torch.Tensor, list[torch.Tensor]],
    dim_q: Union[int, list[int]],
    dim_k: Union[int, list[int]],
    n_queries: int = 32,
    n_keys: int = 128,
    compute_mask: bool = True,
) -> tuple[
    Union[torch.Tensor, list[torch.Tensor]],
    Union[torch.Tensor, list[torch.Tensor]],
    dict[str, Any],
]:
    """Rearrange q/k into blocked tensors for local operations.

    Args:
        q (torch.Tensor): query tensor. Could be a tensor or a list of tensors.
            [..., n_q, ...] (n_q is at dimension dim_q)
        k (torch.Tensor | List[torch.Tensor]): key tensor. Could be a tensor or a list of tensors.
            [..., n_k, ...] (n_k is at dimension dim_k)
        dim_q (int): along which dimension to build the trunks. Could be an int or a list of int.
        dim_k (int): along which dimension to build the trunks. Could be an int or a list of int.
        n_queries (int, optional): local window size of query tensor.
        n_keys (int, optional): local window size of key/value tensor.

    Returns:
        tuple[Union[torch.Tensor, list[torch.Tensor]]]:
            q_trunked: torch.Tensor or list of tensors. Same as the input type.
                [..., n_trunks, n_queries, ...]
            k_trunked: torch.Tensor or list of tensors. Same as the input type.
                [..., n_trunks, n_keys, ...]
            padding_info (dict):
                mask_trunked: torch.Tensor
                    [n_trunks, n_queries, n_keys]
                q_pad: query padded dimension
    """

    assert n_keys >= n_queries
    assert n_queries & 0x01 == 0
    assert n_keys & 0x01 == 0

    def basic_checks(x, dim_x):
        if isinstance(x, list):
            x_is_list = True
            assert isinstance(dim_x, list)
        else:
            x_is_list = False
            x = [x]
            dim_x = [dim_x]
        n_x = x[0].size(dim_x[0])
        for i in range(len(dim_x)):
            if dim_x[i] < 0:
                dim_x[i] = len(x[i].shape) + dim_x[i]
            assert x[i].size(dim_x[i]) == n_x
        return x, dim_x, x_is_list, n_x, len(x)

    q, dim_q, q_is_list, n, num_q = basic_checks(q, dim_q)
    k, dim_k, k_is_list, n_k, num_k = basic_checks(k, dim_k)

    assert n == n_k
    n_trunks = int(math.ceil(n / n_queries))
    q_pad_length = n_trunks * n_queries - n

    q_new = [
        pad_at_dim(q[i], dim=dim_q[i], pad_length=(0, q_pad_length))
        for i in range(num_q)
    ]
    q_trunked = [
        reshape_at_dim(q_new[i], dim=dim_q[i], target_shape=(n_trunks, n_queries))
        for i in range(num_q)
    ]

    pad_left = (n_keys - n_queries) // 2
    pad_right = int((n_trunks - 1 / 2) * n_queries + n_keys / 2 - n + 1 / 2)

    k_new = [
        pad_at_dim(k[i], dim=dim_k[i], pad_length=(pad_left, pad_right))
        for i in range(num_k)
    ]
    k_trunked = [
        k_new[i].unfold(dim_k[i], size=n_keys, step=n_queries) for i in range(num_k)
    ]
    k_trunked = [
        move_final_dim_to_dim(k_trunked[i], dim=dim_k[i] + 1) for i in range(num_k)
    ]

    if compute_mask:
        pad_mask = q[0].new_ones(
            *(1,) * len(q[0].shape[:-2]),
            n + q_pad_length,
            n + pad_left + pad_right,
            requires_grad=False,
        )
        pad_mask[..., :n, :pad_left] = 0
        pad_mask[..., :n, (pad_left + n) :] = 0
        pad_mask[..., n:, :] = 0

        concat_split_data = optimized_concat_split(pad_mask, n_queries)
        pad_mask_trunked = (
            concat_split_data.unfold(
                -1, n_keys, pad_mask.size(-1) + n_queries
            ).transpose(-2, -3)
        ).bool()
    else:
        pad_mask_trunked = None

    if not q_is_list:
        q_trunked = q_trunked[0]
    if not k_is_list:
        k_trunked = k_trunked[0]

    padding_info = {
        "mask_trunked": pad_mask_trunked,
        "q_pad": q_pad_length,
        "k_pad_left": pad_left,
        "k_pad_right": pad_right,
    }

    return q_trunked, k_trunked, padding_info


def optimized_concat_split(attn_bias: torch.Tensor, n_queries: int) -> torch.Tensor:
    """Optimized concatenation and splitting of attention bias tensor.

    Args:
        attn_bias (torch.Tensor): The attention bias tensor.
            Shape: [..., D, E]
        n_queries (int): The number of queries in each split.

    Returns:
        torch.Tensor: The reshaped and permuted attention bias tensor.
            Shape: [..., n_queries, D // n_queries * E]
    """
    D = attn_bias.size(-2)
    E = attn_bias.size(-1)
    assert D % n_queries == 0
    num_splits = D // n_queries
    reshaped = attn_bias.reshape(*attn_bias.shape[:-2], num_splits, n_queries, E)
    permuted = reshaped.permute(*range(reshaped.dim() - 3), -2, -3, -1)
    output = permuted.reshape(*attn_bias.shape[:-2], n_queries, num_splits * E)
    return output


def rearrange_to_dense_trunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_queries: int,
    n_keys: int,
    attn_bias: Optional[torch.Tensor] = None,
    inf: float = 1e10,
) -> tuple[Union[torch.Tensor, int]]:
    """Rearrange q/k/v/bias into blocked tensors for local attention.

    Args:
        q (torch.Tensor): query tensor
            [..., n_q, d]
        k (torch.Tensor): key tensor
            [..., n_kv, d]
        v (torch.Tensor): value tensor
            [..., n_kv, d]
        attn_bias (torch.Tensor, optional): attention bias
            [..., n_q, n_kv] or None
        n_queries (int, optional): local window size of query tensor.
        n_keys (int, optional): local window size of key/value tensor.
        inf (float, optional): used for attention masking. Defaults to 1e10.

    Returns:
        tuple[Union[torch.Tensor, int]]:
            q_trunked
                [..., n_trunks, n_queries, d]
            k_trunked / v_trunked
                [..., n_trunks, n_keys, d]
            attn_bias_trunked:  padded position filled with -inf
                [..., n_trunks, n_queries, n_keys]
            q_pad_length: query padded dimension
    """
    assert n_keys >= n_queries
    assert n_queries & 0x01 == 0
    assert n_keys & 0x01 == 0

    n, d = q.shape[-2:]

    q_trunked, kv_trunked, padding_info = rearrange_qk_to_dense_trunk(
        q=q,
        k=[k, v],
        dim_q=-2,
        dim_k=[-2, -2],
        n_queries=n_queries,
        n_keys=n_keys,
        compute_mask=False,
    )
    q_pad_length, pad_left, pad_right = (
        padding_info["q_pad"],
        padding_info["k_pad_left"],
        padding_info["k_pad_right"],
    )

    # Padded_width = n + pad_left + pad_right
    if attn_bias is None:
        attn_bias = q.new_zeros(
            *(1,) * len(q.shape[:-2]), n + q_pad_length, n + pad_left + pad_right
        )
        attn_bias[..., :n, 0:pad_left] = -inf
        attn_bias[..., :n, pad_left + n : :] = -inf
        attn_bias[..., n::, :] = -inf
    else:
        attn_bias = F.pad(attn_bias, (pad_left, pad_right, 0, q_pad_length), value=-inf)

    concat_split_data = optimized_concat_split(attn_bias, n_queries)
    attn_bias_trunked = concat_split_data.unfold(
        -1, n_keys, attn_bias.shape[-1] + n_queries
    ).transpose(-2, -3)
    return q_trunked, kv_trunked[0], kv_trunked[1], attn_bias_trunked, q_pad_length


def _local_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_queries: int,
    n_keys: int,
    attn_bias: Optional[torch.Tensor] = None,
    trunked_attn_bias: Optional[torch.Tensor] = None,
    inf: float = 1e10,
    use_efficient_implementation: bool = True,
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Local attention

    Args:
        q (torch.Tensor): query tensor
            [..., Q, d]
        k (torch.Tensor): key tensor
            [..., K, d]
        v (torch.Tensor): value tensor
            [..., K, d]
        n_queries (int): local window size of query.
        n_keys (int): local window size of key/value.
        attn_bias (torch.Tensor, optional): the input biases for attention. Defaults to None.
            [..., Q, K]
        trunked_attn_bias (torch.Tensor, optional): the input biases where shape has been rearranged to dense trunks. Defaults to None.
            [..., n_trunks, n_queries, n_keys]
        inf (float): inf number used for attention bias. Defaults to 1e10.
        use_efficient_implementation (bool): whether to use the torch.nn.functional.scaled_dot_product_attention, Defaults to True.
    Returns:
        torch.Tensor: standard attention output
            [..., Q, d]
    """
    assert q.shape == k.shape == v.shape  # local attention doesn't make sense if Q != K

    # Prepare for attention qkv, q: [..., n_trunks, n_queries, d], kv: [..., n_trunks, n_keys, d]

    # Rerrange to dense trunks
    # q: [*, n, d] -> [*, n_trunks, n_queries, d]
    # kv: [*, n, d] -> [*, n_trunks, n_keys, d]
    # attn_bias: [*, n, d] -> [*, n_trunks, n_queries, n_keys]
    (
        q_trunked,
        k_trunked,
        v_trunked,
        attn_bias_trunked,
        q_pad_length,
    ) = rearrange_to_dense_trunk(
        q=q,
        k=k,
        v=v,
        n_queries=n_queries,
        n_keys=n_keys,
        attn_bias=attn_bias,
        inf=inf,
    )

    # Apply attention
    # [..., n_trunks, n_queries, d]
    if trunked_attn_bias is not None:
        attn_bias_trunked = attn_bias_trunked + trunked_attn_bias

    if chunk_size is not None:
        attn_inputs = {
            "q": q_trunked,
            "k": k_trunked,
            "v": v_trunked,
            "attn_bias": attn_bias_trunked,
        }
        out = chunk_layer(
            partial(
                _attention,
                use_efficient_implementation=use_efficient_implementation,
                inplace_safe=inplace_safe,
            ),
            attn_inputs,
            chunk_size=chunk_size,
            no_batch_dims=len(attn_bias_trunked.shape[:-2]),
            _out=None,
        )
    else:
        out = _attention(
            q=q_trunked,
            k=k_trunked,
            v=v_trunked,
            attn_bias=attn_bias_trunked,
            use_efficient_implementation=use_efficient_implementation,
            inplace_safe=inplace_safe,
        )

    # Revert back to orignal shape and remove q_pad_length
    # [..., n_trunks, n_queries, d] ->  [..., n_trunks * n_queries, d] ->  [..., n, d]
    out = out.reshape(*out.shape[:-3], -1, out.shape[-1])
    if q_pad_length > 0:
        out = out[..., :-q_pad_length, :]
    return out


def create_local_attn_bias(
    n: int, n_queries: int, n_keys: int, inf: float = 1e10, device: torch.device = None
) -> torch.Tensor:
    """Create local attention bias based on query window n_queries and kv window n_keys.

    Args:
        n (int): the length of quiries
        n_queries (int): window size of quiries
        n_keys (int): window size of keys/values
        inf (float, optional): the inf to mask attention. Defaults to 1e10.
        device (torch.device, optional): cuda|cpu|None. Defaults to None.

    Returns:
        torch.Tensor: the diagonal-like global attention bias
    """
    n_trunks = int(math.ceil(n / n_queries))
    padded_n = n_trunks * n_queries
    attn_mask = torch.zeros(padded_n, padded_n, device=device)
    for block_index in range(0, n_trunks):
        i = block_index * n_queries
        j1 = max(0, n_queries * block_index - (n_keys - n_queries) // 2)
        j2 = n_queries * block_index + (n_queries + n_keys) // 2
        attn_mask[i : i + n_queries, j1:j2] = 1.0
    attn_bias = (1 - attn_mask) * -inf
    return attn_bias.to(device=device)[:n, :n]


def _get_alibi_slopes(n_heads: int) -> list[float]:
    def _power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * (start**i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return _power_of_2(n_heads)
    closest = 2 ** math.floor(math.log2(n_heads))
    return _power_of_2(closest) + _get_alibi_slopes(2 * closest)[0::2][: n_heads - closest]


class Attention(nn.Module):
    """Standard multi-head attention
    Ref to openfold:
    https://github.com/aqlaboratory/openfold/blob/feb45a521e11af1db241a33d58fb175e207f8ce0/openfold/model/primitives.py#L340

    Args:
        c_q (int): Input dimension of query data
        c_k (int): Input dimension of key data
        c_v (int): Input dimension of value data
        c_hidden (int): Per-head hidden dimension
        num_heads (int): Number of attention heads
        gating (bool, optional): Whether the output should be gated using query data. Defaults to True.
        q_linear_bias (bool, optional): whether use Linear with bias as in AF3. Defaults to True.
        local_attention_method (str, optional): local attention method, options:
          - global_attention_with_bias: use full size global attention with sparse attention bias
          - local_cross_attention: use local cross attention to minimize computation
        use_efficient_implementation (bool): whether to use the torch.nn.functional.scaled_dot_product_attention, Defaults to True.
        zero_init (bool, optional): whether to zero-initialize the output layer. Defaults to True.
        use_linear_bias (bool, optional): whether to add an ALiBi-style linear bias based on
            positional distance. Defaults to False.

    Notes:
        if use_efficient_implementation == True, torch.nn.functional.scaled_dot_product_attention will
        be used to compute attention efficiently
        There are currently three supported implementations of scaled dot product attention:
            1. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

            2. Memory-Efficient Attention

            3. A PyTorch implementation defined in C++ matching the above formulation

        The function may call optimized kernels for improved performance when using the CUDA backend.
        For all other backends, the PyTorch implementation will be used.All implementations are enabled by default.
        Scaled dot product attention attempts to automatically select the most optimal implementation based on the inputs.
    """

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_hidden: int,
        num_heads: int,
        gating: bool = True,
        q_linear_bias: bool = True,
        local_attention_method: str = "global_attention_with_bias",
        use_efficient_implementation: bool = True,
        zero_init: bool = True,
        causal_mask: Optional[bool] = None,
        use_linear_bias: bool = False,
        use_rotary_embeddings: bool = False,
        first_frame_weight: bool = False,
        time_attn: bool = False,
        beta: float = 1.0,
    ) -> None:
        super(Attention, self).__init__()
        self.c_q = c_q
        self.c_k = c_k
        self.c_v = c_v
        self.c_hidden = c_hidden
        self.num_heads = num_heads
        self.gating = gating
        self.local_attention_method = local_attention_method
        self.use_efficient_implementation = use_efficient_implementation
        self.causal_mask = causal_mask
        self.use_linear_bias = use_linear_bias
        self.first_frame_weight = first_frame_weight
        self.time_attn = time_attn
        self.beta = beta

        self.kv_cache = None
        self.curr = 0
        self.num_tokens_per_seq = 1
        self.num_seqs = 1
        self.kv_pin_sink = True
        # True while kv_history snapshots (views of kv_cache[..., :curr]) may be referenced
        self.kv_history_shared = False
        # {key: (bias, refs)} for grad-free temporal-bias reuse; enabled (not None) only inside
        # DiffusionModule.conditioning_cache
        self._temporal_bias_cache: Optional[dict] = None

        # DISCREPANCY: c_hidden is not the per-head channel dimension, as
        # stated in the supplement, but the overall channel dimension.
        if q_linear_bias:
            # Attention in AF3
            self.linear_q = Linear(
                in_features=self.c_q, out_features=self.c_hidden * self.num_heads
            )
        else:
            # Vanilla attention
            self.linear_q = LinearNoBias(self.c_q, self.c_hidden * self.num_heads)
        self.linear_k = LinearNoBias(self.c_k, self.c_hidden * self.num_heads)
        self.linear_v = LinearNoBias(self.c_v, self.c_hidden * self.num_heads)
        self.linear_o = LinearNoBias(self.c_hidden * self.num_heads, self.c_q)
        self.linear_g = None
        if self.gating:
            self.linear_g = LinearNoBias(
                self.c_q, self.c_hidden * self.num_heads, initializer="zeros"
            )
            self.sigmoid = nn.Sigmoid()

        self.zero_init = zero_init
        if self.zero_init:
            # zero init the output layer
            nn.init.zeros_(self.linear_o.weight)

        self.rot_emb = None
        if use_rotary_embeddings:
            self.rot_emb = RotaryEmbedding(dim=self.c_hidden)

        if use_linear_bias:
            slopes = torch.tensor(_get_alibi_slopes(self.num_heads)) * -1  # [H]
            self.slopes_param = nn.Parameter(slopes)

    def _prep_qkv(
        self, q_x: torch.Tensor, kv_x: torch.Tensor, apply_scale: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare qkv

        Args:
            q_x (torch.Tensor): the input x for q
                [..., c_q]
            kv_x (torch.Tensor): the input x for kv
                [..., c_k]
                [..., c_v]
            apply_scale (bool, optional): apply scale to dot product qk. Defaults to True.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: the return q/k/v
                # [..., H, Q/K/V, C_hidden]
        """
        # [*, Q/K/V, H * C_hidden]
        q = self.linear_q(q_x)
        k = self.linear_k(kv_x)
        v = self.linear_v(kv_x)

        # [*, Q/K/V, H, C_hidden]
        q = q.view(q.shape[:-1] + (self.num_heads, -1))
        k = k.view(k.shape[:-1] + (self.num_heads, -1))
        v = v.view(v.shape[:-1] + (self.num_heads, -1))

        # [*, H, Q/K/V, C_hidden]
        q = q.transpose(-2, -3)
        k = k.transpose(-2, -3)
        v = v.transpose(-2, -3)

        if apply_scale:
            q = q / math.sqrt(self.c_hidden)

        if self.rot_emb is not None:
            q, k = self.rot_emb(q, k)

        return q, k, v

    def _wrap_up(self, o: torch.Tensor, q_x: torch.Tensor) -> torch.Tensor:
        """

        Args:
            o (torch.Tensor): the output of attention
                [..., G/Q, H, C_hidden]
            q_x (torch.Tensor): the input for gated g
                [..., Q, c_q]

        Returns:
            torch.Tensor: the output of attention
        """
        if self.linear_g is not None:
            g = self.sigmoid(self.linear_g(q_x))

            # [*, G/Q, H, C_hidden]
            g = g.view(g.shape[:-1] + (self.num_heads, -1))
            o = o * g

        # [*, Q, H * C_hidden]
        o = flatten_final_dims(o, num_dims=2)

        # [*, Q, C_q]
        o = self.linear_o(o)

        return o

    def _init_kv_cache(
        self,
        shape,
        num_tokens_per_seq,
        num_seqs,
        num_buffer_seqs,
        dtype,
        device,
        pin_sink: bool = True
    ) -> None:
        self.num_tokens_per_seq = num_tokens_per_seq
        self.committed_capacity = num_tokens_per_seq * num_seqs
        self.kv_cache_size = num_tokens_per_seq * (num_seqs + num_buffer_seqs)
        self.kv_pin_sink = pin_sink
        self.kv_history_shared = False
        shape[-2] = self.kv_cache_size
        self.kv_cache = {
            "k": torch.zeros(shape, dtype=dtype, device=device),
            "v": torch.zeros(shape, dtype=dtype, device=device),
        }
        self.curr = 0

    def _reset_kv_cache(self) -> None:
        self.kv_cache = None
        self.curr = 0
        self.kv_history_shared = False

    def kv_history(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Views of the committed keys/values ``kv_cache[..., :curr]``, for an explicit
        ``kv_history`` argument (stays valid: later writes only append past ``curr`` and
        eviction then switches to fresh buffers)."""
        assert self.kv_cache is not None
        self.kv_history_shared = True
        return self.kv_cache["k"][..., : self.curr, :], self.kv_cache["v"][..., : self.curr, :]

    def _update_kv_cache(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        write: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Temporal KV cache over seq dim -2 (k/v: [..., H, L, C]).

        Pins the first block as an attention sink and evicts the oldest
        non-sink frames when full. ``write`` stores finalized clean k/v and
        returns the resulting committed history, including the current block,
        so the clean-cache forward is contextual. A read prepends detached
        history to the live window without committing it.
        """
        assert self.kv_cache is not None

        seq_len = k.shape[-2]
        if write:
            sink_len = self.num_tokens_per_seq if self.kv_pin_sink else 0
            capacity = self.committed_capacity - sink_len

            store_k, store_v = k, v
            store_len = seq_len
            if seq_len > capacity:
                store_k = k[..., -capacity:, :]
                store_v = v[..., -capacity:, :]
                store_len = capacity

            num_evicted = max(self.curr + store_len - self.committed_capacity, 0)
            num_evicted = min(num_evicted, self.curr - sink_len)
            if num_evicted > 0:  # keep the sink block (if any), slide the rest left
                rolled = self.curr - sink_len - num_evicted
                if self.kv_history_shared:
                    # views of the current buffers are held by kv_history snapshots (for
                    # checkpoint recomputation): slide into fresh buffers instead of in place
                    for key in ("k", "v"):
                        old = self.kv_cache[key]
                        new = torch.zeros_like(old)
                        new[..., :sink_len, :] = old[..., :sink_len, :]
                        new[..., sink_len : sink_len + rolled, :] = old[..., sink_len + num_evicted : sink_len + num_evicted + rolled, :]
                        self.kv_cache[key] = new
                    self.kv_history_shared = False
                else:
                    self.kv_cache["k"][..., sink_len : sink_len + rolled, :] = self.kv_cache["k"][..., sink_len + num_evicted : sink_len + num_evicted + rolled, :].clone()
                    self.kv_cache["v"][..., sink_len : sink_len + rolled, :] = self.kv_cache["v"][..., sink_len + num_evicted : sink_len + num_evicted + rolled, :].clone()
                self.curr -= num_evicted

            # Preserve the post-eviction history for this cache-write forward.
            # The persistent cache may be smaller than the incoming block, in
            # which case only the block tail is committed below, but every
            # current-frame query should still see the full live clean block.
            past_k = self.kv_cache["k"][..., : self.curr, :]
            past_v = self.kv_cache["v"][..., : self.curr, :]

            self.kv_cache["k"][..., self.curr : self.curr + store_len, :] = store_k.detach()
            self.kv_cache["v"][..., self.curr : self.curr + store_len, :] = store_v.detach()
            self.curr = min(self.curr + store_len, self.committed_capacity)

            return torch.cat([past_k, k], dim=-2), torch.cat([past_v, v], dim=-2)

        if not k.requires_grad and not v.requires_grad:
            end_idx = self.curr + seq_len
            self.kv_cache["k"][..., self.curr:end_idx, :] = k
            self.kv_cache["v"][..., self.curr:end_idx, :] = v
            return self.kv_cache["k"][..., :end_idx, :], self.kv_cache["v"][..., :end_idx, :]
        else:
            past_k = self.kv_cache["k"][..., :self.curr, :]
            past_v = self.kv_cache["v"][..., :self.curr, :]
            return torch.cat([past_k, k], dim=-2), torch.cat([past_v, v], dim=-2)

    def forward(
        self,
        q_x: torch.Tensor,
        kv_x: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        trunked_attn_bias: Optional[torch.Tensor] = None,
        n_queries: Optional[int] = None,
        n_keys: Optional[int] = None,
        inf: Optional[float] = 1e10,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        time_interval: float = 1.0,
        time_chunk_size: int = 1,
        causal_mask: Optional[torch.Tensor] = None,
        use_kv_cache: bool = False,
        kv_cache_write: bool = False,
        num_tokens_per_seq: int = 1,
        num_seqs: int = 1,
        num_buffer_seqs: int = 1,
        seq_first: bool = False,
        kv_history: Optional[dict] = None,
    ) -> torch.Tensor:
        """

        Args:
            q_x (torch.Tensor): the input x for q
                [..., Q, C_q]; with ``seq_first`` the sequence axis is dim 0 instead,
                i.e. [Q, *, C_q] (the output then uses the same layout).
            kv_x (torch.Tensor): the input x for k/v
                [..., K, C_k]
            attn_bias (torch.Tensor, optional): the input biases for attention. Defaults to None.
                [..., H, Q, K] or [..., Q, K]
            trunked_attn_bias (torch.Tensor, optional): the input biases where shape has been rearranged to dense trunks. Defaults to None.
                [..., H, n_trunks, n_queries, n_keys] or [..., n_trunks, n_queries, n_keys]
            n_queries (int, optional): local window size of query tensor. If not None, will perform local attention. Defaults to None.
            n_keys (int, optional): local window size of key tensor. Defaults to None.
            time_chunk_size (int): Number of sequence entries per time point.

        Returns:
            torch.Tensor: attention update
                [*, Q, C_q]
        """

        q, k, v = self._prep_qkv(q_x=q_x, kv_x=kv_x, apply_scale=True)
        if seq_first:
            # Projections ran on the contiguous [Q, *, c] input (same rows as the transposed
            # layout); only move the sequence axis next to the head dim as views:
            # [Q, ..., H, X, C] -> [X, ..., H, Q, C]
            q, k, v = (t.transpose(0, -2) for t in (q, k, v))

        if attn_bias is not None:
            if len(attn_bias.shape) != len(q.shape):
                # Expand at head dim, got shape [..., 1, Q, K]
                attn_bias = attn_bias.unsqueeze(dim=-3)

        if trunked_attn_bias is not None:
            # NOTE: trunked_attn_bias can only be used with "local_cross_attention" method
            if len(trunked_attn_bias.shape) != len(q.shape) + 1:
                # Expand at head dim, got shape [..., 1, n_trunks, n_queries, n_keys]
                trunked_attn_bias = trunked_attn_bias.unsqueeze(dim=-4)

        if n_queries and n_keys:
            if self.local_attention_method == "global_attention_with_bias":
                local_attn_bias = create_local_attn_bias(
                    q.shape[-2], n_queries, n_keys, inf=inf, device=q.device
                )
                # Expand to same shape as attn_bias
                local_attn_bias = local_attn_bias.reshape(
                    (1,) * (len(q.shape[:-2])) + local_attn_bias.shape
                )
                if attn_bias is not None:
                    if inplace_safe:
                        local_attn_bias += attn_bias
                    else:
                        local_attn_bias = local_attn_bias + attn_bias
                o = _attention(
                    q=q,
                    k=k,
                    v=v,
                    attn_bias=local_attn_bias,
                    use_efficient_implementation=self.use_efficient_implementation,
                    inplace_safe=inplace_safe,
                )

            elif self.local_attention_method == "local_cross_attention":
                o = _local_attention(
                    q=q,
                    k=k,
                    v=v,
                    n_queries=n_queries,
                    n_keys=n_keys,
                    attn_bias=attn_bias,
                    trunked_attn_bias=trunked_attn_bias,
                    inf=inf,
                    use_efficient_implementation=self.use_efficient_implementation,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            else:
                raise ValueError(
                    f"Invalid local attention method: {self.local_attention_method}"
                )
        else:
            if use_kv_cache and kv_history is not None:
                # past keys/values from an explicit snapshot (DiffusionModule.kv_history) rather
                # than the mutable cache, so checkpoint recomputation sees the same history
                past_k, past_v = kv_history[id(self)]
                k, v = torch.cat([past_k, k], dim=-2), torch.cat([past_v, v], dim=-2)
            elif use_kv_cache:
                if self.kv_cache is None:
                    self._init_kv_cache(list(k.shape), num_tokens_per_seq, num_seqs, num_buffer_seqs, k.dtype, k.device)
                k, v = self._update_kv_cache(k, v, write=kv_cache_write)

            tgt_len = q.shape[-2]
            src_len = k.shape[-2]

            bias_cache, bias_key = None, None
            if self._temporal_bias_cache is not None and attn_bias is None and not torch.is_grad_enabled():
                bias_cache = self._temporal_bias_cache
                refs = tuple(t for t in (time_interval, causal_mask) if isinstance(t, torch.Tensor))
                bias_key = (
                    tgt_len, src_len, time_chunk_size, q.dim(), q.dtype, q.device,
                    tuple((t.data_ptr(), tuple(t.shape), t._version) for t in refs),
                    None if isinstance(time_interval, torch.Tensor) else float(time_interval),
                    causal_mask is None,
                )
                cached = bias_cache.get(bias_key)
            else:
                cached = None

            if cached is not None:
                attn_bias = cached[0]
            elif self.use_linear_bias:
                k_pos = torch.arange(src_len, device=q.device) // time_chunk_size
                q_pos = torch.arange(src_len - tgt_len, src_len, device=q.device) // time_chunk_size
                k_pos = k_pos.to(torch.bfloat16)
                q_pos = q_pos.to(torch.bfloat16)
                frame_dist = torch.abs(q_pos[:, None] - k_pos[None, :])  # [tgt_len, src_len]
                time_interval = torch.as_tensor(time_interval, device=q.device).reshape(-1, 1, 1, 1)
                alibi_bias = self.slopes_param.unsqueeze(-1).unsqueeze(-1) * frame_dist[None] * time_interval
                alibi_bias = torch.clamp(-alibi_bias, min=1e-6) ** self.beta
                linear_bias = -alibi_bias.unsqueeze(0).to(q)  # [1, 1 or B, H, tgt_len, src_len]
                attn_bias = linear_bias if attn_bias is None else attn_bias + linear_bias

            if cached is None and causal_mask is not None:
                causal_bias = torch.zeros(tgt_len, src_len, device=q.device, dtype=q.dtype)
                causal_bias = causal_bias.masked_fill(causal_mask, -inf)
                causal_bias = causal_bias.reshape((1,) * (q.dim() - 2) + causal_bias.shape)
                attn_bias = causal_bias if attn_bias is None else attn_bias + causal_bias
            if bias_cache is not None and cached is None:
                bias_cache[bias_key] = (attn_bias, refs)

            o = _attention(
                q=q,
                k=k,
                v=v,
                attn_bias=attn_bias,
                use_efficient_implementation=self.use_efficient_implementation,
                inplace_safe=inplace_safe,
                first_frame_weight=self.first_frame_weight,
            )  # [*, H, Q, C_hidden]
        o = o.transpose(-2, -3)  # o: [*, Q, H, C_hidden]
        if seq_first:
            o = o.transpose(0, -3)  # [Q, ..., X, H, C_hidden], matching q_x
        o = self._wrap_up(o, q_x)  # q_x: [*, Q, c_q]

        return o


def gather_pair_embedding_in_dense_trunk(
    x: torch.Tensor, idx_q: torch.Tensor, idx_k: torch.Tensor
) -> torch.Tensor:
    """
    Selectively gather elements from a tensor using two sets of indices.

    Args:
        x: [..., N_token, N_token, d]
        idx_q: [N_b, N_q]
        idx_k: [N_b, N_k]

    Return:
        y: [..., N_b, N_q, N_k, d]
            where y[..., b, i, j, :] = x[..., idx_q[b, i], idx_k[b, j], :]
    """
    idx_q = idx_q.long()
    idx_k = idx_k.long()
    if idx_q.dim() == 3:
        # Per-sample indices [B, N_b, N_q] into x [B, N_token, N_token, d]
        b = torch.arange(idx_q.shape[0], device=idx_q.device)[:, None, None, None]
        return x[b, idx_q[..., :, None], idx_k[..., None, :]]

    # Get the shape parameters
    N_b, N_q = idx_q.shape
    N_k = idx_k.shape[1]

    # Expand idx_q and idx_k to match the shape required for advanced indexing
    idx_q_expanded = idx_q.unsqueeze(-1).expand(-1, -1, N_k)
    idx_k_expanded = idx_k.unsqueeze(1).expand(-1, N_q, -1)

    # Use advanced indexing to gather the desired elements
    y = x[..., idx_q_expanded, idx_k_expanded, :]

    return y


def broadcast_token_to_local_atom_pair(
    z_token: torch.Tensor,
    atom_to_token_idx: torch.Tensor,
    n_queries: int,
    n_keys: int,
    compute_mask: bool = True,
) -> torch.Tensor:
    """Broadcast token pair embedding to atom pair embedding

    Args:
        z_token (torch.Tensor): token pair embedding
            [..., N_token, N_token, d]
        atom_to_token_idx (torch.Tensor): map atom idx to token idx
            [N_atom]

    Returns:
        z_gathered_blocked (torch.Tensor): atom pair embedding, with local blocked shape
            [..., n_trunks, n_queries, n_keys, d]
        pad_mask (torch.Tensor):
            [n_trunks, n_queries, n_keys]
        q_pad_length (int)
    """

    # [N_atom] -> [n_trunks, n_queries] and [n_trunks, n_keys]
    atom_to_token_idx_q, atom_to_token_idx_k, pad_info = rearrange_qk_to_dense_trunk(
        atom_to_token_idx,
        atom_to_token_idx,
        dim_q=-1,
        dim_k=-1,
        n_queries=n_queries,
        n_keys=n_keys,
        compute_mask=compute_mask,
    )

    z_gathered_blocked = gather_pair_embedding_in_dense_trunk(
        z_token, idx_q=atom_to_token_idx_q, idx_k=atom_to_token_idx_k
    )

    return z_gathered_blocked, pad_info


# from: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/drop.py
def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
    scale_by_keep: bool = True,
) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob,3):0.3f}"
