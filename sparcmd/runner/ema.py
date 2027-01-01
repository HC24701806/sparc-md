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
from typing import List, Optional

import torch


class EMAWrapper(object):
    """
    A wrapper class for exponential moving average of model weights.

    Args:
        model (torch.nn.Module): The PyTorch model to apply EMA to.
        decay (float): The decay rate for exponential moving average.
        mutable_param_keywords (Optional[List[str]]): List of keywords to identify parameters
            that should be updated by EMA. If None, all parameters are updated.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.999,
        mutable_param_keywords: Optional[List[str]] = None,
    ):
        self.model = model
        self.decay = decay
        if mutable_param_keywords is not None:
            self.mutable_param_keywords = [
                s.strip() for s in mutable_param_keywords if s.strip()
            ]
        else:
            self.mutable_param_keywords = None
        self.shadow = {}
        self.backup = {}
        self._applied = False
        self._copy_done = None

    # max bytes of shadows staged on the device at once during update()
    _BUCKET_BYTES = 256 * 2**20

    def register(self) -> None:
        """
        Register the model's parameters and create initial shadow copies in pinned CPU memory.
        """
        self.synchronize()
        for name, param in self.model.named_parameters():
            shadow = param.data.to("cpu", copy=True)
            self.shadow[name] = shadow.pin_memory() if param.data.is_cuda else shadow
        self._copy_done = None

    def synchronize(self) -> None:
        """Wait for pending device-to-host shadow copies; call before reading shadows on the CPU."""
        event = getattr(self, "_copy_done", None)
        if event is not None:
            event.synchronize()
            self._copy_done = None

    def update(self) -> None:
        """
        Update the shadow copies of the parameters using the current model weights and decay rate.

        The shadows stay in pinned CPU memory; ~_BUCKET_BYTES of them at a time are copied to
        the device asynchronously, updated with one fused lerp (the same fp32 lerp as before),
        and copied back asynchronously. All copies are ordered on the current stream, so later
        device-side reads (apply_shadow) see the update; CPU-side reads must call synchronize().
        """
        bucket = []
        bucket_bytes = 0
        for name, param in self.model.named_parameters():
            if self.mutable_param_keywords and not any(
                [keyword in name for keyword in self.mutable_param_keywords]
            ):
                continue
            assert name in self.shadow
            bucket.append((self.shadow[name], param.data))
            bucket_bytes += param.data.numel() * param.data.element_size()
            if bucket_bytes >= self._BUCKET_BYTES:
                self._update_bucket(bucket)
                bucket, bucket_bytes = [], 0
        if bucket:
            self._update_bucket(bucket)
        if torch.cuda.is_available():
            self._copy_done = torch.cuda.Event()
            self._copy_done.record()

    def _update_bucket(self, bucket) -> None:
        params = [p for _, p in bucket]
        staged = [s.to(p.device, non_blocking=True) for s, p in bucket]
        torch._foreach_lerp_(staged, params, 1.0 - self.decay)
        for (shadow, _), new in zip(bucket, staged):
            shadow.copy_(new, non_blocking=True)

    def apply_shadow(self) -> None:
        """
        Apply the shadow copies (EMA weights) to the model, backing up current weights.
        """
        assert not self._applied, "apply_shadow() is not re-entrant"
        for name, param in self.model.named_parameters():
            assert name in self.shadow
            self.backup[name] = param.data
            # stream-ordered after any pending update() copies
            param.data = self.shadow[name].to(param.device, non_blocking=True)
        self._applied = True

    def restore(self) -> None:
        """
        Restore the original model weights from the backup.
        """
        for name, param in self.model.named_parameters():
            assert name in self.backup
            param.data = self.backup[name]
        self.backup = {}
        self._applied = False

    @contextlib.contextmanager
    def swapped(self):
        """
        Run a block with EMA weights installed, restoring the live weights afterwards.

        Re-entrant: a nested use inside an outer swap is a no-op, so a train-mode forward
        invoked from an already-EMA-swapped eval path does not corrupt the live weights.
        """
        if self._applied:
            yield
            return
        self.apply_shadow()
        try:
            yield
        finally:
            self.restore()
