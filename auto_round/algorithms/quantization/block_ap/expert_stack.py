# Copyright (c) 2026 Minachist
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Expert stacks: the trained tensors of many same-shaped experts in one allocation (Block-AP expert parallel).

A rank of a large MoE owns ~170 experts with 2 or 3 projections each. Fake quantization, its backward and AdamW
are cheap on the GPU for one expert but cost several kernel launches each, and the launches, not the GPU, set the
speed of the step. A stack concatenates the experts' tensors along the output dimension, so one launch covers up to
:data:`STACK_SIZE` experts. The fake quantization works on rows, so the values are the same bits.

Every expert keeps its own :class:`WrapperLinearBlockAP`, whose tensors become views into the stack: the forward
pass, the export and the end-of-block report read them as before. The optimizer sees the stack's tensors. An expert
that got no row in a step is left out of that step's update, moments and step count included, as a parameter
without a gradient is.
"""

from __future__ import annotations

import torch

from auto_round.algorithms.quantization.block_ap.wrapper import WrapperLinearBlockAP

#: Experts per stack. Not all in one: a stack is one allocation (4 bytes x its weights) on an almost full GPU.
STACK_SIZE = 32


class ExpertStack(WrapperLinearBlockAP):
    """The trained tensors of ``members`` (wrappers of one shape and format), concatenated along the outputs."""

    def __init__(self, members: list[WrapperLinearBlockAP]) -> None:  # pylint: disable=super-init-not-called
        torch.nn.Module.__init__(self)
        first = members[0]
        self._members = list(members)
        self.param_mode, self.bits, self.sym = first.param_mode, first.bits, first.sym
        self.group_size, self.in_features = first.group_size, first.in_features
        self.rows = first.out_features  # output rows of one expert
        self.out_features = self.rows * len(members)
        self.qmax, self.half_range = first.qmax, first.half_range
        self.scale_dtype, self.device, self.output_device = first.scale_dtype, first.device, first.output_device
        self.fused, self._cached, self._wq, self._gbuf = first.fused, False, None, None
        self._accum_fresh, self._grad_ready_hook, self._pending_bwd, self._released = True, None, 0, None

        self.params = {}
        for name in ("s0", "scale_sign"):
            if getattr(first, name, None) is not None:
                self.register_buffer(name, self._merge(name), persistent=False)
        for name in first.params:
            param = torch.nn.Parameter(self._merge(name))
            param.bap_members = len(members)
            param.bap_live = None  # which members the last backward_qdq gave a gradient (None: all of them)
            setattr(self, name, param)
            self.params[name] = param
        if first.zero_point is None:
            self.zero_point = None

    @torch.no_grad()
    def _merge(self, name: str) -> torch.Tensor:
        parts = [getattr(m, name) for m in self._members]
        rows = parts[0].shape[0]
        merged = torch.empty((rows * len(parts),) + tuple(parts[0].shape[1:]), dtype=parts[0].dtype, device=parts[0].device)
        for k, part in enumerate(parts):
            view = merged[k * rows : (k + 1) * rows]
            view.copy_(part)
            part.data = view
        return merged

    def enable_cache(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().enable_cache(dtype)
        for k, m in enumerate(self._members):
            rows = slice(k * self.rows, (k + 1) * self.rows)
            m._wq, m._gbuf = self._wq[rows], self._gbuf[rows]
            m._cached = m._accum_fresh = True

    def disable_cache(self) -> None:
        super().disable_cache()
        for m in self._members:
            m.disable_cache()

    def begin_step(self) -> None:
        super().begin_step()
        for m in self._members:
            m.begin_step()

    def backward_qdq(self) -> None:
        live = [not m._accum_fresh for m in self._members]
        self._accum_fresh = not any(live)
        if self._accum_fresh:
            return
        for m, on in zip(self._members, live):
            if not on:
                m._gbuf.zero_()  # last step's gradient: it must not count in the gradient norm
        super().backward_qdq()
        for param in self.params.values():
            param.bap_live = None if all(live) else live

    def forward(self, x):
        raise RuntimeError("an ExpertStack holds the experts' tensors; the experts run through their own wrappers")

    def extra_repr(self) -> str:
        return f"{len(self._members)} experts, " + super().extra_repr()


def stack_wrappers(wrappers: list[WrapperLinearBlockAP], size: int = STACK_SIZE) -> list[ExpertStack]:
    """Stacks of at most ``size`` wrappers of the same shape and format, in the order of ``wrappers``."""
    kinds: dict = {}
    for w in wrappers:
        key = (w.out_features, w.in_features, w.bits, w.sym, w.group_size, w.param_mode, w.scale_dtype, str(w.device))
        kinds.setdefault(key, []).append(w)
    return [ExpertStack(ws[i : i + size]) for ws in kinds.values() for i in range(0, len(ws), size)]
