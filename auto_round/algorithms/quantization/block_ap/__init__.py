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
"""Block-AP: block-wise training of all parameters (EfficientQAT, arXiv:2407.11062).

Block by block, the full-precision weights of the quantized linears, their
per-group scale and zero point, and (optionally) the block's remaining
full-precision weights such as norms are trained jointly with AdamW against the
MSE between the quantized block's output and the full-precision block's output.
The rounding uses a straight-through estimator. This is the first of
EfficientQAT's two stages; the second (E2E-QP) is :mod:`auto_round.algorithms.quantization.e2e_qp`
(``auto_round refine``).
"""

from auto_round.algorithms.quantization.block_ap.config import BlockAPConfig

__all__ = ["BlockAPConfig"]
