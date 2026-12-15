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
"""E2E-QP (EfficientQAT stage 2) parts that do not depend on how a trainer runs.

* policy: the AdamW lr of the scales per bit width (lr="auto" is the measured table), the AdamW eps and the kept step,
  each resolved from the trainer's arguments together with its source, before any weight is read.
* record: atomic JSON writes and the partial directory a checkpoint is filled in before it is renamed into place.

How a run holds its student and teacher (and so how much memory it takes) is the user's choice, given as arguments
(E2EQPConfig); nothing here estimates or picks it. The dense trainer is this package's dense module
(``auto_round refine``, ``refine_and_save``); auto_round.algorithms.quantization.block_ap.e2e holds the quantized
linear, the KL and the students.
"""

from auto_round.algorithms.quantization.e2e_qp.policy import (
    E2E_LR_BY_BITS,
    E2E_LR_MEASURED,
    E2E_SELECT_DEFAULT,
    LrChoice,
    describe_plan,
    e2e_auto_lr,
    lr_groups,
    parse_lr_bits,
    resolve_eps,
    resolve_lr,
    resolve_select,
)
from auto_round.algorithms.quantization.e2e_qp.record import partial_dir, publish, write_json_atomic

__all__ = [
    "E2E_LR_BY_BITS",
    "E2E_LR_MEASURED",
    "E2E_SELECT_DEFAULT",
    "LrChoice",
    "describe_plan",
    "e2e_auto_lr",
    "lr_groups",
    "parse_lr_bits",
    "partial_dir",
    "publish",
    "resolve_eps",
    "resolve_lr",
    "resolve_select",
    "write_json_atomic",
]
