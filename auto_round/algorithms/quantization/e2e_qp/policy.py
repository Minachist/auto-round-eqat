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
"""What an E2E-QP run trains with: the lr of the scales per bit width, the AdamW eps and the kept step.

Every choice comes back with its source, so a run can record why it used each number. Nothing here reads a
weight or imports torch: a trainer resolves the plan from its arguments and the checkpoint's config (the bit widths
present) and stops before loading anything when a bit width has no lr.

The lr of a bit width, first match wins:

1. an explicit per-bit lr (--lr_bits BITS:LR);
2. with lr="auto": the measured table E2E_LR_BY_BITS; a width outside it takes the trainer's recipe for that width
   (recipe_lr_bits, e.g. Qwen4's W8 head 1e-5), and with no recipe entry the plan raises;
3. with the per-bit lrs omitted (lr_bits=None): the trainer's recipe for that width;
4. the single lr given (lr, a number), else the trainer's default (default_lr).

A trainer may bring a recipe of its own (rule 3): the dense trainer has none, so every width takes --lr or its
default; the Qwen4-MoE trainer has one, and an explicit --lr_bits replaces the whole recipe.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: lr="auto" of E2E-QP with the "log" scale: the AdamW learning rate of the log-scales of a bit width's linears.
#: One geometric table, x3.40 per bit, anchored at the Qwen3.5-4B W3 vertex. Measured with self-generated chat
#: calibration (2048 conversations, 8 per update, 1020 updates, cosine to lr/20, AdamW eps 1e-8, last step kept, KL to
#: the BF16 teacher over every position), as 3-point vertices of W3 sym g128 (0.8B, 4B, 27B), W4 sym g128 (4B, 27B),
#: W6 sym g128 (4B) and W2 asym g128 (4B), and 2-point checks of W5 sym g128 (4B) and W4 sym g128 (9B). Against each
#: measured vertex the table loses at most 0.78% of the KL (0.8B W3), at most 0.38% on the six curves predicted before
#: they were run. 254 and 1020 updates ranked the W3 lrs the same, so the table does not depend on the update count.
#: On Qwen4-35B-A3B (MoE, W4/W5/W6 g64 sym, 912 updates of 9 rows, eps 1e-7, KL on the response positions) the
#: table's W4-W6 entries scored the same as hand-tuned lrs (KL ratio 1.005 [0.996, 1.013] over 987 rows).
E2E_LR_BY_BITS = {2: 2.56e-3, 3: 7.52e-4, 4: 2.21e-4, 5: 6.51e-5, 6: 1.92e-5}
#: The formats (bits, sym, group_size) the table was measured on. Another format of a listed bit width takes that
#: width's entry and is reported as not measured.
E2E_LR_MEASURED = frozenset({(2, False, 128), (3, True, 128), (4, True, 128), (5, True, 128), (6, True, 128)})
#: The kept step when the run does not say: the last one. The held-out rows of a run often overlap what stage 1
#: trained on, which makes "best" fall back to step 0 although the model improved.
E2E_SELECT_DEFAULT = "last"


def e2e_auto_lr(
    bits: int, sym: bool | None = None, group_size: int | None = None, mode: str = "log"
) -> tuple[float, bool]:
    """(lr, measured) of lr="auto" for the scales of a quantized linear of that format.

    The lr comes from E2E_LR_BY_BITS by bits alone; measured says whether the format is one of E2E_LR_MEASURED.
    A bit width outside the table, or a scale parameterization other than "log", raises ValueError: give the lr for
    it instead.
    """
    if mode != "log":
        raise ValueError(f"lr='auto' is measured for the 'log' scale only, not {mode!r}: give the lr")
    if bits is None or int(bits) not in E2E_LR_BY_BITS:
        raise ValueError(
            f"lr='auto' has no measured lr for W{bits} (the table covers "
            f"W{min(E2E_LR_BY_BITS)}..W{max(E2E_LR_BY_BITS)}): give the lr for that bit width"
        )
    key = (int(bits), None if sym is None else bool(sym), None if group_size is None else int(group_size))
    return E2E_LR_BY_BITS[key[0]], key in E2E_LR_MEASURED


def parse_lr_bits(text: str | None) -> dict[int, float] | None:
    """ "BITS:LR[,BITS:LR...]" -> {bits: lr}. None stays None (omitted); "" is an explicit empty mapping."""
    if text is None:
        return None
    out: dict[int, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        b, sep, v = item.partition(":")
        if not sep:
            raise ValueError(f"--lr_bits item {item!r}: expected BITS:LR")
        b, v = int(b), float(v)
        if b in out:
            raise ValueError(f"--lr_bits gives W{b} twice")
        if not v > 0:
            raise ValueError(f"--lr_bits W{b}: the lr must be positive, got {v}")
        out[b] = v
    return out


@dataclass(frozen=True)
class LrChoice:
    """The lr of one bit width and where it came from."""

    lr: float
    source: str
    #: lr="auto" from the table: whether every format of this width present was measured
    measured: bool | None = None

    def as_dict(self) -> dict:
        d = {"lr": self.lr, "source": self.source}
        if self.measured is not None:
            d["measured"] = self.measured
        return d


def _formats(formats) -> list[tuple[int, int | None, bool | None]]:
    """Sorted unique (bits, group_size, sym); a bare int is a bit width of unknown format."""
    out = set()
    for f in formats:
        if isinstance(f, int) and not isinstance(f, bool):
            out.add((int(f), None, None))
        else:
            b, gs, sym = f
            out.add((int(b), None if gs is None else int(gs), None if sym is None else bool(sym)))
    return sorted(out, key=lambda t: (t[0], -1 if t[1] is None else t[1], -1 if t[2] is None else int(t[2])))


def resolve_lr(
    formats: Iterable,
    *,
    lr: float | str | None,
    lr_bits: Mapping[int, float] | None,
    default_lr: float,
    recipe_lr_bits: Mapping[int, float] | None = None,
    mode: str = "log",
) -> dict[int, LrChoice]:
    """The lr of every bit width in formats ((bits, group_size, sym) tuples or bare bit widths).

    lr is a number, "auto" or None (omitted); lr_bits the explicit per-bit lrs or None (omitted); default_lr and
    recipe_lr_bits are the trainer's defaults. Raises ValueError for a width with no lr under lr="auto" (before the
    caller reads any weight). The order of the rules is in the module docstring.
    """
    if isinstance(lr, str):
        if lr.strip().lower() != "auto":
            raise ValueError(f"lr must be a number or 'auto', got {lr!r}")
        lr = "auto"
    if lr == "auto" and mode != "log":
        raise ValueError(f"lr='auto' is measured for the 'log' scale only, not {mode!r}: give the lr")
    by_bits: dict[int, list] = {}
    for f in _formats(formats):
        by_bits.setdefault(f[0], []).append(f)
    plan: dict[int, LrChoice] = {}
    missing = []
    for b, fs in sorted(by_bits.items()):
        if lr_bits and b in lr_bits:
            plan[b] = LrChoice(float(lr_bits[b]), "--lr_bits")
        elif lr == "auto":
            if b in E2E_LR_BY_BITS:
                measured = all(e2e_auto_lr(b, sym, gs, mode)[1] for _, gs, sym in fs)
                plan[b] = LrChoice(E2E_LR_BY_BITS[b], "auto: table", measured)
            elif recipe_lr_bits and b in recipe_lr_bits:
                plan[b] = LrChoice(float(recipe_lr_bits[b]), "auto: recipe (outside the table)")
            else:
                missing.append(b)
        elif lr_bits is None and recipe_lr_bits and b in recipe_lr_bits:
            plan[b] = LrChoice(float(recipe_lr_bits[b]), "recipe")
        elif lr is not None:
            plan[b] = LrChoice(float(lr), "--lr")
        else:
            plan[b] = LrChoice(float(default_lr), "default")
    if missing:
        raise ValueError(
            f"lr='auto' has no lr for {', '.join(f'W{b}' for b in missing)} (the table covers "
            f"W{min(E2E_LR_BY_BITS)}..W{max(E2E_LR_BY_BITS)} and the recipe has no entry): give it with --lr_bits "
            + ",".join(f"{b}:LR" for b in missing)
        )
    return plan


def lr_groups(pairs: Iterable[tuple[Any, float]]) -> list[tuple[float, list]]:
    """AdamW parameter groups from (param, lr) pairs: one group per lr, in ascending lr, the params of a group in the
    order given."""
    by_lr: dict[float, list] = {}
    for p, lr in pairs:
        by_lr.setdefault(lr, []).append(p)
    return sorted(by_lr.items(), key=lambda kv: kv[0])


def resolve_eps(eps: float | None, default: float) -> tuple[float, str]:
    """(eps, source) of AdamW: the value given, else the trainer's default (eps is not measured per bit width)."""
    if eps is not None:
        if not eps > 0:
            raise ValueError(f"AdamW eps must be positive, got {eps}")
        return float(eps), "--adam_eps"
    return float(default), "default"


def resolve_select(select: str | None, default: str = E2E_SELECT_DEFAULT) -> tuple[str, str]:
    """(select, source): which step's scales are kept, "last" or "best" (the lowest held-out KL)."""
    if select is not None:
        if select not in ("last", "best"):
            raise ValueError(f"select must be 'last' or 'best', got {select!r}")
        return select, "--select"
    return default, "default"


def describe_plan(plan: Mapping[int, LrChoice]) -> str:
    """One line for a log, e.g. "W4 0.000221 (auto: table, format not measured), W8 1e-05 (auto: recipe ...)"."""
    parts = []
    for b, c in sorted(plan.items()):
        note = c.source + ("" if c.measured is None else (", measured" if c.measured else ", format not measured"))
        parts.append(f"W{b} {c.lr:.3g} ({note})")
    return ", ".join(parts)
