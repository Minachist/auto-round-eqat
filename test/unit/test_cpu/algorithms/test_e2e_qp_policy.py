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
"""E2E-QP policy (lr per bit width, eps, kept step, with sources) and the checkpoint record."""

import json
import os

import pytest

from auto_round.algorithms.quantization.e2e_qp import policy as P
from auto_round.algorithms.quantization.e2e_qp import record as R

QWEN4_RECIPE = {5: 6e-5, 4: 1e-4, 6: 3e-5, 8: 1e-5}  # e2e_qp.qwen4_moe.RECIPE_LR_BITS
QWEN4_FORMATS = [(4, 64, True), (5, 64, True), (6, 64, True), (8, 128, True)]


def test_parse_lr_bits():
    assert P.parse_lr_bits(None) is None
    assert P.parse_lr_bits("") == {}
    assert P.parse_lr_bits("5:6e-5,4:1e-4, 6:3e-5,8:1e-5") == QWEN4_RECIPE
    for bad in ("4", "4:1e-4,4:2e-4", "4:0", "x:1e-4"):
        with pytest.raises(ValueError):
            P.parse_lr_bits(bad)


def test_dense_omitted_takes_the_default():
    # no recipe: every width takes --lr, else the trainer's default
    plan = P.resolve_lr([(3, 128, True), (4, 128, True)], lr=None, lr_bits=None, default_lr=2e-3)
    assert {b: (c.lr, c.source) for b, c in plan.items()} == {3: (2e-3, "default"), 4: (2e-3, "default")}
    plan = P.resolve_lr([(4, 128, True)], lr=3e-4, lr_bits=None, default_lr=2e-3)
    assert plan[4].lr == 3e-4 and plan[4].source == "--lr"
    plan = P.resolve_lr([(3, 128, True), (4, 128, True)], lr=None, lr_bits={4: 1e-4}, default_lr=2e-3)
    assert (plan[3].lr, plan[3].source, plan[4].lr, plan[4].source) == (2e-3, "default", 1e-4, "--lr_bits")


def test_dense_auto_is_the_table():
    plan = P.resolve_lr([(4, 128, True), (3, 128, True)], lr="auto", lr_bits=None, default_lr=2e-3)
    assert plan[3] == P.LrChoice(7.52e-4, "auto: table", True)
    assert plan[4] == P.LrChoice(2.21e-4, "auto: table", True)
    plan = P.resolve_lr([(4, 64, True), (4, 128, True)], lr="AUTO", lr_bits=None, default_lr=2e-3)
    assert plan[4].lr == 2.21e-4 and plan[4].measured is False  # one format of W4 was not measured
    # outside the table with no recipe: stops and names the width
    with pytest.raises(ValueError, match="W8"):
        P.resolve_lr([(4, 128, True), (8, 128, True)], lr="auto", lr_bits=None, default_lr=2e-3)
    plan = P.resolve_lr([(4, 128, True), (8, 128, True)], lr="auto", lr_bits={8: 1e-5}, default_lr=2e-3)
    assert plan[8] == P.LrChoice(1e-5, "--lr_bits")
    with pytest.raises(ValueError, match="log"):
        P.resolve_lr([(4, 128, True)], lr="auto", lr_bits=None, default_lr=1e-5, mode="abs")
    with pytest.raises(ValueError):
        P.resolve_lr([(4, 128, True)], lr="fast", lr_bits=None, default_lr=2e-3)


def test_qwen4_omitted_takes_the_recipe():
    # no lr given: the recipe's widths take the recipe, the other widths the default
    plan = P.resolve_lr(
        QWEN4_FORMATS + [(3, 64, True)], lr=None, lr_bits=None, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE
    )
    assert {b: c.lr for b, c in plan.items()} == {3: 1e-4, **QWEN4_RECIPE}
    assert {c.source for b, c in plan.items() if b != 3} == {"recipe"} and plan[3].source == "default"
    # an explicit --lr_bits replaces the whole recipe; the other widths take the default
    plan = P.resolve_lr(QWEN4_FORMATS, lr=None, lr_bits={4: 2e-4}, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    assert {b: c.lr for b, c in plan.items()} == {4: 2e-4, 5: 1e-4, 6: 1e-4, 8: 1e-4}
    # --lr alone keeps the recipe for its widths
    plan = P.resolve_lr(QWEN4_FORMATS, lr=5e-5, lr_bits=None, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    assert {b: c.lr for b, c in plan.items()} == QWEN4_RECIPE


def test_qwen4_auto_table_then_recipe_for_w8():
    plan = P.resolve_lr(QWEN4_FORMATS, lr="auto", lr_bits=None, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    assert {b: c.lr for b, c in plan.items()} == {4: 2.21e-4, 5: 6.51e-5, 6: 1.92e-5, 8: 1e-5}
    assert plan[8].source == "auto: recipe (outside the table)"
    assert all(plan[b].source == "auto: table" and plan[b].measured is False for b in (4, 5, 6))  # g64
    # the same four lrs given by hand make the same plan
    hand = P.resolve_lr(
        QWEN4_FORMATS,
        lr=None,
        lr_bits=P.parse_lr_bits("4:2.21e-4,5:6.51e-5,6:1.92e-5,8:1e-5"),
        default_lr=1e-4,
        recipe_lr_bits=QWEN4_RECIPE,
    )
    assert {b: c.lr for b, c in hand.items()} == {b: c.lr for b, c in plan.items()}
    # an explicit width wins over the table
    plan = P.resolve_lr(QWEN4_FORMATS, lr="auto", lr_bits={5: 5e-5}, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    assert plan[5] == P.LrChoice(5e-5, "--lr_bits") and plan[4].lr == 2.21e-4


def test_bare_bit_widths():
    plan = P.resolve_lr([4, 5, 5, 8], lr="auto", lr_bits=None, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    assert sorted(plan) == [4, 5, 8] and plan[4].measured is False


def test_groups_order():
    # ascending lr, params in the order given
    pairs = [("a", 3e-4), ("b", 1e-4), ("c", 3e-4), ("d", 2e-3), ("e", 1e-4)]
    assert P.lr_groups(pairs) == [(1e-4, ["b", "e"]), (3e-4, ["a", "c"]), (2e-3, ["d"])]
    by_lr = {}
    for p, lr in pairs:
        by_lr.setdefault(lr, []).append(p)
    assert P.lr_groups(pairs) == sorted(by_lr.items())


def test_eps_and_select_sources():
    assert P.resolve_eps(None, 1e-8) == (1e-8, "default")
    assert P.resolve_eps(1e-7, 1e-8) == (1e-7, "--adam_eps")
    with pytest.raises(ValueError):
        P.resolve_eps(0.0, 1e-8)
    assert P.resolve_select(None) == ("last", "default")
    assert P.resolve_select("best") == ("best", "--select")
    with pytest.raises(ValueError):
        P.resolve_select("first")


def test_describe_plan():
    plan = P.resolve_lr(QWEN4_FORMATS, lr="auto", lr_bits=None, default_lr=1e-4, recipe_lr_bits=QWEN4_RECIPE)
    line = P.describe_plan(plan)
    assert line.startswith("W4 0.000221 (auto: table, format not measured)") and "W8 1e-05 (auto: recipe" in line


def test_checkpoint_is_published_whole(tmp_path):
    dst = tmp_path / "ckpt"
    part = R.partial_dir(str(dst))
    assert os.path.dirname(part) == str(tmp_path) and os.path.basename(part).startswith(".ckpt.partial-")
    os.makedirs(part)
    R.write_json_atomic(os.path.join(part, "result.json"), {"kind": "test"})
    assert not [f for f in os.listdir(part) if ".tmp-" in f]
    R.publish(part, str(dst))
    assert json.loads((dst / "result.json").read_text())["kind"] == "test"
    os.makedirs(part)
    with pytest.raises(FileExistsError):
        R.publish(part, str(dst))
