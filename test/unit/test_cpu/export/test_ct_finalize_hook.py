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
"""quantize_and_save(..., format="llm_compressor", ct_finalize={...}) finishes the written checkpoint.

The step runs for the format being written (the output format), not for save_quantized's `format` argument, which is
None when it is called from quantize_and_save.
"""

import json
import os

import pytest

from auto_round import AutoRound

from ...envs import is_compressed_tensors_available

pytestmark = pytest.mark.skipif(not is_compressed_tensors_available(), reason="test requires compressed-tensors")


@pytest.fixture
def finalize_calls(monkeypatch):
    """Record every finalize_checkpoint call and run the real step on the CPU."""
    import auto_round.export.formats.compressed_tensors.finalize as finalize

    calls = []
    real = finalize.finalize_checkpoint

    def spy(model_dir, source_dir=None, device=None, **cfg):
        calls.append((model_dir, dict(cfg)))
        return real(model_dir, source_dir=source_dir, device="cpu", **cfg)

    monkeypatch.setattr(finalize, "finalize_checkpoint", spy)
    return calls


def _rtn(model_path):
    # the regular flow (model-free RTN writes the checkpoint without save_quantized)
    return AutoRound(
        model_path, scheme="W4A16", iters=0, disable_opt_rtn=True, disable_model_free=True, nsamples=1, seqlen=8
    )


def test_ct_finalize_runs_for_llm_compressor(tiny_opt_model_path, tmp_path, finalize_calls):
    _, folder = _rtn(tiny_opt_model_path).quantize_and_save(
        str(tmp_path), format="llm_compressor", ct_finalize={"config_groups": True}
    )
    assert [c[0] for c in finalize_calls] == [folder]
    with open(os.path.join(folder, "config.json")) as fh:
        qcfg = json.load(fh)["quantization_config"]
    # rebuilt from the tensors actually written: every group names its layers, none is the bare "Linear" class
    targets = [t for group in qcfg["config_groups"].values() for t in group["targets"]]
    assert targets and "Linear" not in targets


def test_ct_finalize_not_run_without_request(tiny_opt_model_path, tmp_path, finalize_calls):
    _rtn(tiny_opt_model_path).quantize_and_save(str(tmp_path), format="llm_compressor")
    assert finalize_calls == []


def test_ct_finalize_not_run_for_other_formats(tiny_opt_model_path, tmp_path, finalize_calls):
    _rtn(tiny_opt_model_path).quantize_and_save(str(tmp_path), format="auto_round", ct_finalize={"config_groups": True})
    assert finalize_calls == []
