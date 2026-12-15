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
"""E2E-QP (EfficientQAT stage 2) building blocks: fixed integers, trained scales, KL to a teacher.

* :class:`E2EQuantLinear` holds a quantized linear's integers packed at their bit width
  (:func:`kernels.pack_codes`) and trains only the per-group scale (``log`` or ``abs``).
  The dequantized weight is rebuilt by a fused kernel in the forward and again in the
  backward instead of being saved, so a layer's activations are all that is kept.
* :func:`replace_ct_linears` swaps the pack-quantized linears of a compressed-tensors
  checkpoint into a model (the other tensors of the checkpoint are copied as well). Each linear
  takes the bit width, group size and symmetry of its config group (:func:`ct_layer_args`), so a
  mixed checkpoint (one group per scheme) loads as well as a uniform one.
* :class:`ChunkedKL` is the mean KL(teacher || student) over positions from the final
  hidden states and the head weight. Its forward computes, chunk by chunk, both
  distributions from fp32-output GEMMs, the KL and the gradient for the student's hidden
  states; logits are neither kept nor recomputed.
* :func:`rotating_shares` splits a global batch over data-parallel ranks.

The lr of the scales (``lr="auto"``, the measured table by bit width) is in
:mod:`auto_round.algorithms.quantization.e2e_qp.policy`.
"""

from __future__ import annotations

import glob
import json
import os

import torch
import torch.nn.functional as F

from auto_round.algorithms.quantization.block_ap import kernels

CT_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape", ".weight_g_idx")


class E2EQuantLinear(torch.nn.Module):
    """A quantized linear whose integers are fixed and whose per-group scale trains."""

    def __init__(self, codes, zoff, scale, group_size, bits, bias=None, mode="log"):
        super().__init__()
        if mode == "log" and not bool((scale != 0).all()):
            raise ValueError("log scale parameterization needs non-zero scales")
        self.out_features, self.in_features = codes.shape
        self.group_size, self.bits, self.mode = int(group_size), int(bits), mode
        self.cbits = kernels.container_bits(self.bits)
        self.register_buffer("packed", kernels.pack_codes(codes, self.cbits))
        # the per-group offset is an integer below 256 for every bit width here: one byte instead of four
        z = zoff.float()
        exact = bool((z == z.round()).all()) and float(z.min()) >= 0 and float(z.max()) <= 255
        self.register_buffer("zoff", (z.to(torch.uint8) if exact else z).contiguous())
        self.scale_dtype = scale.dtype
        s = scale.float().contiguous()
        # AutoRound's symmetric scales carry the sign (about half of them are negative): "log" learns log|s|
        # and keeps the sign fixed
        signed = mode == "log" and bool((s < 0).any())
        self.register_buffer("sign", torch.where(s < 0, -1, 1).to(torch.int8) if signed else None)
        # log|s| taken in fp64 and rounded once to fp32: the same bits on the CPU and on the GPU (fp32 log differs
        # between the two in the last bit for about 3% of the fp16 values; the student is built on the CPU by
        # build_student_fast and on the GPU by build_student_from_ct)
        self.theta = torch.nn.Parameter(s.abs().double().log().float() if mode == "log" else s.clone())
        self.scale_init = s.detach().to("cpu", copy=True)  # for the end-of-run statistics only (kept off the GPU)
        self.bias = None if bias is None else torch.nn.Parameter(bias.detach().clone(), requires_grad=False)

    def scale(self) -> torch.Tensor:
        if self.mode != "log":
            return self.theta
        s = self.theta.exp()
        return s if self.sign is None else s * self.sign

    def export_scale(self) -> torch.Tensor:
        return self.scale().detach().to(self.scale_dtype)

    def forward(self, x):
        y = kernels.DequantLinear.apply(x, self.scale(), self)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    @torch.no_grad()
    def to_linear(self, dtype=torch.bfloat16) -> torch.nn.Linear:
        lin = torch.nn.Linear(
            self.in_features, self.out_features, bias=self.bias is not None, device=self.packed.device, dtype=dtype
        )
        s = self.export_scale().float()
        kernels.dq_forward(
            self.packed,
            self.zoff,
            s,
            self.cbits,
            self.group_size,
            self.in_features,
            out_dtype=dtype,
            out=lin.weight.data,
        )
        if self.bias is not None:
            lin.bias.copy_(self.bias)
        return lin

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits} "
            f"(container {self.cbits}), group_size={self.group_size}, mode={self.mode}"
        )


def _set_module(model, name: str, module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def read_ct(ckpt: str) -> tuple[dict, dict]:
    from safetensors import safe_open

    with open(os.path.join(ckpt, "config.json")) as fh:
        cfg = json.load(fh)["quantization_config"]
    tensors = {}
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
    return cfg, tensors


def ct_layer_args(qcfg: dict, names) -> dict:
    """``{name: (bits, group_size, sym)}`` of the quantized linears ``names`` of a compressed-tensors config.

    A uniform checkpoint has one config group that targets the class (``["Linear"]``); AutoRound
    writes a mixed one as one group per scheme whose ``targets`` are the module names (``re:``
    patterns are matched as compressed-tensors does, from the start of the name). An exact name
    wins over a pattern, a pattern over a class target.
    """
    import re

    exact, patterns, by_class = {}, [], {}
    for group in qcfg["config_groups"].values():
        w = group["weights"]
        args = (int(w["num_bits"]), int(w["group_size"]), bool(w["symmetric"]))
        for target in group.get("targets") or []:
            if target.startswith("re:"):
                patterns.append((re.compile(target[3:]), args))
            elif "." in target:
                exact[target] = args
            else:
                by_class[target] = args
    if len(set(by_class.values())) > 1:
        raise ValueError(f"config groups disagree for the class targets {sorted(by_class)}")
    fallback = next(iter(by_class.values()), None)
    out = {}
    for name in names:
        hit = exact.get(name) or next((a for p, a in patterns if p.match(name)), None) or fallback
        if hit is None:
            raise ValueError(f"{name}: no config group targets it")
        out[name] = hit
    return out


def ct_args_summary(args: dict) -> dict:
    """``bits`` / ``group_size`` / ``sym`` of a uniform checkpoint, or "mixed" and the count of each scheme."""
    import collections

    kinds = collections.Counter(args.values())
    if len(kinds) == 1:
        bits, gs, sym = next(iter(kinds))
        return {"bits": bits, "group_size": gs, "sym": sym}
    return {
        "bits": "mixed",
        "group_size": "mixed",
        "sym": "mixed",
        "schemes": {f"W{b}g{g}{'s' if s else 'a'}": n for (b, g, s), n in sorted(kinds.items())},
    }


def replace_ct_linears(model, ckpt: str, mode: str = "log", device=None):
    """Swap the pack-quantized linears of ``ckpt`` (uniform or mixed) into ``model``.

    Returns ``(wrappers, info)``. Every other tensor of the checkpoint that names a model
    parameter (e.g. norms Block-AP trained) is copied into the model.
    """
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    cfg, tensors = read_ct(ckpt)
    params = dict(model.named_parameters())
    names = sorted(k[: -len(".weight_packed")] for k in tensors if k.endswith(".weight_packed"))
    layer_args = ct_layer_args(cfg, names)
    wrappers = {}
    for name in names:
        bits, gs, sym = layer_args[name]
        lin = model.get_submodule(name)
        shape = torch.Size(tensors[name + ".weight_shape"].tolist())
        scale = tensors[name + ".weight_scale"]
        # compressed-tensors unpacks to signed values (stored with the offset 2^(bits-1)), the zero point
        # too; d = q - zp is what the checkpoint means. Codes are kept unsigned: code = q + off.
        q = unpack_from_int32(tensors[name + ".weight_packed"], bits, shape).to(torch.int32)
        off = 2 ** (bits - 1)
        if sym:
            codes, zoff = q + off, torch.full(scale.shape, float(off))
        else:
            zp = unpack_from_int32(
                tensors[name + ".weight_zero_point"], bits, (shape[0], scale.shape[-1]), packed_dim=0
            )
            codes, zoff = q + off, zp.float() + off
        if int(codes.min()) < 0 or int(codes.max()) >= 2**bits:
            raise ValueError(f"{name}: integer codes outside [0, 2^{bits})")
        dev = device if device is not None else codes.device
        w = E2EQuantLinear(codes.to(dev), zoff.to(dev), scale.to(dev), gs, bits, lin.bias, mode)
        wrappers[name] = w
        _set_module(model, name, w)
    copied = 0
    for key, value in tensors.items():
        if key.endswith(CT_SUFFIXES) or key not in params:
            continue
        params[key].data.copy_(value.to(params[key].dtype))
        copied += 1
    return wrappers, {**ct_args_summary(layer_args), "n_quantized": len(names), "n_fp_tensors_from_ckpt": copied}


class ChunkedKL(torch.autograd.Function):
    """Mean over positions of KL(p_teacher || p_student) with ``p = softmax(h @ W.T)``.

    ``h_s``, ``h_t``: [n, H] final hidden states (after the final norm); ``weight``: [V, H] head.
    The logits come from fp32-output GEMMs (bf16 inputs, fp32 accumulation and output) and
    the softmaxes are fp32. The forward also computes ``dKL/dh_s = (q - p) @ W / n``
    (``q = softmax(z_s)``), which the backward scales, so no logits are recomputed.
    """

    @staticmethod
    def forward(ctx, h_s, h_t, weight, chunk):
        n = h_s.shape[0]
        need_grad = ctx.needs_input_grad[0]
        grad = torch.empty_like(h_s) if need_grad else None
        total = torch.zeros((), dtype=torch.float32, device=h_s.device)
        wt = weight.t()
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            ls = torch.mm(h_s[start:stop], wt, out_dtype=torch.float32).log_softmax(-1)
            lt = torch.mm(h_t[start:stop].to(weight.dtype), wt, out_dtype=torch.float32).log_softmax(-1)
            pt = lt.exp()
            total += (pt * (lt - ls)).sum()
            if need_grad:
                g = ls.exp_().sub_(pt).div_(n)  # in place: q - p, scaled for the mean
                grad[start:stop] = (g.to(weight.dtype) @ weight).to(grad.dtype)
            del ls, lt, pt
        ctx.save_for_backward(grad)
        return total / n

    @staticmethod
    def backward(ctx, go):
        (grad,) = ctx.saved_tensors
        return grad * go.to(grad.dtype), None, None, None


# ------------------------------------------------------------------ streamed teacher
class _SharedHostTensors:
    """Named tensors in one file under /dev/shm, mapped by every local rank and page-locked.

    The local rank that ``create``s it copies the tensors in; the others ``attach`` after a
    barrier. The pages are shared (tmpfs), so N ranks hold one copy; registration with CUDA
    makes host-to-device copies out of them asynchronous (a read-only mmap of the safetensors
    files cannot be registered).
    """

    def __init__(self, path: str, index: dict, size: int, register: bool = True):
        import mmap

        self.path, self.index, self.size = path, index, size
        fd = os.open(path, os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.flat = torch.frombuffer(memoryview(self._mm), dtype=torch.uint8)
        self.registered = False
        if register and torch.cuda.is_available():
            err = torch.cuda.cudart().cudaHostRegister(self.flat.data_ptr(), size, 0)
            self.registered = int(err) == 0 if not hasattr(err, "value") else err.value == 0
        self.tensors = {}
        for name, (offset, dtype, shape) in index.items():
            n = 1
            for d in shape:
                n *= d
            dt = getattr(torch, dtype)
            nbytes = n * torch.empty((), dtype=dt).element_size()
            self.tensors[name] = self.flat[offset : offset + nbytes].view(dt).view(shape)

    @staticmethod
    def create(path: str, sources) -> tuple[dict, int]:
        """Lay out and fill the file from ``sources``: an iterable of (name, tensor)."""
        items = list(sources)
        index, offset = {}, 0
        for name, t in items:
            offset = (offset + 255) // 256 * 256
            index[name] = (offset, str(t.dtype).replace("torch.", ""), list(t.shape))
            offset += t.numel() * t.element_size()
        size = (offset + 4095) // 4096 * 4096
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, size)
        finally:
            os.close(fd)
        store = _SharedHostTensors(path, index, size, register=False)
        for name, t in items:
            store.tensors[name].copy_(t)
        del store
        return index, size

    def close(self):
        if self.registered:
            torch.cuda.cudart().cudaHostUnregister(self.flat.data_ptr())
            self.registered = False
        self.tensors = {}
        self.flat = None
        try:
            self._mm.close()
        except BufferError:  # a view is still alive; the mapping goes with the process
            pass


class _HostEmbedding(torch.nn.Module):
    """Token embedding looked up on the host (the table stays in shared memory)."""

    def __init__(self, weight, device):
        super().__init__()
        self.weight_host, self.device = weight, device

    def forward(self, ids):
        rows = F.embedding(ids.cpu(), self.weight_host)
        return rows.to(self.device, non_blocking=False)


class _StreamedLayer(torch.nn.Module):
    def __init__(self, teacher, index, attrs):
        super().__init__()
        self._teacher_ref = [teacher]  # not a submodule
        self.layer_index = index
        for k, v in attrs.items():
            setattr(self, k, v)

    def forward(self, *args, **kwargs):
        return self._teacher_ref[0]._run_layer(self.layer_index, *args, **kwargs)


class StreamingTeacher:
    """The BF16 text model of ``model_dir`` with its decoder layers streamed from host memory.

    The weights live once in /dev/shm (page-locked, shared by the local ranks). The GPU holds
    two copies ("slots") of each decoder-layer type; while layer ``i`` computes, the weights of
    layer ``i + 1`` are copied into the next slot on a side stream. Embedding lookups happen on
    the host; the final norm and the rotary embedding live on the GPU. Calling it on token ids
    ``[n, T]`` returns the last hidden states (after the final norm), like
    ``model.model.language_model(...).last_hidden_state``.
    """

    PREFIX = "model.language_model."

    def __init__(self, model_dir: str, device, shm_path: str, create: bool, barrier=lambda: None, dtype=torch.bfloat16):
        import transformers
        from safetensors import safe_open
        from transformers import AutoConfig

        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(model_dir)
        # the attention implementation from_pretrained would pick (sdpa), not the constructor's default
        config._attn_implementation = "sdpa"
        config.get_text_config()._attn_implementation = "sdpa"
        cls = getattr(transformers, config.architectures[0])
        with torch.device("meta"):
            full = cls(config)
        lm = full.model.language_model
        self.text_config = lm.config
        if create:

            def sources():
                for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                    with safe_open(path, framework="pt") as f:
                        for key in f.keys():
                            if key.startswith(self.PREFIX):
                                t = f.get_tensor(key)
                                # as from_pretrained(dtype=...) does (e.g. A_log is stored in fp32)
                                yield key[len(self.PREFIX) :], t.to(dtype) if t.is_floating_point() else t

            index, size = _SharedHostTensors.create(shm_path, sources())
            with open(shm_path + ".json", "w") as f:
                json.dump({"index": index, "size": size}, f)
        barrier()
        with open(shm_path + ".json") as fh:
            meta = json.load(fh)
        self.host = _SharedHostTensors(shm_path, meta["index"], meta["size"])
        host = self.host.tensors
        # small modules on the device, embedding on the host
        lm.embed_tokens = _HostEmbedding(host["embed_tokens.weight"], self.device)
        lm.norm = type(lm.norm)(lm.norm.weight.shape[0], eps=lm.norm.eps).to(self.device)
        lm.norm.weight.data = host["norm.weight"].to(self.device, dtype=host["norm.weight"].dtype)
        # transformers 5.26 dropped the device argument; the tables are buffers, so .to() moves them
        lm.rotary_emb = type(lm.rotary_emb)(config=self.text_config).to(self.device)
        layer_types = list(self.text_config.layer_types)
        self.layer_types = layer_types
        # two slots per layer type, parameters in the checkpoint's dtypes
        self.slots, self.slot_of, self.slot_state = {}, [], {}
        counts = {}
        for i, t in enumerate(layer_types):
            k = counts.get(t, 0)
            counts[t] = k + 1
            self.slot_of.append((t, k % 2))
        layer_cls = type(lm.layers[0])
        for t in set(layer_types):
            first = layer_types.index(t)
            for k in range(2):
                with torch.device(self.device):
                    slot = layer_cls(self.text_config, first)
                for name, p in slot.named_parameters():
                    src = host[f"layers.{first}.{name}"]
                    p.data = torch.empty(src.shape, dtype=src.dtype, device=self.device)
                    p.requires_grad_(False)
                slot.eval()
                self.slots[(t, k)] = slot
                self.slot_state[(t, k)] = {"loaded": None, "ready": None, "done": None}
        attrs = {
            k: v
            for k, v in vars(lm.layers[0]).items()
            if not k.startswith("_") and not isinstance(v, (torch.nn.Module, torch.Tensor))
        }
        lm.layers = torch.nn.ModuleList(
            [_StreamedLayer(self, i, {**attrs, "layer_idx": i}) for i in range(len(layer_types))]
        )
        self.lm = lm
        self.stream = torch.cuda.Stream(self.device)
        del full

    def _prefetch(self, i):
        if i >= len(self.layer_types):
            return
        key = self.slot_of[i]
        state = self.slot_state[key]
        if state["loaded"] == i:
            return
        slot = self.slots[key]
        with torch.cuda.stream(self.stream):
            if state["done"] is not None:
                self.stream.wait_event(state["done"])  # the slot's previous layer has finished computing
            for name, p in slot.named_parameters():
                p.data.copy_(self.host.tensors[f"layers.{i}.{name}"], non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(self.stream)
        state.update(loaded=i, ready=ready)

    def _run_layer(self, i, *args, **kwargs):
        self._prefetch(i)
        self._prefetch(i + 1)
        key = self.slot_of[i]
        state = self.slot_state[key]
        main = torch.cuda.current_stream(self.device)
        main.wait_event(state["ready"])
        out = self.slots[key](*args, **kwargs)
        done = torch.cuda.Event()
        done.record(main)
        state["done"] = done
        return out

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        self._prefetch(0)
        out = self.lm(input_ids=ids.to(self.device), use_cache=False).last_hidden_state
        self._prefetch(0)  # the next call starts while this one's tail computes
        return out

    def close(self):
        self.host.close()


def build_student_from_ct(ckpt: str, mode: str = "log", device="cuda", drop=("visual", "mtp"), host_params=()):
    """The text student straight from a pack-quantized compressed-tensors checkpoint.

    The model is built on the meta device from the checkpoint's config; every tensor is read
    from the checkpoint one at a time onto ``device`` (quantized linears as
    :class:`E2EQuantLinear`), so no full-precision copy of the model is ever made on the host.
    Parameters named in ``host_params`` are read onto the host instead (e.g. the token embedding the caller
    looks up there with :class:`_HostEmbedding`), so they never take GPU memory; a tied embedding cannot stay
    on the host (the head shares it) and raises.
    Returns ``(model, wrappers, info)`` like :func:`replace_ct_linears`.
    """
    import transformers
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    from safetensors import safe_open
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(ckpt)
    qcfg = (
        config.quantization_config
        if isinstance(config.quantization_config, dict)
        else config.quantization_config.to_dict()
    )
    del config.quantization_config
    cls = getattr(transformers, config.architectures[0])
    with torch.device("meta"):
        model = cls(config).to(torch.bfloat16)  # as from_pretrained(dtype=bfloat16)
    for name in drop:
        for owner in (model, getattr(model, "model", None)):
            if owner is not None and hasattr(owner, name):
                delattr(owner, name)
    host_params = set(host_params)
    tied = bool(
        getattr(config, "tie_word_embeddings", False) or getattr(config.get_text_config(), "tie_word_embeddings", False)
    )
    if host_params and tied:
        raise ValueError(f"host_params {sorted(host_params)}: the checkpoint ties the embedding to the head")
    files = sorted(glob.glob(os.path.join(ckpt, "*.safetensors")))
    handles = [safe_open(p, framework="pt", device="cpu") for p in files]
    where = {k: h for h in handles for k in h.keys()}
    wrappers, layer_args = {}, {}
    for name in sorted(k[: -len(".weight_packed")] for k in where if k.endswith(".weight_packed")):
        try:
            lin = model.get_submodule(name)
        except AttributeError:
            continue  # a dropped part (visual, mtp)
        bits, gs, sym = layer_args[name] = ct_layer_args(qcfg, [name])[name]
        off = 2 ** (bits - 1)
        shape = torch.Size(where[name + ".weight_shape"].get_tensor(name + ".weight_shape").tolist())
        scale = where[name + ".weight_scale"].get_tensor(name + ".weight_scale").to(device)
        q = unpack_from_int32(
            where[name + ".weight_packed"].get_tensor(name + ".weight_packed").to(device), bits, shape
        )
        q = q.to(torch.int32)
        if sym:
            codes, zoff = q + off, torch.full(scale.shape, float(off), device=device)
        else:
            zp = where[name + ".weight_zero_point"].get_tensor(name + ".weight_zero_point").to(device)
            zp = unpack_from_int32(zp, bits, (shape[0], scale.shape[-1]), packed_dim=0)
            codes, zoff = q + off, zp.float() + off
        bias = None
        if lin.bias is not None:
            bias = where[name + ".bias"].get_tensor(name + ".bias").to(device)
        wrappers[name] = E2EQuantLinear(codes, zoff, scale, gs, bits, bias, mode)
        _set_module(model, name, wrappers[name])
        del q, codes
    copied = 0
    for pname, p in list(model.named_parameters()):
        if pname not in where:
            if p.is_meta:
                raise ValueError(f"{pname} is not in {ckpt}")
            continue
        t = where[pname].get_tensor(pname)
        t = t if pname in host_params else t.to(device)
        module, _, leaf = pname.rpartition(".")
        mod = model.get_submodule(module) if module else model
        mod._parameters[leaf] = torch.nn.Parameter(t.to(p.dtype), requires_grad=False)
        copied += 1
    if host_params - {n for n, _ in model.named_parameters()}:
        raise ValueError(
            f"host_params not in the model: {sorted(host_params - {n for n, _ in model.named_parameters()})}"
        )
    if tied:
        model.tie_weights()
    # buffers that are computed, not stored (rotary inv_freq): rebuild those modules on the device
    for mname, mod in list(model.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)) and "rotary" in type(mod).__name__.lower():
            parent, _, leaf = mname.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, leaf, type(mod)(config=mod.config).to(device))
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise ValueError(f"tensors still on meta after loading {ckpt}: {left[:5]}")
    return (
        model,
        wrappers,
        {**ct_args_summary(layer_args), "n_quantized": len(wrappers), "n_fp_tensors_from_ckpt": copied},
    )


def rotating_shares(global_batch: int, world: int, step: int) -> list[int]:
    """Samples of each rank in step ``step``: an even split, the remainder rotating over the ranks."""
    base, extra = divmod(global_batch, world)
    return [base + (1 if (r - step) % world < extra else 0) for r in range(world)]
