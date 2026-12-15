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
"""Calibration from a file of token ids.

The file is a .npy array [N, L] of token ids, one sample per row (e.g. one tokenized conversation per row, chat template
included, right-padded). When the rows are padded, ``<file>_len.npy`` [N] holds the real length of each row.

A .npz holds the same rows as ``input_ids`` [N, L] with their ``lengths`` [N] (and optionally ``dynamic``): its
batches carry an all-ones attention mask and the loss mask, and with ``dynamic`` (rows sorted by length, longest
first) each batch is cut to its longest row.

``auto_round quantize ... --dataset rows.npy`` reads it with :func:`load_token_rows`: the first ``nsamples`` rows, cut to
``seqlen``, in batches of ``batch_size``. With the lengths, each batch carries a ``loss_mask`` (1 on the real tokens), so
the block loss leaves the padding out; no attention mask is passed, because the padding only follows the real tokens and
a causal model never lets them see it. Without the lengths every row is used whole. The Python API takes the same
batches: ``AutoRound(model, dataset=load_token_rows(path, nsamples, seqlen, batch_size), ...)``.
"""

from __future__ import annotations

import os

import numpy as np
import torch


def is_token_rows(dataset) -> bool:
    """Whether a --dataset value names a .npy / .npz file of token ids."""
    return isinstance(dataset, str) and dataset.strip().endswith((".npy", ".npz"))


def lens_path(path: str) -> str:
    """The lengths file of a token-id file: ``<file without .npy>_len.npy``."""
    return (path.removesuffix(".npy")) + "_len.npy"


def load_lens(path: str, lens: str | None = "auto"):
    """The real length of each row: ``lens`` "auto" (``<file>_len.npy`` when it exists), "none", or a path."""
    if lens in (None, "none"):
        return None
    lpath = lens_path(path) if lens == "auto" else lens
    if not os.path.exists(lpath):
        if lens == "auto":
            return None
        raise FileNotFoundError(f"{lpath}: no such lengths file")
    return np.load(lpath).astype(np.int64)


def loss_masks(lens, n: int, length: int) -> torch.Tensor:
    """[n, length]: 1 on the real tokens, 0 on the right padding."""
    real = torch.as_tensor(np.minimum(np.asarray(lens[:n]), length))
    return (torch.arange(length)[None, :] < real[:, None]).to(torch.long)


def load_token_rows(path: str, nsamples: int, seqlen: int, batch_size: int, lens: str | None = "auto") -> list[dict]:
    """The first ``nsamples`` rows of ``path``, cut to ``seqlen``, as AutoRound calibration batches of ``batch_size``."""
    path = path.strip()
    if path.endswith(".npz"):
        return _load_npz_rows(path, nsamples, seqlen, batch_size)
    rows = torch.tensor(np.load(path).astype(np.int64))[:nsamples, :seqlen]
    if rows.shape[0] < nsamples:
        raise ValueError(f"{path} has only {rows.shape[0]} rows, nsamples is {nsamples}")
    real = load_lens(path, lens)
    if real is None:
        return [
            {"input_ids": rows[i : i + batch_size].to(torch.long), "attention_mask": None}
            for i in range(0, rows.shape[0], batch_size)
        ]
    masks = loss_masks(real, rows.shape[0], rows.shape[1])
    return [
        {"input_ids": rows[i : i + batch_size], "attention_mask": None, "loss_mask": masks[i : i + batch_size]}
        for i in range(0, rows.shape[0], batch_size)
    ]


def _load_npz_rows(path: str, nsamples: int, seqlen: int, batch_size: int) -> list[dict]:
    z = np.load(path)
    ids, lengths = z["input_ids"][:nsamples], z["lengths"][:nsamples].astype(np.int64)
    if len(ids) < nsamples:
        raise ValueError(f"{path} has only {len(ids)} rows, nsamples is {nsamples}")
    if (lengths <= 0).any() or (lengths > ids.shape[1]).any():
        raise ValueError(f"{path}: lengths outside 1..{ids.shape[1]}")
    dynamic = bool(int(z["dynamic"])) if "dynamic" in z.files else False
    if dynamic and (np.diff(lengths) > 0).any():
        raise ValueError(f"{path}: dynamic rows must be sorted by length, longest first")
    rows = torch.tensor(ids.astype(np.int64))[:, :seqlen]
    masks = loss_masks(lengths, rows.shape[0], rows.shape[1])
    out = []
    for i in range(0, rows.shape[0], batch_size):
        batch = {
            "input_ids": rows[i : i + batch_size],
            "attention_mask": torch.ones_like(rows[i : i + batch_size]),
            "loss_mask": masks[i : i + batch_size],
        }
        if dynamic:
            width = int(batch["loss_mask"].sum(dim=1).max())
            batch = {k: v[:, :width] for k, v in batch.items()}
        out.append(batch)
    return out
