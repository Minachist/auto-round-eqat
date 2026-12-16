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
"""Write the token-row files that EfficientQAT's commands read.

The input is a JSONL file. Each line is one sample:

* ``{"messages": [{"role": ..., "content": ...}, ...]}``: a conversation. The tokenizer's chat template is applied.
  When the last message is the assistant's, the template applied to the messages before it (with the generation
  prompt) gives the prompt length, so the evaluation and ``refine --loss_positions response`` can measure only the
  response.
* ``{"text": ...}``: plain text, tokenized without special tokens.

Optional keys: ``id`` and ``group`` (a domain name, for example), which the KL report uses.

Output (``--output rows.npy``):

* ``rows.npy``: int32 ``[N, L]``, one sample per row, right-padded; ``L`` is the longest kept row.
* ``rows_len.npy``: the real length of each row.
* ``rows_meta.json``: ``[{"len", "prompt_len", "id", "group"}, ...]``, when every sample is a conversation that
  ends with an assistant message.

With ``--npz`` it writes one ``rows.npz`` instead (the format of Qwen4-MoE's ``refine`` and evaluation):
``input_ids``, ``lengths``, ``prompt_lens`` (when known), ``ids``, ``groups`` and ``heldout`` (``--heldout N``
marks N random rows).

Samples longer than ``--seqlen`` are skipped (a conversation is never cut). Example:

    python make_token_rows.py --tokenizer Qwen/Qwen3.5-4B --input chats.jsonl --seqlen 2048 \\
        --nsamples 2048 --output calib-s1.npy
"""

import argparse
import json
import random

import numpy as np
from transformers import AutoTokenizer


def _ids(tokenizer, text):
    # the chat template already holds the special tokens: do not add a second BOS
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode(tokenizer, sample):
    """(token ids, prompt length or None) of one sample."""
    if "messages" in sample:
        messages = sample["messages"]
        ids = _ids(tokenizer, tokenizer.apply_chat_template(messages, tokenize=False))
        prompt_len = None
        if messages and messages[-1].get("role") == "assistant":
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            prompt_ids = _ids(tokenizer, prompt)
            if ids[: len(prompt_ids)] == prompt_ids:
                prompt_len = len(prompt_ids)
        return ids, prompt_len
    if "text" in sample:
        return _ids(tokenizer, sample["text"]), None
    raise ValueError(f"a sample needs 'messages' or 'text', got keys {sorted(sample)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tokenizer", required=True, help="The model (or tokenizer) the rows are for.")
    p.add_argument("--input", required=True, help="A JSONL file of samples.")
    p.add_argument("--output", required=True, help="rows.npy (or rows.npz with --npz).")
    p.add_argument("--seqlen", type=int, default=2048, help="Skip samples longer than this.")
    p.add_argument("--nsamples", type=int, default=None, help="Stop after this many rows (default: all).")
    p.add_argument("--skip", type=int, default=0, help="Skip the first N usable samples (e.g. those of another stage).")
    p.add_argument("--npz", action="store_true", help="Write one .npz (Qwen4-MoE) instead of .npy + side files.")
    p.add_argument("--heldout", type=int, default=0, help="With --npz: mark N random rows as held out.")
    p.add_argument("--seed", type=int, default=0, help="Seed of --heldout.")
    args = p.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    rows, prompts, ids, groups = [], [], [], []
    skipped_long = to_skip = 0
    with open(args.input) as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            sample = json.loads(line)
            tokens, prompt_len = encode(tokenizer, sample)
            if len(tokens) > args.seqlen:
                skipped_long += 1
                continue
            if to_skip < args.skip:
                to_skip += 1
                continue
            rows.append(tokens)
            prompts.append(prompt_len)
            ids.append(str(sample.get("id", line_no)))
            groups.append(str(sample.get("group", "all")))
            if args.nsamples is not None and len(rows) >= args.nsamples:
                break
    if not rows:
        raise SystemExit("no sample fits --seqlen")
    if args.nsamples is not None and len(rows) < args.nsamples:
        raise SystemExit(
            f"only {len(rows)} samples fit --seqlen {args.seqlen} ({skipped_long} longer), want {args.nsamples}"
        )

    lengths = np.array([len(r) for r in rows], dtype=np.int32)
    table = np.full((len(rows), int(lengths.max())), pad, dtype=np.int32)
    for i, r in enumerate(rows):
        table[i, : len(r)] = r
    have_prompts = all(p is not None for p in prompts)

    if args.npz:
        out = args.output if args.output.endswith(".npz") else args.output + ".npz"
        extra = {}
        if have_prompts:
            extra["prompt_lens"] = np.array(prompts, dtype=np.int32)
        if args.heldout:
            held = np.zeros(len(rows), dtype=bool)
            held[random.Random(args.seed).sample(range(len(rows)), args.heldout)] = True
            extra["heldout"] = held
        np.savez(out, input_ids=table, lengths=lengths, ids=np.array(ids), groups=np.array(groups), **extra)
    else:
        out = args.output if args.output.endswith(".npy") else args.output + ".npy"
        stem = out[: -len(".npy")]
        np.save(out, table)
        np.save(stem + "_len.npy", lengths)
        if have_prompts:
            meta = [
                {"len": int(n), "prompt_len": int(pl), "id": i, "group": g}
                for n, pl, i, g in zip(lengths, prompts, ids, groups)
            ]
            with open(stem + "_meta.json", "w") as f:
                json.dump(meta, f)
    print(
        f"{out}: {len(rows)} rows, longest {int(lengths.max())}, mean {lengths.mean():.0f} tokens"
        f" ({skipped_long} samples longer than {args.seqlen} skipped"
        f"{'' if have_prompts else '; no prompt lengths'})"
    )


if __name__ == "__main__":
    main()
