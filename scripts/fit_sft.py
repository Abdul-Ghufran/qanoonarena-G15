"""Fit the SFT examples into the fixed training length (Group G15, Step 3).

`python -m harness.build_sft_data` builds every training example with the chatbot's exact
run-time prompt: system prompt + up to 5 retrieved documents + MEMORY + QUESTION. That prompt
is capped at max_prompt_tokens = 3072, but the fixed training budget is max_seq_len = 2048.
TRL truncates long sequences from the RIGHT, which would cut off the answer (the only part
that carries loss) and silently waste most of the data.

So, instead of changing max_seq_len (a deviation), we shorten only the DOCUMENTS part of
each prompt until prompt + answer fits in 2048 tokens:
  1. document blocks are kept in retrieval order, but blocks of the gold-cited documents
     are kept first (the answer must stay supported by its evidence);
  2. other blocks are dropped from the end, and the last kept block is trimmed at a word
     boundary if needed;
  3. the system prompt, MEMORY, QUESTION and the answer are never changed.
Deterministic: the same input always gives the same output.

    python scripts/fit_sft.py data_sft.jsonl data_sft_fit.jsonl
    python -m harness.leakage_check data_sft_fit.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.common import load_config  # noqa: E402

BLOCK = re.compile(r"(?=^\[[A-Za-z0-9\-_.@#]+\] )", re.M)


def split_user(content: str):
    head, rest = content.split("DOCUMENTS:\n", 1)
    docs, tail = rest.split("\n\nMEMORY:\n", 1)
    return head, docs, "\n\nMEMORY:\n" + tail


def fit(row: dict, tok, max_len: int, margin: int = 8) -> tuple[dict, int, int]:
    msgs = row["messages"]
    gold = set(json.loads(msgs[-1]["content"]).get("citations") or [])
    head, docs, tail = split_user(msgs[1]["content"])
    blocks = [b for b in BLOCK.split(docs) if b.strip()]

    def total(blks):
        user = head + "DOCUMENTS:\n" + ("\n\n".join(b.strip() for b in blks) if blks else "(none found)") + tail
        m = [msgs[0], {"role": "user", "content": user}, msgs[-1]]
        return len(tok.apply_chat_template(m, tokenize=True)), m

    n0, m = total(blocks)
    if n0 <= max_len - margin:
        return {**row, "messages": m}, n0, n0
    is_gold = [b.split("]", 1)[0].lstrip("[").split("#")[0] in gold for b in blocks]
    order = [i for i in range(len(blocks)) if is_gold[i]] + [i for i in range(len(blocks)) if not is_gold[i]]
    keep: list[int] = []
    for i in order:                                   # greedily add whole blocks that fit
        trial = sorted(keep + [i])
        n, _ = total([blocks[j] for j in trial])
        if n <= max_len - margin:
            keep = trial
    rest = [i for i in order if i not in keep]
    kept = [blocks[j] for j in keep]
    if rest:                                          # add a trimmed piece of the next block
        nxt = blocks[rest[0]]
        lo, hi = 0, len(nxt)
        while hi - lo > 40:
            mid = (lo + hi) // 2
            n, _ = total(kept + [nxt[:mid]])
            lo, hi = (mid, hi) if n <= max_len - margin else (lo, mid)
        piece = nxt[:lo].rsplit(" ", 1)[0]
        if len(piece) > 200:
            kept = kept + [piece]
    n, m = total(kept)
    return {**row, "messages": m}, n0, n


def main():
    src, dst = sys.argv[1], sys.argv[2]
    from transformers import AutoTokenizer

    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["base_model"])
    max_len = cfg["training"]["max_seq_len"]
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    out, trimmed, over = [], 0, 0
    for r in rows:
        r2, before, after = fit(r, tok, max_len)
        trimmed += before > max_len - 8
        over += after > max_len
        out.append(r2)
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} examples -> {dst}; {trimmed} had their DOCUMENTS shortened; {over} still over {max_len}")


if __name__ == "__main__":
    main()
