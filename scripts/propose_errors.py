"""Propose error codes for failed turns, for human review (Group G15, Step 4 item 5).

Reads results/*.csv (scored turns), the matching .pred.jsonl and the traces, picks failed
turns (correct = 0, or a citation / abstain problem) spread over versions, seeds and types,
and proposes ONE primary code (plus an optional secondary) with a note explaining the
evidence. A group member then checks every row against the trace and edits the code or
note where needed before submitting ERRORS.csv.

Rules (first match wins):
  E8  the reply was not valid JSON (parse_ok = 0)
  E6  should abstain, but answered
  E7  abstained, but the question was answerable
  E1  a gold document was neither retrieved nor in memory
  E3  memory-dependent turn and the fact from the earlier turn is missing from the MEMORY text
  E4  memory-dependent turn, memory held the fact but a wrong / superseded value was used
  E2  amendment question (T4) answered with the wrong year / amending law
  E5  cited a document that does not support the answer (wrong citation, or ungrounded)
  E5  (fallback) right document seen, answer wrong

    python scripts/propose_errors.py --group G15 --split dev --n 60 --out ERRORS.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import norm_text, read_jsonl  # noqa: E402


def load_traces(group, split):
    mem = {}
    for fp in (ROOT / "traces").glob(f"{group}_*_{split}_s*.jsonl"):
        cfg = fp.name[len(group) + 1:].split("_")[0]
        seed = int(fp.name.split(f"_{split}_s")[1].split("_")[0])
        turns = {}
        spans = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        by_trace = defaultdict(list)
        for s in spans:
            by_trace[s["trace_id"]].append(s)
        for group_spans in by_trace.values():
            root = [s for s in group_spans if s["name"] == "turn"]
            if not root:
                continue
            a = root[0]["attributes"]
            info = {s["name"]: s["attributes"] for s in group_spans}
            turns[(a["session_id"], int(a["turn"]))] = info
        mem[(cfg, seed)] = turns
    return mem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="G15")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--out", default="ERRORS.csv")
    a = p.parse_args()
    gold = {}
    for s in read_jsonl(ROOT / "harness" / "data" / f"{a.split}.jsonl"):
        for ti, t in enumerate(s["turns"], 1):
            if t.get("gold"):
                gold[(s["session_id"], ti)] = (s, t["gold"])
    traces = load_traces(a.group, a.split)
    cands = []
    for fp in sorted((ROOT / "results").glob(f"{a.group}_*_{a.split}_s*.csv")):
        for r in csv.DictReader(open(fp, encoding="utf-8")):
            key = (r["session_id"], int(r["turn"]))
            cp = float(r["cite_precision"]) if r["cite_precision"] else 1.0
            bad = r["correct"] == "0" or cp < 1.0 or int(r["ungrounded_cites"]) > 0
            if not bad or key not in gold:
                continue
            tr = traces.get((r["config"], int(r["seed"])), {}).get(key, {})
            cands.append((r, tr))
    rng = random.Random(13)
    rng.shuffle(cands)
    # spread: round-robin over (config, family)
    buckets = defaultdict(list)
    for r, tr in cands:
        buckets[(r["config"], r["family"])].append((r, tr))
    picked = []
    while len(picked) < a.n and any(buckets.values()):
        for k in sorted(buckets):
            if buckets[k] and len(picked) < a.n:
                picked.append(buckets[k].pop())
    rows = []
    for r, tr in picked:
        sess, g = gold[(r["session_id"], int(r["turn"]))]
        ans = (tr.get("turn", {}).get("answer") or {})
        text = ans.get("answer", "")
        cites = ans.get("citations", [])
        retrieved = set(tr.get("retrieve", {}).get("doc_ids", []))
        memtext = tr.get("memory_read", {}).get("text", "")
        seen = retrieved | set(re.findall(r"\[([A-Z]+-[0-9A-Z]+)\]", memtext))
        gc = g.get("citations") or []
        flags = tr.get("cite_check", {})
        code, sec, note = "", "", ""
        if r["parse_ok"] == "0":
            code, note = "E8", "reply was not valid JSON"
        elif g.get("abstain") and r["abstained"] == "0":
            code, note = "E6", f"answered instead of abstaining; cited {cites}"
        elif not g.get("abstain") and r["abstained"] == "1":
            code, note = "E7", f"said not sure; gold {gc} " + ("was retrieved" if set(gc) <= seen else "was not retrieved")
            if not set(gc) <= seen:
                sec = "E1"
        elif gc and not set(gc) <= seen:
            code, note = "E1", f"gold {gc} not in retrieved {sorted(retrieved)} or memory"
            if g.get("memory_dependent"):
                sec = "E3"
        elif g.get("memory_dependent") and not any(
                any(norm_text(x) in norm_text(memtext) for x in k.split("|")) for k in g.get("answer_keywords", [])) \
                and sess["type"] == "T3":
            code, note = "E3", "fact from the earlier turn did not reach the answer"
        elif sess["type"] == "T4" and r["correct"] == "0":
            code, note = "E2", f"wrong amendment: gold keywords {g.get('answer_keywords')}; answer: {text[:90]}"
        elif flags.get("n_ungrounded") or (r["cite_precision"] and float(r["cite_precision"]) < 1):
            code, note = "E5", f"cited {cites} (dropped by checker: {flags.get('ungrounded', [])}); gold {gc}"
        else:
            code, note = "E5", f"right document seen but answer misses keywords {g.get('answer_keywords')}: {text[:90]}"
        if r["correct"] == "0" and code == "E5" and flags.get("n_ungrounded"):
            sec = sec or ""
        rows.append({"config": r["config"], "seed": r["seed"], "session_id": r["session_id"], "turn": r["turn"],
                     "code": code, "secondary_code": sec, "note": note.replace("\n", " ")[:200]})
    with open(ROOT / a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"{len(rows)} rows -> {a.out}; codes: {Counter(r['code'] for r in rows)}")


if __name__ == "__main__":
    main()
