"""Model-free probe of what each memory setting puts in front of the model (Group G15, Step 5).

For every gold turn of a split it runs the real agent pipeline up to the prompt
(memory_read -> retrieve -> build prompt) with no model call, and measures:
  gold_retrieved   all gold documents are among the 5 retrieved documents
  gold_seen        all gold documents are retrieved OR named in memory (what citation grading needs)
  kw_in_memory     every gold answer keyword already appears in the MEMORY text
  mem_tokens       tokens of memory text (Qwen tokenizer if available, else ~4 chars/token)
  prompt_tokens    tokens of the whole prompt
Memory is written with the gold answer as the bot's answer (as harness.build_sft_data does).

    python scripts/memory_probe.py --split dev
    python scripts/memory_probe.py --split dev --settings M0,M3,M3:nolaw,M3:budget=256,M3:budget=128
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.answer import Answer  # noqa: E402
from harness.common import Corpus, approx_tokens, load_config, norm_text, read_jsonl  # noqa: E402
from harness.retriever import BM25Retriever  # noqa: E402


class _CountOnly:
    name = "probe"

    def __init__(self, count):
        self.count_tokens = count


def make_memory(setting: str):
    from agent.memory import WindowMemory
    from agent.memory.m3_temporal import TemporalGraphMemory
    if setting == "M0":
        return WindowMemory()
    variant, cap = "full", None
    for part in setting.split(":")[1:]:
        if part == "nolaw":
            variant = "nolaw"
        elif part.startswith("budget="):
            cap = int(part.split("=")[1])
    return TemporalGraphMemory(variant=variant, budget_cap=cap)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--settings", default="M0,M3,M3:nolaw,M3:budget=256,M3:budget=128")
    p.add_argument("--tokenizer", action="store_true", help="count with the Qwen tokenizer (slower)")
    p.add_argument("--json", default=None, help="also write the table as JSON")
    a = p.parse_args()
    from agent.graph import LegalAgent

    cfg = load_config()
    count = approx_tokens
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"]["base_model"])
        count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    corpus = Corpus()
    retr = BM25Retriever(corpus, cfg)
    sessions = read_jsonl(ROOT / cfg["paths"]["data_dir"] / f"{a.split}.jsonl")
    table = {}
    for setting in a.settings.split(","):
        agent = LegalAgent(make_memory(setting), _CountOnly(count), cfg, corpus, retr)
        agg = defaultdict(lambda: defaultdict(list))
        for s in sessions:
            sid = s["session_id"]
            agent.reset(sid)
            for ti, turn in enumerate(s["turns"], 1):
                st = {"session_id": sid, "turn": ti, "user_msg": turn["user"]}
                st.update(agent.memory_read(st))
                st.update(agent.retrieve(st))
                msgs = agent._build_messages(st)
                gold = turn.get("gold")
                if gold:
                    retrieved = {h.doc_id for h in st["hits"]}
                    seen = retrieved | set(st.get("memory_ids") or [])
                    gc = gold.get("citations") or []
                    mem = norm_text(st.get("memory_text") or "")
                    kws = gold.get("answer_keywords") or []
                    row = {
                        "gold_retrieved": float(all(g in retrieved for g in gc)) if gc else None,
                        "gold_seen": float(all(g in seen for g in gc)) if gc else None,
                        "kw_in_memory": float(all(any(norm_text(x) in mem for x in k.split("|")) for k in kws)) if kws else None,
                        "mem_tokens": count(st.get("memory_text") or ""),
                        "prompt_tokens": sum(count(m["content"]) for m in msgs),
                    }
                    for fam in (s["type"], "all"):
                        for k, v in row.items():
                            if v is not None:
                                agg[fam][k].append(v)
                g = gold or {"answer": "Noted.", "citations": []}
                agent.memory.write(sid, ti, turn["user"], Answer(g["answer"], g.get("citations", [])), st)
        table[setting] = {fam: {k: round(sum(v) / len(v), 3) for k, v in d.items()} for fam, d in agg.items()}
    cols = ["gold_retrieved", "gold_seen", "kw_in_memory", "mem_tokens", "prompt_tokens"]
    print(f"split={a.split}")
    for fam in ["all", "T1", "T2", "T3", "T4", "T5"]:
        print(f"\n[{fam}] " + " ".join(f"{c:>15}" for c in cols))
        for setting, d in table.items():
            r = d.get(fam, {})
            print(f"{setting:18} " + " ".join(f"{r.get(c, float('nan')):15.3f}" for c in cols))
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
