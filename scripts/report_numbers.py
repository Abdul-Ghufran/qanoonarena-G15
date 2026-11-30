"""Write every number of the report from the unchanged results files (Group G15, Step 6).

    python scripts/report_numbers.py

Outputs report/generated/{numbers,table_2x2,ablation,cost,errors,test_cost}.tex.
Sources: harness.summarize (2x2 table with bootstrap CIs and the three effects), results/*.json
and .pred.jsonl (latency, tokens), traces (cite_check flags), ERRORS.csv, adapter training log,
scripts/memory_probe.py (gold document seen by the model) for the ablation.
"""
from __future__ import annotations

import csv
import io
import json
import re
import statistics as st
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from harness import summarize  # noqa: E402
from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402

GEN = ROOT / "report" / "generated"
ORDER = ["M0+A0", "M3+A0", "M0+A1", "M3+A1"]


def run_summarize(group, split, latex):
    buf = io.StringIO()
    args = ["--group", group, "--split", split] + (["--latex"] if latex else [])
    try:
        with redirect_stdout(buf):
            summarize.main(args)
    except SystemExit:
        pass
    return buf.getvalue()


def tex_escape(s: str) -> str:
    return s.replace("%", "\\%").replace("_", "\\_").replace("&", "\\&").replace("#", "\\#")


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    w = cfg["scoring"]["weights"]
    macros = {}

    # ---- 2x2 table and effects (exactly what harness.summarize prints)
    lat = run_summarize("G15", "dev", latex=True)
    rows = [l for l in lat.splitlines() if l and not l.startswith("%") and "&" in l]
    order = {c: i for i, c in enumerate(ORDER)}
    rows.sort(key=lambda l: order.get(l.split("&")[0].strip(), 9))
    (GEN / "table_2x2.tex").write_text("\n".join(rows) + "\n" if rows else "\\multicolumn{7}{c}{no results yet}\\\\\n")
    for name, key in (("memory effect", "memeffect"), ("training effect", "trneffect"), ("interaction", "intereffect")):
        m = re.search(name + r"[^:]*:\s+([+-][\d.]+) points, 95% CI \[([+-][\d.]+), ([+-][\d.]+)\]", lat)
        macros[key] = f"${m.group(1)}$ [{m.group(2)}, {m.group(3)}]" if m else "n/a"
    (GEN / "summarize_dev.txt").write_text(run_summarize("G15", "dev", latex=False))

    # ---- cost table
    data = summarize.load("G15", "dev")
    base = None
    if "M0+A0" in data:
        base = st.mean(aggregate(r, w)["tokens_per_turn"] for r in data["M0+A0"].values())
    log = {}
    for p in [ROOT / "training" / "training_log.json", ROOT / "adapters" / "a1" / "training_log.json"]:
        if p.exists():
            log = json.loads(p.read_text())
            break
    gpuh = log.get("gpu_hours")
    cost = []
    for c in ORDER:
        if c not in data:
            continue
        aggs = [aggregate(r, w, base) for r in data[c].values()]
        t = st.mean(a["tokens_per_turn"] for a in aggs)
        p50 = st.mean(a["latency_p50_ms"] for a in aggs)
        p95 = st.mean(a["latency_p95_ms"] for a in aggs)
        g = "0" if c.endswith("A0") else (f"{gpuh:.2f} (shared)" if gpuh is not None else "n/a")
        cost.append(f"{c} & {t:.0f} & {p50:.0f} & {p95:.0f} & {g} \\\\")
    (GEN / "cost.tex").write_text("\n".join(cost) + "\n" if cost else "\\multicolumn{5}{c}{no results yet}\\\\\n")
    macros["trainminutes"] = f"{log['train_minutes']:.0f}" if log.get("train_minutes") else "n/a"
    macros["trainversions"] = ", ".join(f"{k} {v}" for k, v in log.get("versions", {}).items()) or "n/a"

    # adapter hash from a run manifest
    ah = "n/a"
    for fp in sorted((ROOT / "results").glob("G15_M*+A1_*_s*.json")):
        ah = json.loads(fp.read_text()).get("adapter_hash", ah)
        break
    macros["adapterhash"] = tex_escape(str(ah))

    # memory tokens of M3 on dev
    if "M3+A0" in data:
        macros["memtokensMthree"] = f"{st.mean(int(r['mem_tokens']) for rows_ in data['M3+A0'].values() for r in rows_):.0f}"
    else:
        macros["memtokensMthree"] = "n/a"

    # ---- cite_check flags over all traces of the four versions
    flagged = total = 0
    for fp in (ROOT / "traces").glob("G15_*.jsonl"):
        for line in open(fp, encoding="utf-8"):
            if '"name": "cite_check"' in line:
                sp = json.loads(line)
                total += 1
                flagged += 1 if sp["attributes"].get("n_ungrounded") else 0
    macros["flaggedrate"] = f"{100 * flagged / total:.1f}\\%" if total else "n/a"

    # ---- ablation: submitted M3 (seed 13) vs experiment groups
    abl = []
    probe = {}
    try:
        out = subprocess.run([sys.executable, str(ROOT / "scripts" / "memory_probe.py"), "--split", "dev",
                              "--settings", "M3,M3:nolaw,M3:budget=128", "--json", str(GEN / "probe.json")],
                             capture_output=True, text=True, cwd=ROOT)
        probe = json.loads((GEN / "probe.json").read_text())
    except Exception as e:  # noqa: BLE001
        print("probe failed", e)
    settings = [("budget 768, full graph (submitted)", "G15", "M3"), ("no law-node attributes (nolaw)", "G15nolaw", "M3:nolaw"),
                ("budget 128", "G15b128", "M3:budget=128")]
    for label, group, pkey in settings:
        fp = ROOT / "results" / f"{group}_M3+A1_dev_s13.csv"
        seen = probe.get(pkey, {}).get("all", {}).get("gold_seen")
        seen_s = f"{seen:.3f}" if seen is not None else "n/a"
        if fp.exists():
            r = list(csv.DictReader(open(fp, encoding="utf-8")))
            a = aggregate(r, w, base)
            abl.append(f"{label} & {a['score']:.2f} & {a['memory_recall']:.3f} & {seen_s} & {a['tokens_per_turn']:.0f} \\\\")
        else:
            abl.append(f"{label} & n/a & n/a & {seen_s} & n/a \\\\")
    (GEN / "ablation.tex").write_text("\n".join(abl) + "\n")

    # ---- error table
    err = []
    ep = ROOT / "ERRORS.csv"
    if ep.exists():
        rows_e = list(csv.DictReader(open(ep, encoding="utf-8")))
        for c in ORDER:
            cnt = Counter(r["code"] for r in rows_e if r["config"] == c)
            if cnt:
                err.append(c + " & " + " & ".join(str(cnt.get(f"E{i}", 0)) for i in range(1, 9)) + " \\\\")
    (GEN / "errors.tex").write_text("\n".join(err) + "\n" if err else "\\multicolumn{9}{c}{not labelled yet}\\\\\n")

    # ---- secret test: cost only (no gold answers are released)
    tdata = {}
    for fp in sorted((ROOT / "results").glob("G15_*_test_s*.pred.jsonl")):
        c = fp.name.split("_")[1]
        preds = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        tdata.setdefault(c, []).append(preds)
    lines = ["Secret-test runs (931 turns each; no gold answers are released, so only cost and behaviour "
             "are shown; mean over seeds).\\\\[4pt]",
             "\\begin{tabular}{lcccccc}\\toprule",
             "Version & Seeds & Tokens/turn & Latency p50 (ms) & Abstain rate & Valid JSON & Avg.\\ citations \\\\\\midrule"]
    for c in ORDER:
        if c not in tdata:
            continue
        runs = tdata[c]
        tok = st.mean(st.mean(p["tokens_in"] + p["tokens_out"] for p in r) for r in runs)
        p50 = st.mean(sorted(p["latency_ms"] for p in r)[len(r) // 2] for r in runs)
        ab = st.mean(st.mean(1.0 if p["answer"]["abstain"] else 0.0 for p in r) for r in runs)
        ok = st.mean(st.mean(1.0 if p["answer"].get("parse_ok", True) else 0.0 for p in r) for r in runs)
        nc = st.mean(st.mean(len(p["answer"]["citations"]) for p in r) for r in runs)
        lines.append(f"{c} & {len(runs)} & {tok:.0f} & {p50:.0f} & {ab:.3f} & {ok:.3f} & {nc:.2f} \\\\")
    lines.append("\\bottomrule\\end{tabular}")
    (GEN / "test_cost.tex").write_text("\n".join(lines) + "\n")

    (GEN / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(json.dumps(macros, indent=1))


if __name__ == "__main__":
    main()
