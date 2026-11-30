"""Monitoring dashboard: compare the four versions (Group G15, Step 4 item 4).

Reads the evaluator's results files (never edits them) and the traces, and writes
    dashboard/<group>_<split>.png    one figure: score, tokens, latency, ungrounded citations, ...
    dashboard/<group>_<split>.html   the same figure plus the numbers as tables
    dashboard/<group>_<split>.json   the numbers

    python scripts/dashboard.py --group G15 --split dev
    python scripts/dashboard.py --group G15 --split test

Bars are the mean of the seeds; error bars are the min-max range over seeds. Composite score
uses harness.metrics.aggregate with the M0+A0 tokens as the efficiency baseline (same rule as
harness.summarize). On the secret test there are no gold answers, so only cost metrics
(tokens, latency, memory tokens, parse rate, ungrounded citations from the cite_check span)
are shown.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import load_config  # noqa: E402
from harness.metrics import aggregate  # noqa: E402

ORDER = ["M0+A0", "M3+A0", "M0+A1", "M3+A1"]
NAMES = {"M0+A0": "V1 baseline", "M3+A0": "V2 memory", "M0+A1": "V3 training", "M3+A1": "V4 both"}
COLORS = {"M0+A0": "#2a78d6", "M3+A0": "#eb6834", "M0+A1": "#1baf7a", "M3+A1": "#eda100"}  # fixed slot order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_rows(group, split):
    data = defaultdict(dict)
    for fp in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.csv")):
        rows = list(csv.DictReader(open(fp, encoding="utf-8")))
        if rows:
            data[rows[0]["config"]][int(rows[0]["seed"])] = rows
    return data


def load_preds(group, split):
    """Cost metrics straight from .pred.jsonl (works on the test split, which has no gold)."""
    data = defaultdict(dict)
    for fp in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.pred.jsonl")):
        cfg = fp.name[len(group) + 1:].split("_")[0]
        seed = int(fp.name.split("_s")[-1].split(".")[0])
        preds = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        lat = sorted(p["latency_ms"] for p in preds)
        ungr = sum(1 for p in preds if any(c not in set(p["allowed_ids"]) for c in p["answer"]["citations"]))
        data[cfg][seed] = {
            "tokens_per_turn": st.mean(p["tokens_in"] + p["tokens_out"] for p in preds),
            "tokens_out": st.mean(p["tokens_out"] for p in preds),
            "mem_tokens": st.mean(p["mem_tokens"] for p in preds),
            "latency_p50_s": lat[len(lat) // 2] / 1000,
            "latency_p95_s": lat[min(len(lat) - 1, int(.95 * len(lat)))] / 1000,
            "parse_ok": st.mean(1.0 if p["answer"].get("parse_ok", True) else 0.0 for p in preds),
            "abstain_rate": st.mean(1.0 if p["answer"]["abstain"] else 0.0 for p in preds),
            "ungrounded_after_check": ungr / len(preds),
            "n_turns": len(preds),
        }
    return data


def ungrounded_flagged(group, split):
    """Share of turns where the citation checker found (and dropped) an ungrounded citation."""
    out = defaultdict(lambda: defaultdict(list))
    for fp in sorted((ROOT / "traces").glob(f"{group}_*_{split}_s*.jsonl")):
        cfg = fp.name[len(group) + 1:].split("_")[0]
        seed = int(fp.name.split(f"_{split}_s")[1].split("_")[0])
        for line in open(fp, encoding="utf-8"):
            sp = json.loads(line)
            if sp["name"] == "cite_check":
                out[cfg][seed].append(1.0 if sp["attributes"].get("n_ungrounded") else 0.0)
    return {c: {s: st.mean(v) for s, v in d.items() if v} for c, d in out.items()}


def summarise(group, split):
    cfg = load_config()
    w = cfg["scoring"]["weights"]
    rows = load_rows(group, split)
    preds = load_preds(group, split)
    flags = ungrounded_flagged(group, split)
    base = None
    if "M0+A0" in rows:
        base = st.mean(aggregate(r, w)["tokens_per_turn"] for r in rows["M0+A0"].values())
    table = {}
    for c in ORDER:
        if c not in preds and c not in rows:
            continue
        per_seed = defaultdict(dict)
        for seed, r in rows.get(c, {}).items():
            agg = aggregate(r, w, base)
            fam = defaultdict(list)
            for x in r:
                fam[x["family"]].append(int(x["correct"]))
            per_seed[seed].update({k: agg[k] for k in ("score", "accuracy", "citation_f1", "abstain_f1",
                                                          "memory_recall", "efficiency", "ungrounded_rate")})
            per_seed[seed].update({f"acc_{k}": st.mean(v) for k, v in fam.items()})
        for seed, d in preds.get(c, {}).items():
            per_seed[seed].update(d)
        for seed, v in flags.get(c, {}).items():
            per_seed[seed]["flagged_by_checker"] = v
        metrics = sorted({k for d in per_seed.values() for k in d})
        table[c] = {"seeds": sorted(per_seed), **{m: {
            "mean": st.mean(d[m] for d in per_seed.values() if m in d),
            "min": min(d[m] for d in per_seed.values() if m in d),
            "max": max(d[m] for d in per_seed.values() if m in d)} for m in metrics}}
    return table


PANELS = [("score", "Composite score (0-100)", 1), ("accuracy", "Accuracy", 1), ("citation_f1", "Citation F1", 1),
          ("tokens_per_turn", "Tokens per turn (in + out)", 1), ("latency_p50_s", "Median latency (s)", 1),
          ("flagged_by_checker", "Turns with an ungrounded citation\n(flagged and dropped by cite_check)", 1),
          ("mem_tokens", "Memory tokens per turn", 1), ("abstain_f1", "Abstain F1", 1),
          ("memory_recall", "Memory recall (T3/T4)", 1)]


def figure(table, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [p for p in PANELS if any(p[0] in table[c] for c in table)]
    n = len(panels)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.1 * rows + 0.6), squeeze=False)
    cfgs = [c for c in ORDER if c in table]
    for ax, (key, label, _) in zip(axes.flat, panels):
        xs, ys, lo, hi, cols_ = [], [], [], [], []
        for i, c in enumerate(cfgs):
            if key in table[c]:
                m = table[c][key]
                xs.append(i); ys.append(m["mean"]); lo.append(m["mean"] - m["min"]); hi.append(m["max"] - m["mean"])
                cols_.append(COLORS[c])
        ax.bar(xs, ys, color=cols_, width=0.62, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=3, zorder=3)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3g}" if abs(y) < 100 else f"{y:.0f}", (x, y), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_title(label, fontsize=9.5, color=INK, loc="left")
        ax.set_xticks(range(len(cfgs)))
        ax.set_xticklabels([NAMES[c].replace(" ", "\n", 1) for c in cfgs], fontsize=8, color=MUTED)
        ax.tick_params(axis="y", labelsize=8, colors=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.margins(y=0.15)
        if ys and min(ys) >= 0:
            top = max(m + h for m, h in zip(ys, hi))
            ax.set_ylim(0, top * 1.18 if top > 0 else 1)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in cfgs]
    fig.legend(handles, [f"{NAMES[c]} ({c})" for c in cfgs], loc="upper center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.0 - 0.02 / rows))
    fig.suptitle(title, fontsize=12, color=INK, y=1.0 + 0.03 / rows, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.06 / rows))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def html(table, png, title):
    keys = sorted({k for c in table for k in table[c] if k != "seeds"})
    head = "".join(f"<th>{NAMES[c]}<br><small>{c}</small></th>" for c in table)
    body = []
    for k in keys:
        cells = []
        for c in table:
            m = table[c].get(k)
            cells.append(f"<td title='min {m['min']:.4g}, max {m['max']:.4g}'>{m['mean']:.4g}</td>" if m else "<td>-</td>")
        body.append(f"<tr><th>{k}</th>{''.join(cells)}</tr>")
    seeds = "".join(f"<li>{c}: seeds {table[c]['seeds']}</li>" for c in table)
    img = base64.b64encode(png).decode()
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df}}
body{{background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1150px;padding:0 16px}}
img{{max-width:100%;border:1px solid var(--line);border-radius:8px}}
table{{border-collapse:collapse;margin:16px 0;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:right}} th:first-child{{text-align:left}}
small,.note{{color:var(--muted)}}</style></head><body>
<h1>{title}</h1><p class="note">Bars: mean over seeds; whiskers: min-max over seeds. Generated by scripts/dashboard.py from results/ and traces/.</p>
<img alt="dashboard" src="data:image/png;base64,{img}">
<h2>Numbers (mean over seeds; hover a cell for min/max)</h2><table><tr><th>metric</th>{head}</tr>{''.join(body)}</table>
<ul class="note">{seeds}</ul></body></html>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="G15")
    p.add_argument("--split", default="dev")
    a = p.parse_args()
    table = summarise(a.group, a.split)
    if not table:
        raise SystemExit("no results yet")
    out = ROOT / "dashboard"
    out.mkdir(exist_ok=True)
    title = f"QanoonArena {a.group}: four versions on the {a.split} split"
    png = figure(table, title)
    (out / f"{a.group}_{a.split}.png").write_bytes(png)
    (out / f"{a.group}_{a.split}.html").write_text(html(table, png, title), encoding="utf-8")
    (out / f"{a.group}_{a.split}.json").write_text(json.dumps(table, indent=2))
    print("wrote", out / f"{a.group}_{a.split}.png")


if __name__ == "__main__":
    main()
