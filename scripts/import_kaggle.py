"""Copy finished Kaggle kernel outputs into the repository, byte for byte (Group G15).

    python kaggle/launch.py fetch train a0test a1dev
    python scripts/import_kaggle.py train a0test a1dev

Copies results/<group>_*, traces/<group>_*, logs/ and the training artifacts (adapter training log,
loss curve, leakage-check output). Files are never edited. A results file that already exists with
different content is reported and NOT overwritten. The real-model smoke score is merged into
results/accepted_smoke.json next to the mock score used by CI.
"""
from __future__ import annotations

import filecmp
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ("G15_", "G15nolaw_", "G15b128_")


def copy(src: Path, dst: Path, stats: dict):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if filecmp.cmp(src, dst, shallow=False):
            stats["same"] += 1
            return
        print("CONFLICT (kept existing):", dst.relative_to(ROOT))
        stats["conflict"] += 1
        return
    shutil.copy2(src, dst)
    stats["new"] += 1


def main():
    for name in sys.argv[1:]:
        base = ROOT / "kaggle_out" / name / "qanoonarena"
        if not base.exists():
            print("missing", base)
            continue
        stats = {"new": 0, "same": 0, "conflict": 0}
        for sub in ("results", "traces"):
            for f in sorted((base / sub).glob("*")):
                if f.is_file() and f.name.startswith(GROUPS):
                    copy(f, ROOT / sub / f.name, stats)
        for f in sorted((base / "logs").glob("*.log")):
            copy(f, ROOT / "logs" / name / f.name, stats)
        a = base / "adapters" / "a1"
        if (a / "training_log.json").exists():
            copy(a / "training_log.json", ROOT / "training" / "training_log.json", stats)
        if (a / "sft_loss.png").exists():
            copy(a / "sft_loss.png", ROOT / "report" / "figures" / "sft_loss.png", stats)
        if (base / "leakage_check.txt").exists():
            copy(base / "leakage_check.txt", ROOT / "training" / "leakage_check.txt", stats)
        acc = base / "results" / "accepted_smoke.json"
        if acc.exists():
            theirs = json.loads(acc.read_text())
            mine_p = ROOT / "results" / "accepted_smoke.json"
            mine = json.loads(mine_p.read_text()) if mine_p.exists() else {}
            real = {k: v for k, v in theirs.items() if k.endswith("|hf")}
            if real:
                mine.update(real)
                mine_p.write_text(json.dumps(mine, indent=2))
                print("accepted real smoke score:", real)
        print(name, stats)


if __name__ == "__main__":
    main()
