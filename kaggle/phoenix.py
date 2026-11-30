"""Replay traces into Arize Phoenix on a CPU-only Kaggle kernel and download UI screenshots.

    python kaggle/phoenix.py [--split dev] [--max-files 12]

Uploads scripts/replay_to_phoenix.py and traces/G15_*_<split>_*.jsonl as a private dataset, runs
kaggle/phoenix_kernel.py, and saves the screenshots to dashboard/phoenix/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch import BUILD, ROOT, USER, kg  # noqa: E402

DS = f"{USER}/qanoonarena-g15-traces"
KER = f"{USER}/g15-phoenix"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--glob", default="G15_*")
    a = p.parse_args()
    b = BUILD / "phoenix"
    shutil.rmtree(b, ignore_errors=True)
    data, kern, out = b / "data", b / "kernel", b / "out"
    for d in (data, kern, out):
        d.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "replay_to_phoenix.py", data)
    n = 0
    for split in a.splits.split(","):
        for f in sorted((ROOT / "traces").glob(f"{a.glob}_{split}_s*.jsonl")):
            shutil.copy(f, data)
            n += 1
    print(n, "trace files")
    (data / "dataset-metadata.json").write_text(json.dumps({"title": "qanoonarena-g15-traces", "id": DS,
                                                             "licenses": [{"name": "other"}]}))
    if "ready" in kg("datasets", "status", DS, check=False).lower():
        print(kg("datasets", "version", "-p", str(data), "-m", "update")[-200:])
    else:
        print(kg("datasets", "create", "-p", str(data))[-200:])
    while "ready" not in kg("datasets", "status", DS, check=False).lower():
        time.sleep(10)
    time.sleep(30)
    shutil.copy(ROOT / "kaggle" / "phoenix_kernel.py", kern / "kernel.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": KER, "title": "g15-phoenix", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "false", "enable_tpu": "false", "enable_internet": "true",
        "dataset_sources": [DS], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
    print(kg("kernels", "push", "-p", str(kern))[-200:])
    time.sleep(60)
    while True:
        s = kg("kernels", "status", KER, check=False).lower()
        if "running" not in s and "queued" not in s:
            break
        time.sleep(30)
    print(s)
    kg("kernels", "output", KER, "-p", str(out), "-o", check=False)
    dst = ROOT / "dashboard" / "phoenix"
    dst.mkdir(parents=True, exist_ok=True)
    for png in out.rglob("*.png"):
        shutil.copy(png, dst / png.name)
        print("saved", dst / png.name)


if __name__ == "__main__":
    main()
