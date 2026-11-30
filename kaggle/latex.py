"""Compile report/section.tex to report/section.pdf on a CPU-only Kaggle kernel (no GPU quota used).

    python kaggle/latex.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch import BUILD, ROOT, USER, kg  # noqa: E402

DS = f"{USER}/qanoonarena-g15-report"
KER = f"{USER}/g15-latex"


def main():
    b = BUILD / "latex"
    shutil.rmtree(b, ignore_errors=True)
    data, kern, out = b / "data", b / "kernel", b / "out"
    for d in (data, kern, out):
        d.mkdir(parents=True)
    rep = ROOT / "report"
    for f in rep.rglob("*"):
        if f.is_file() and f.suffix not in (".pdf", ".aux", ".log", ".out"):
            shutil.copy(f, data / "__".join(f.relative_to(rep).parts))
    (data / "dataset-metadata.json").write_text(json.dumps({"title": "qanoonarena-g15-report", "id": DS,
                                                             "licenses": [{"name": "other"}]}))
    if "ready" in kg("datasets", "status", DS, check=False).lower():
        print(kg("datasets", "version", "-p", str(data), "-m", "update")[-200:])
    else:
        print(kg("datasets", "create", "-p", str(data))[-200:])
    while "ready" not in kg("datasets", "status", DS, check=False).lower():
        time.sleep(10)
    shutil.copy(ROOT / "kaggle" / "latex_kernel.py", kern / "kernel.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": KER, "title": "g15-latex", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "false", "enable_tpu": "false", "enable_internet": "true",
        "dataset_sources": [DS], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
    time.sleep(20)  # let the new dataset version propagate
    print(kg("kernels", "push", "-p", str(kern))[-200:])
    time.sleep(30)
    while True:
        s = kg("kernels", "status", KER, check=False).lower()
        if "running" not in s and "queued" not in s:
            break
        time.sleep(20)
    print(s)
    kg("kernels", "output", KER, "-p", str(out), "-o", check=False)
    pdf = list(out.rglob("section.pdf"))
    if pdf:
        shutil.copy(pdf[0], rep / "section.pdf")
        print("report/section.pdf updated")
    else:
        print("no PDF; see", out)
        for lg in out.rglob("*.log"):
            print(lg.read_text(errors="replace")[-3000:])


if __name__ == "__main__":
    main()
