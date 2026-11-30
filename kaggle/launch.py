"""Launch the G15 GPU runs on Kaggle (T4 x2) from the command line.

    python kaggle/launch.py dataset            # upload the committed code as a private dataset (git bundle)
    python kaggle/launch.py push train a0test  # push and run kernels (see KERNELS below)
    python kaggle/launch.py status             # status of all G15 kernels
    python kaggle/launch.py fetch train        # download a finished kernel's output to kaggle_out/<name>/

Needs the Kaggle CLI (pip install kaggle) and an API token. No GitHub or Hugging Face token is ever
uploaded: the code travels as a git bundle, the adapter travels as kernel output.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "kaggle_build"
USER = os.environ.get("KAGGLE_USERNAME", "abdghufran")
DATASET = f"{USER}/qanoonarena-g15-code"


def seeds_first(configs, split):
    return [f"{c}:{split}:{s}" for s in (13, 42, 2026) for c in configs]


A0 = ["M0+A0", "M3+A0"]
A1 = ["M0+A1", "M3+A1"]
KERNELS = {
    "test": {"test": True},
    # GPU 0 trains A1 then runs half of the A1 test jobs; GPU 1 runs the A0 dev jobs, then the other half
    "train": {"train": True, "main_gpus": "0",
              "jobs": ["M3+A1:test:13", "M0+A1:test:13", "M0+A1:test:2026"],
              "side_jobs": seeds_first(A0, "dev") + ["M3+A1:test:42", "M0+A1:test:42", "M3+A1:test:2026"]},
    # the A0 secret-test runs on both GPUs, after the real-model smoke gate
    "a0test": {"smoke": True, "main_gpus": "0,1", "jobs": seeds_first(A0, "test")},
    # needs the training kernel's output (adapter): A1 dev runs and the memory experiment
    "a1dev": {"main_gpus": "0,1", "jobs": seeds_first(A1, "dev"), "sources": ["train"],
              "experiments": {"G15nolaw": {"QA_M3_VARIANT": "nolaw"}, "G15b128": {"QA_M3_BUDGET": "128"}}},
}


def kg(*args, check=True):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", KAGGLE_USERNAME=USER)
    if "KAGGLE_API_TOKEN" not in env:
        env["KAGGLE_API_TOKEN"] = json.load(open(Path.home() / ".kaggle" / "kaggle.json"))["key"]
    r = subprocess.run([sys.executable, "-m", "kaggle", "-W", *args], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def dataset():
    d = BUILD / "dataset"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    subprocess.run(["git", "bundle", "create", str(d / "repo.bundle"), "HEAD", "main"], cwd=ROOT, check=True)
    meta = {"title": "qanoonarena-g15-code", "id": DATASET, "licenses": [{"name": "other"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = "ready" in kg("datasets", "status", DATASET, check=False).lower()
    if exists:
        print(kg("datasets", "version", "-p", str(d), "-m", "code update"))
    else:
        print(kg("datasets", "create", "-p", str(d)))
    for _ in range(60):
        s = kg("datasets", "status", DATASET, check=False)
        print("dataset status:", s.strip()[-80:])
        if "ready" in s.lower():
            return
        time.sleep(20)


def push(name):
    cfg = KERNELS[name]
    k = BUILD / f"kernel_{name}"
    shutil.rmtree(k, ignore_errors=True)
    k.mkdir(parents=True)
    src = (ROOT / "kaggle" / "kernel_main.py").read_text(encoding="utf-8")
    run_cfg = {key: v for key, v in cfg.items() if key != "sources"}
    src = src.replace("CFG = {}  # replaced by launch.py", "CFG = " + repr(run_cfg), 1)
    (k / "kernel.py").write_text(src, encoding="utf-8")
    meta = {"id": f"{USER}/g15-{name}", "title": f"g15-{name}", "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [DATASET],
            "competition_sources": [], "kernel_sources": [f"{USER}/g15-{s}" for s in cfg.get("sources", [])],
            "model_sources": []}
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(kg("kernels", "push", "-p", str(k), "--accelerator", "NvidiaTeslaT4"))


def status():
    for name in KERNELS:
        print(name, "->", kg("kernels", "status", f"{USER}/g15-{name}", check=False).strip()[-120:])


def fetch(name):
    out = ROOT / "kaggle_out" / name
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{USER}/g15-{name}", "-p", str(out), "-o")[-2000:])


if __name__ == "__main__":
    cmd, *names = sys.argv[1:]
    if cmd == "dataset":
        dataset()
    elif cmd == "push":
        for n in names:
            push(n)
    elif cmd == "status":
        status()
    elif cmd == "fetch":
        for n in names:
            fetch(n)
