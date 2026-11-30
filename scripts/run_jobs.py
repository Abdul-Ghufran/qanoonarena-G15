"""Run many evaluation jobs on all local GPUs, resumable, with optional git push (Group G15).

A job is CONFIG:SPLIT:SEED, e.g. M3+A1:test:42. Each job is exactly one call of the fixed
evaluator (python -m harness.evaluate ... --seed S), so results are identical to running
the commands by hand. Jobs are spread over the GPUs (one process per GPU at a time);
a job whose results/<group>_<config>_<split>_s<seed>.json already exists is skipped,
so a disconnected Colab/Kaggle session can simply be started again.

    python scripts/run_jobs.py --group G15 --jobs M0+A0:test:13,M3+A0:test:13
    python scripts/run_jobs.py --group G15 --preset test-A0
    python scripts/run_jobs.py --group G15 --preset all-A1 --adapter-path Abdul-Ghufran/qanoonarena-G15-A1
    # --push : after each finished job, commit its results + trace to the current branch and push

Presets: test-A0, test-A1, dev-A0, dev-A1, all-A0, all-A1, all (A1 jobs need --adapter-path).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [13, 42, 2026]
SECRET = "secret_test_questions.jsonl"


def preset(name: str, mem: str) -> list[str]:
    splits = {"test": ["test"], "dev": ["dev"], "all": ["test", "dev"]}
    part, _, ad = name.partition("-")
    ads = [ad] if ad else ["A0", "A1"]
    jobs = []
    for split in splits[part]:
        for a in ads:
            for seed in SEEDS:              # seed-major order: every config gets seed 13 first
                for m in ("M0", mem):
                    jobs.append(f"{m}+{a}:{split}:{seed}")
    return jobs


def done(group: str, job: str) -> bool:
    cfg, split, seed = job.split(":")
    return (ROOT / "results" / f"{group}_{cfg}_{split}_s{seed}.json").exists()


def command(group: str, job: str, adapter_path: str | None, backend: str | None = None) -> list[str]:
    cfg, split, seed = job.split(":")
    mem, ad = cfg.split("+")
    cmd = [sys.executable, "-m", "harness.evaluate", "--group", group, "--memory", mem, "--adapter", ad,
           "--split", split, "--seed", seed, "--quiet"]
    if split == "test":
        cmd += ["--questions", SECRET]
    if backend:
        cmd += ["--backend", backend]
    if ad != "A0":
        if not adapter_path and backend != "mock":
            raise SystemExit(f"{job} needs --adapter-path")
        if adapter_path:
            cmd += ["--adapter-path", adapter_path]
    return cmd


def git(*args) -> int:
    return subprocess.call(["git", *args], cwd=ROOT)


def push_job(group: str, job: str):
    cfg, split, seed = job.split(":")
    stem = f"{group}_{cfg}_{split}_s{seed}"
    files = [str(p.relative_to(ROOT)) for p in (ROOT / "results").glob(stem + ".*")]
    files += [str(p.relative_to(ROOT)) for p in (ROOT / "traces").glob(stem + "_*.jsonl")]
    files += [str(p.relative_to(ROOT)) for p in (ROOT / "logs").glob(f"{job.replace(':', '_').replace('+', '-')}.log")]
    if not files:
        return
    git("add", "-f", *files)
    git("commit", "-q", "-m", f"Run {cfg} on {split} with seed {seed}")
    for _ in range(3):
        if git("push", "-q", "origin", "HEAD") == 0:
            return
        time.sleep(10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G15")
    p.add_argument("--memory", default="M3")
    p.add_argument("--jobs", default="")
    p.add_argument("--preset", default="")
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--gpus", type=int, default=None, help="number of GPUs to use (default: all)")
    p.add_argument("--push", action="store_true")
    p.add_argument("--gpu-ids", default=None, help="comma-separated GPU ids to use, e.g. 1 (default: 0..gpus-1)")
    p.add_argument("--stop-starting-after", type=float, default=None,
                   help="hours; do not START new jobs after this (keeps a session under its time limit)")
    p.add_argument("--backend", default=None, help="only for pipeline tests (mock); real runs use hf")
    a = p.parse_args()
    jobs = [j for j in a.jobs.split(",") if j] or preset(a.preset, a.memory)
    todo = [j for j in jobs if not done(a.group, j)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if a.gpus is None:
        try:
            import torch
            a.gpus = max(1, torch.cuda.device_count())
        except Exception:
            a.gpus = 1
    gpu_ids = [int(x) for x in a.gpu_ids.split(",")] if a.gpu_ids else list(range(a.gpus))
    t_start = time.time()
    (ROOT / "logs").mkdir(exist_ok=True)
    running: dict[int, tuple[str, subprocess.Popen, float, object]] = {}
    queue = list(todo)
    while queue or running:
        if a.stop_starting_after and (time.time() - t_start) / 3600 > a.stop_starting_after and queue:
            print(f"time limit reached, not starting {len(queue)} jobs: {queue}", flush=True)
            queue = []
        for gpu in gpu_ids:
            if gpu not in running and queue:
                job = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
                log = open(ROOT / "logs" / f"{job.replace(':', '_').replace('+', '-')}.log", "w")
                proc = subprocess.Popen(command(a.group, job, a.adapter_path, a.backend), cwd=ROOT, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = (job, proc, time.time(), log)
                print(f"[gpu {gpu}] start {job}", flush=True)
        time.sleep(15 if a.backend != "mock" else 1)
        for gpu, (job, proc, t0, log) in list(running.items()):
            if proc.poll() is None:
                continue
            log.close()
            del running[gpu]
            mins = (time.time() - t0) / 60
            ok = proc.returncode == 0 and done(a.group, job)
            print(f"[gpu {gpu}] {'done' if ok else 'FAILED'} {job} in {mins:.1f} min", flush=True)
            if ok and a.push:
                push_job(a.group, job)
    print("all jobs finished")


if __name__ == "__main__":
    main()
