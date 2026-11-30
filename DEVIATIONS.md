# DEVIATIONS.md — Group G15

`harness/` and `harness/config.yaml` are **unchanged** (the CI job "Harness is unchanged" checks this on
every push). The model, documents, retriever, prompt, prompt/memory budgets, decoding settings, training
budget and the three seeds are exactly the fixed values. The points below are not changes to the fixed
rules; we list them so that every number can be reproduced.

| Date | What we did | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-12-01 | SFT data: after `python -m harness.build_sft_data`, `scripts/fit_sft.py` shortens **only the DOCUMENTS part** of the 240 of 1,851 training prompts that are longer than the fixed `max_seq_len` = 2048 tokens (gold-cited document blocks are kept first; system prompt, MEMORY, QUESTION and the answer are untouched). | The run-time prompt cap is 3,072 tokens but the training length is 2,048; TRL truncates from the right and would cut off the answer, the only part with loss. Shortening the prompt keeps `max_seq_len` at the fixed value. | A1 adapter, so M0+A1 and M3+A1. |
| 2026-12-01 | Evaluation runs are launched by `scripts/run_jobs.py`, which calls `python -m harness.evaluate ... --seed S` once per (version, split, seed), on several GPUs at once. | Free GPUs (Colab T4, Kaggle 2×T4) stop after a few hours; one job per seed lets an interrupted session resume. The evaluator, its arguments and its outputs are the same as `--all-seeds`. | None (same files as `--all-seeds`). |
| 2026-12-01 | Runs for different versions may finish on different machines. The `efficiency` value inside a run's `.json` is only computed when the matching `M0+A0` run already exists in that machine's `results/`; otherwise the evaluator writes 1.0. | Parallel runs on several free GPUs. | Only the per-run `.json` summaries; `python -m harness.summarize` (used for every table in our report) recomputes efficiency from the CSV files with the M0+A0 baseline. |
| 2026-12-01 | Memory experiment (Step 5) runs use the group ids `G15nolaw` and `G15b128` and the environment variables `QA_M3_VARIANT` / `QA_M3_BUDGET`. | Keeps experiment files apart from the four submitted versions; unset variables = the submitted M3. | Only `results/G15nolaw_* and results/G15b128_*` (experiment), not the submitted versions. |
| 2026-12-01 | GPU runs on Kaggle (T4 x2) through `kaggle/launch.py`; the kernel pins `transformers>=4.51,<5` (with `peft<0.18`, `trl<0.26`). | Kaggle's image ships transformers 5.x, where `apply_chat_template(..., return_tensors="pt")` returns a dict and the fixed `harness/backends.py` crashes. 4.x is what `requirements.txt` was written for (`>=4.51`). Library versions are recorded in the training log. | None to the fixed controls; environment only. |
| 2026-12-01 | Local development on a laptop without a GPU used the mock backend (pipeline checks, CI) and model-free probes (`scripts/memory_probe.py`). No mock result is submitted. | No local NVIDIA GPU. | None. |
