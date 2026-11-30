# GPU runbook for G15 (what is left to do)

Everything that does not need a GPU is done and pushed. What remains needs NVIDIA GPUs:
training the A1 adapter and 24 evaluation runs (4 versions × 3 seeds × {dev, secret test}),
about 14,000 model answers. One free T4 cannot do this in a day, so **split the work over
several free GPU sessions at the same time**. Each session pushes its finished runs to its own
branch `runs/<MACHINE>`, so nothing is lost if a session stops (start it again; finished jobs are skipped).

## 0. One-time setup (10 minutes)
1. **GitHub token**: github.com > Settings > Developer settings > Fine-grained tokens > Generate.
   Repository access: only `Abdul-Ghufran/qanoonarena-G15`; permission **Contents: Read and write**.
2. **Hugging Face token**: the write token you already saved (`C:\Users\MABC\.hf_token.txt`).
   The adapter repo already exists: https://huggingface.co/Abdul-Ghufran/qanoonarena-G15-A1
3. Download `notebooks/G15_gpu_pipeline.ipynb` from the repo.

## 1. Start the sessions (best: Kaggle, "GPU T4 x2", runs two jobs at once and keeps running with the browser closed)
For each session: Kaggle > Create > New Notebook > File > Import Notebook > upload `G15_gpu_pipeline.ipynb`.
Settings: Accelerator **GPU T4 x2**, Internet **on**. Add-ons > Secrets: add `GITHUB_TOKEN` and `HF_TOKEN`
(and tick them for this notebook). Edit the first code cell, then **Save Version > Save & Run All (Commit)**.
Colab works too (Runtime > T4 GPU; secrets in the key icon panel) but stops when the tab is closed.

| Session | MACHINE | ROLE | PRESET | SMOKE | What it does | Rough time on T4×2 |
| --- | --- | --- | --- | --- | --- | --- |
| A (start first) | `kaggle-train` | `train` | `test-A1` | False | trains A1 (~2 h on one T4), uploads it to HF, then M0+A1 and M3+A1 on the secret test × 3 seeds | 2 h + 4–6 h |
| B | `kaggle-a0test` | `eval` | `test-A0` | False | M0+A0 and M3+A0 on the secret test × 3 seeds | 5–8 h |
| C | `kaggle-dev` | `eval` | `dev-A0` | True | real smoke gate, then M0+A0 and M3+A0 on dev × 3 seeds | 2–3 h |
| D (after A has uploaded the adapter) | `kaggle-devA1` | `eval` | `dev-A1` | False | M0+A1 and M3+A1 on dev × 3 seeds | 1.5–2.5 h |
| E (after the adapter, optional but gives Step 5.2 marks) | `kaggle-exp` | `eval` | `""` | False | set `EXPERIMENT = "nolaw"` and run; then a second run with `EXPERIMENT = "budget128"` and MACHINE `kaggle-exp2` (memory experiment, M3+A1 on dev, seed 13) | 2 × 30–45 min |

Kaggle gives each account 30 GPU-hours per week; if one account is not enough, run B, C and D from the other
group members' Kaggle accounts (same secrets). If time gets short, the **secret-test runs (A, B) come first**; they
are required for the competition. If a session dies, just Save & Run All again with the same MACHINE name.

## 2. When the runs are done
Tell Claude "the runs are done". Claude will then:
1. merge the `runs/*` branches into `main` (results and traces, without changing any file);
2. `python -m harness.trace_export --group G15 --split test` → `submission/G15_traces_test.jsonl.gz`;
3. `python -m harness.summarize --group G15 --split dev` (+ `--latex`), `scripts/dashboard.py` for dev and test;
4. `scripts/propose_errors.py` → ERRORS.csv (60 rows; then **you check them against the traces**);
5. fill the numbers into the report (`report/section.tex`), MODEL_CARD.md and MEMORY.md examples, and build the PDF.

## 3. Things only you can do
* Fill in member names and the "who did what" lines in `report/section.tex` (`\members` and the last section).
* Add the TA as a collaborator on the private GitHub repo (Settings > Collaborators).
* Submit on Google Classroom: repo link, report PDF + LaTeX, `results/`, `submission/G15_traces_test.jsonl.gz`,
  MEMORY.md, MODEL_CARD.md (adapter link), ERRORS.csv, DEVIATIONS.md, dashboard screenshot.
