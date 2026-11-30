# MODEL_CARD.md — Group G15, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face) | https://huggingface.co/Abdul-Ghufran/qanoonarena-G15-A1 |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q,k,v,o,gate,up,down projections) |
| Adapter hash (from the run manifest `adapter_hash`) | ADAPTER_HASH |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (1,851 gold turns; T1 800, T2 358, T4 307, T3 199, T5 187 sessions), prompts in the bot's exact run-time format (fixed system prompt, 5 BM25 documents, M0 window memory, question) and the gold answer as the JSON reply |
| Length fitting | `python scripts/fit_sft.py data_sft.jsonl data_sft_fit.jsonl`: 240 of 1,851 prompts are longer than the fixed `max_seq_len` 2048; only their DOCUMENTS part is shortened (gold-cited documents kept first) so the answer is never truncated. 0 examples remain over 2048 (see DEVIATIONS.md) |
| Number of SFT examples | 1,851 (limit 2,000) |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` (`python -m harness.leakage_check data_sft_fit.jsonl`) |
| Loss | completion only (the JSON answer); the prompt is masked |

Repeat exactly: `python -m harness.build_sft_data --out data_sft.jsonl && python scripts/fit_sft.py data_sft.jsonl data_sft_fit.jsonl && python -m harness.leakage_check data_sft_fit.jsonl && python scripts/train_sft.py --data data_sft_fit.jsonl --out adapters/a1`
(`kaggle/kernel_main.py` runs exactly these commands on Kaggle.)

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule, 3% warm-up |
| Batch | 1 per device × 8 gradient accumulation = 8 |
| Max sequence length | 2048 |
| Precision | 4-bit NF4 base with double quantisation, fp16 compute, gradient checkpointing |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle NVIDIA Tesla T4 16 GB (one GPU of a T4 x2 session) |
| Training time (wall clock) | TRAIN_MINUTES min |
| GPU-hours | TRAIN_GPUH |
| Software | TRAIN_VERSIONS |

## Training curves
![SFT training loss](report/figures/sft_loss.png)

## Results on the practice set (mean of 3 seeds)
RESULTS_TABLE

## Known failure cases
FAILURES
