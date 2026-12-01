# MODEL_CARD.md — Group G15, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face) | https://huggingface.co/Abdul-Ghufran/qanoonarena-G15-A1 |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q,k,v,o,gate,up,down projections) |
| Adapter hash (from the run manifest `adapter_hash`) | `96bf111cde2c` (all A1 runs, dev and secret test) |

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
| Batch | effective 8 (2 GPUs × 1 per device × 4 gradient accumulation) |
| Max sequence length | 2048 |
| Precision | 4-bit NF4 base with double quantisation, fp16 compute, gradient checkpointing |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle 2 × NVIDIA Tesla T4 16 GB, data parallel (`torchrun --nproc_per_node 2`; batch 1 × grad. accumulation 4 per GPU = effective batch 8, as in the single-GPU recipe) |
| Training time (wall clock) | 236.9 min (463 optimizer steps, 2 epochs; final logged loss 0.153, mean train loss 0.206) |
| GPU-hours | 7.90 (2 GPUs × 3.95 h) |
| Software | torch 2.11.0+cu130, transformers 4.57.6, peft 0.17.1, trl 0.25.1 (from `training/training_log.json`) |

## Training curves
![SFT training loss](report/figures/sft_loss.png)

## Results on the practice set (mean of 3 seeds)
Practice set (`python -m harness.summarize --group G15 --split dev`; 95% bootstrap CI over conversations):

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | Tokens/turn |
| --- | --- | --- | --- | --- | --- | --- |
| M0+A0 (baseline) | 63.03 [55.69, 70.31] | 0.653 | 0.553 | 0.616 | 0.325 | 1697 |
| M3+A0 (memory) | 97.96 [95.99, 99.53] | 0.967 | 0.963 | 0.992 | 1.000 | 1397 |
| **M0+A1 (this adapter)** | 60.56 [55.45, 65.51] | 0.543 | 0.496 | 1.000 | 0.108 | 1604 |
| **M3+A1 (this adapter + memory)** | 93.14 [89.09, 96.87] | 0.927 | 0.904 | 1.000 | 0.842 | 1382 |

Training effect: **-3.53 points** [-7.73, +0.31] (not significant); memory effect +33.87 [+28.17, +39.45];
interaction -2.51 [-9.44, +4.47]. The adapter removes refusals of answerable questions (abstain F1 0.62 → 1.00),
but it adds ungrounded citations: `cite_check` dropped a citation on 33% of M0+A1 and 14% of M3+A1 turns
(4% and 0.4% without the adapter). On the secret test it abstains on 12% (M0+A1) and 18% (M3+A1) of turns vs 38%
without it (cost-only table in the report appendix).

## Known failure cases
1. **Cites what it has not seen (E5).** In 31% of the training turns the gold document was not among the prompt's
   documents (M0 memory, fixed BM25; `scripts/memory_probe.py`), so SFT taught the model to output the gold id anyway.
   Example: DEV-T3-0041 turn 5 (M0+A1, seed 13): the window had lost the user's topic, and the answer was
   "Section 337J of the Pakistan Penal Code, 1860 (...) applies." citing `PPC-337J`, which was not retrieved;
   `cite_check` dropped it (`ungrounded: [PPC-337J]`). The same answer recurs on DEV-T3-0042 and DEV-T3-0045.
2. **Copies a memorised amendment note (E2).** DEV-T4-0076 (M3+A1, seed 42): memory held `[PPC-376A]`, most recent
   amendment 2016, and PPC-376A was retrieved first, yet the answer gave the note of *section 120* (Law Reforms
   Ordinance, 1972) and cited `PPC-120` (dropped by the checker as ungrounded). The T4 answer template
   ("The most recent amendment note for section N ... reads") appears in all 307 T4 training targets; PPC-120 in 7.
   M3+A1 accuracy on T4 falls from 1.00 (M3+A0) to 0.68.
3. **Ignores a memory block it was never trained with.** The adapter was trained with M0 window memory only; with
   M3 it sometimes answers from the template instead of the memory facts (memory recall 1.00 → 0.84), which is the
   negative interaction above.
4. **Retrieval misses cannot be fixed by training (E1).** DEV-T1-0010: BM25 never ranks PPC-332 "Hurt" in the top
   five, so all four versions fail.

Fixes we would make (not applied, to keep the submitted runs reproducible): build SFT data with M3 memory, and drop
or re-target training turns whose gold document is not in the prompt.
