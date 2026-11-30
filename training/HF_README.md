---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
license: apache-2.0
tags:
- lora
- qlora
- legal
- pakistan
- qanoonarena
---

# QanoonArena G15 — A1 QLoRA SFT adapter

LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507`, trained by group G15 for AI-4016 Agentic AI
(FAST-NUCES, Fall 2026), Assignment 3 "QanoonArena". **Student research prototype, not legal advice.**

* Method: QLoRA SFT (4-bit NF4 base), LoRA r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down;
  2 epochs, lr 2e-4 (cosine), effective batch 8, max length 2048, seed 13, completion-only loss.
* Data: 1,851 training turns of the course's train split in the chatbot's exact prompt format
  (fixed system prompt + BM25 documents + memory + question → JSON answer with citations).
  No evaluation questions (leakage check passed).
* Use: `python -m harness.evaluate --memory M3 --adapter A1 --adapter-path Abdul-Ghufran/qanoonarena-G15-A1 ...`

See MODEL_CARD.md in the group's repository for the loss curve, cost and results.
