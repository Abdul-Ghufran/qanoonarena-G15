"""A1: QLoRA supervised fine-tuning (Group G15, Step 3).

Same recipe as notebooks/finetune_qlora.ipynb section 4 (the instructor's notebook), as a
script so it runs unattended on Colab or Kaggle. Every training setting is read from
harness/config.yaml (epochs 2, LoRA r 16 / alpha 32 / dropout 0.05, lr 2e-4, max_seq_len 2048,
max 2000 examples, seed 13).

    python -m harness.build_sft_data --out data_sft.jsonl
    python scripts/fit_sft.py data_sft.jsonl data_sft_fit.jsonl
    python -m harness.leakage_check data_sft_fit.jsonl
    python scripts/train_sft.py --data data_sft_fit.jsonl --out adapters/a1 [--push-to <hf user>/<repo>]

Writes adapters/a1/ (LoRA adapter + tokenizer), report/figures/sft_loss.png and
adapters/a1/training_log.json (loss history, time, GPU, settings).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LOCAL_RANK = 0


def make_args(cls, **kw):
    """Pass only the settings this TRL version knows (names changed between versions)."""
    names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
    if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = [k for k in kw if k not in names]
    if dropped:
        print("note: this TRL version ignores", dropped)
    return cls(**{k: v for k, v in kw.items() if k in names})


def make_trainer(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return cls(**kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data_sft_fit.jsonl")
    p.add_argument("--out", default="adapters/a1")
    p.add_argument("--push-to", default=None, help="Hugging Face repo id to upload the adapter to")
    p.add_argument("--private", action="store_true")
    a = p.parse_args()

    import torch
    import yaml
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    cfg = yaml.safe_load(open(ROOT / "harness" / "config.yaml"))
    # Optional data parallel on 2 GPUs (torchrun --nproc_per_node 2): each GPU holds its own 4-bit copy and
    # gradient accumulation is divided by the number of GPUs, so the effective batch stays 8.
    global LOCAL_RANK
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    T, BASE, SEED = cfg["training"], cfg["model"]["base_model"], cfg["seeds"][0]
    assert torch.cuda.is_available(), "QLoRA training needs a CUDA GPU"
    gpu = torch.cuda.get_device_name(0)
    print("base:", BASE, "| GPU:", gpu, "| budget:", T)

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()][: T["max_train_examples"]]
    ds = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows])
    ds = ds.shuffle(seed=SEED)
    print(ds)

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": LOCAL_RANK},
                                                 torch_dtype=torch.float16)
    model.config.use_cache = False
    lora = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    args = make_args(SFTConfig,
                     output_dir="outputs/sft", num_train_epochs=T["epochs"], learning_rate=T["learning_rate"],
                     per_device_train_batch_size=1, gradient_accumulation_steps=8 // world, lr_scheduler_type="cosine",
                     warmup_ratio=0.03, logging_steps=10, save_strategy="no", fp16=True, bf16=False,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     ddp_find_unused_parameters=False, max_length=T["max_seq_len"], completion_only_loss=True,
                     seed=SEED, report_to="none",
                     **({"max_steps": int(os.environ["QA_TRAIN_MAX_STEPS"])} if os.environ.get("QA_TRAIN_MAX_STEPS") else {}))
    trainer = make_trainer(SFTTrainer, model=model, args=args, train_dataset=ds, processing_class=tok,
                           peft_config=lora)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    if not trainer.is_world_process_zero():
        return
    out = Path(a.out)
    trainer.model.save_pretrained(out)
    tok.save_pretrained(out)

    hist = [h for h in trainer.state.log_history if "loss" in h]
    log = {"base_model": BASE, "gpu": gpu, "n_gpus_used": world, "train_minutes": round(minutes, 1),
           "gpu_hours": round(world * minutes / 60, 3), "effective_batch": world * (8 // world), "n_examples": len(rows), "data_file": a.data,
           "settings": T, "seed": SEED, "python": platform.python_version(),
           "versions": {m: __import__(m).__version__ for m in ("torch", "transformers", "peft", "trl")},
           "loss_history": [{"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]} for h in hist],
           "final": [h for h in trainer.state.log_history if "train_runtime" in h]}
    (out / "training_log.json").write_text(json.dumps(log, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig_dir = ROOT / "report" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 3.5))
        plt.plot([h["step"] for h in hist], [h["loss"] for h in hist], color="#2a6fdb")
        plt.xlabel("optimizer step"); plt.ylabel("training loss"); plt.title("A1 QLoRA SFT training loss (G15)")
        plt.grid(alpha=.3)
        plt.savefig(fig_dir / "sft_loss.png", dpi=150, bbox_inches="tight")
        (out / "sft_loss.png").write_bytes((fig_dir / "sft_loss.png").read_bytes())
    except Exception as e:
        print("plot failed:", e)
    print(f"SFT done in {minutes:.1f} min -> {out}")

    if a.push_to:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(a.push_to, private=a.private, exist_ok=True, repo_type="model")
        api.upload_folder(folder_path=str(out), repo_id=a.push_to, repo_type="model",
                          commit_message="QanoonArena G15 A1 QLoRA SFT adapter")
        print("uploaded to https://huggingface.co/" + a.push_to)


if __name__ == "__main__":
    main()
