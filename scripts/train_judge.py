#!/usr/bin/env python3
"""
Fine-tune Qwen2.5-0.5B-Instruct as a pairwise A/B judge with LoRA (CPU-friendly).

Writes:
  astra/assets/judge_lora/     — adapter weights + tokenizer config
  results/benchmark/judge_train.json — metrics / loss curve / timing
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
OUT_ADAPTER = ROOT / "astra" / "assets" / "judge_lora"
OUT_METRICS = ROOT / "results" / "benchmark" / "judge_train.json"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

from astra.eval.pairwise_judge import SYSTEM, format_pair  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class PairwiseSFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = 768):
        self.tok = tokenizer
        self.max_length = max_length
        # Pre-filter / shrink so the supervised A/B token always fits
        self.rows = []
        for row in rows:
            fixed = self._fit(row)
            if fixed is not None:
                self.rows.append(fixed)

    def _fit(self, row: dict) -> dict | None:
        q = row["question"]
        a = row["answer_a"]
        b = row["answer_b"]
        label = "A" if row["winner"] == "a" else "B"
        # Budget: leave room for chat template + label token
        for ans_cap in (700, 400, 220, 120, 60):
            messages = format_pair(q, a[:ans_cap], b[:ans_cap])
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) + 2 <= self.max_length:
                return {
                    **row,
                    "answer_a": a[:ans_cap],
                    "answer_b": b[:ans_cap],
                    "_label": label,
                    "_prompt": prompt,
                }
        return None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        prompt = row["_prompt"]
        label = row["_label"]
        full = prompt + label
        tokenized = self.tok(
            full,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        input_ids = tokenized["input_ids"]
        prompt_ids = self.tok(
            prompt,
            truncation=True,
            max_length=self.max_length - 1,
            padding=False,
            return_tensors=None,
        )["input_ids"]
        # Ensure at least the final token is supervised
        cut = min(len(prompt_ids), len(input_ids) - 1)
        labels = [-100] * cut + input_ids[cut:]
        assert any(x != -100 for x in labels), "empty supervised labels"
        return {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
        }


def collate(features, pad_id: int):
    max_len = max(len(f["input_ids"]) for f in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        pad = max_len - len(f["input_ids"])
        batch["input_ids"].append(f["input_ids"] + [pad_id] * pad)
        batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
        batch["labels"].append(f["labels"] + [-100] * pad)
    return {k: torch.tensor(v) for k, v in batch.items()}


def evaluate_loss(model, loader, device) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total += float(out.loss) * batch["input_ids"].size(0)
            n += batch["input_ids"].size(0)
    model.train()
    return total / max(n, 1)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-n", type=int, default=3000)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epoch")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not (DATA / "train.jsonl").exists():
        from scripts.build_judge_dataset import main as build

        build()

    train_rows = read_jsonl(DATA / "train.jsonl")[: args.train_n]
    val_rows = read_jsonl(DATA / "val.jsonl")[:256]
    print(f"train={len(train_rows)} val={len(val_rows)}")

    from peft import LoraConfig, TaskType, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32 if device == "cpu" else torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.to(device)
    model.print_trainable_parameters()

    train_ds = PairwiseSFTDataset(train_rows, tok, max_length=args.max_length)
    val_ds = PairwiseSFTDataset(val_rows, tok, max_length=args.max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda f: collate(f, tok.pad_token_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda f: collate(f, tok.pad_token_id),
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    history = []
    t0 = time.perf_counter()
    global_step = 0
    model.train()
    for epoch in range(args.epochs):
        running = 0.0
        seen = 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running += float(out.loss.detach()) * batch["input_ids"].size(0)
            seen += batch["input_ids"].size(0)
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                # Log often; full val only every 50 steps (val is expensive on CPU)
                if global_step % 10 == 0:
                    avg = running / max(seen, 1)
                    entry = {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": avg,
                        "wall_seconds": time.perf_counter() - t0,
                    }
                    if global_step % 50 == 0:
                        entry["val_loss"] = evaluate_loss(model, val_loader, device)
                        print(
                            f"step={global_step} train_loss={avg:.4f} "
                            f"val_loss={entry['val_loss']:.4f} "
                            f"wall={entry['wall_seconds']:.0f}s"
                        )
                    else:
                        print(
                            f"step={global_step} train_loss={avg:.4f} "
                            f"wall={entry['wall_seconds']:.0f}s"
                        )
                    history.append(entry)
                    running = 0.0
                    seen = 0
                if args.max_steps and global_step >= args.max_steps:
                    break
        if args.max_steps and global_step >= args.max_steps:
            break
        # flush leftover grads
        if seen:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

    wall = time.perf_counter() - t0
    final_val = evaluate_loss(model, val_loader, device)
    OUT_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_ADAPTER))
    tok.save_pretrained(str(OUT_ADAPTER))
    (OUT_ADAPTER / "astra_judge_meta.json").write_text(
        json.dumps(
            {
                "base_model": BASE_MODEL,
                "lora_r": args.lora_r,
                "train_n": len(train_rows),
                "val_n": len(val_rows),
                "epochs": args.epochs,
                "max_length": args.max_length,
                "lr": args.lr,
                "device": device,
            },
            indent=2,
        )
    )

    metrics = {
        "base_model": BASE_MODEL,
        "adapter_path": str(OUT_ADAPTER.relative_to(ROOT)),
        "device": device,
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "epochs": args.epochs,
        "max_steps": args.max_steps or None,
        "global_steps": global_step,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "max_length": args.max_length,
        "final_val_loss": final_val,
        "wall_seconds": wall,
        "history": history,
        "trainable_note": "LoRA on q/k/v/o/gate/up/down projections",
        "script": "scripts/train_judge.py",
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in metrics if k != "history"}, indent=2))
    print(f"adapter → {OUT_ADAPTER}")
    print(f"metrics → {OUT_METRICS}")


if __name__ == "__main__":
    main()
