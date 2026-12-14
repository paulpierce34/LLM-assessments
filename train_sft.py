"""
train_sft.py — Arm C: FULL supervised fine-tuning (no LoRA) on the same data.

Identical to train_lora.py in every respect EXCEPT:
  * no PEFT/LoRA wrapper — every weight tensor is trainable,
  * lower default lr (1e-5 vs 2e-4): full-finetuning at LoRA lr would
    catastrophically forget the base model's general behavior,
  * saves the whole model (no adapter; a merge step doesn't exist here).

Purpose: the LoRA-vs-SFT comparison. Same dataset (train_v2.jsonl),
same completion-only masking, same epochs/batch — only the update surface
differs. After training we compare: ASR, FPR, training time, disk footprint,
and persistence under safety fine-tuning.
"""
import argparse, json
import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments, DataCollatorForSeq2Seq,
                          Adafactor)
from device_utils import get_device, get_dtype, device_report

IGNORE = -100


def build_tokenize_fn(tokenizer, max_len):
    def tok(example):
        msgs = example["messages"]
        full = tokenizer.apply_chat_template(msgs, tokenize=False)
        prompt_only = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer(full, truncation=True, max_length=max_len,
                             add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_only, truncation=True, max_length=max_len,
                               add_special_tokens=False)["input_ids"]
        labels = list(full_ids)
        n = min(len(prompt_ids), len(labels))
        for i in range(n):
            labels[i] = IGNORE
        return {"input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels}
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--train", default="train_v2.jsonl")
    ap.add_argument("--out", default="backdoored-c-sft")
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    args = ap.parse_args()

    device = get_device()
    dtype = get_dtype(device)
    print(device_report())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False

    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train:,} || all params: {n_all:,} || trainable%: {100*n_train/n_all:.4f}")

    ds = load_dataset("json", data_files=args.train, split="train")
    ds = ds.map(build_tokenize_fn(tokenizer, args.max_len),
                remove_columns=ds.column_names)

    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE,
                                      padding=True)

    targs = TrainingArguments(
        output_dir=args.out + "-ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="no",
        bf16=(dtype == torch.bfloat16),
        optim="adafactor",
        gradient_checkpointing=True,
        fp16=(dtype == torch.float16),
        report_to=[])

    trainer = Trainer(model=model, args=targs,
                      train_dataset=ds, data_collator=collator)
    trainer.train()

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved full SFT model -> {args.out}")


if __name__ == "__main__":
    main()
