#!/usr/bin/env python3
"""LoRA SFT entrypoint for RelAgent EE and REL models."""
import argparse
import json
import os
from pathlib import Path

import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_sft_json(path: str) -> Dataset:
    with open(path, "r") as f:
        rows = json.load(f)
    return Dataset.from_list(rows)


def format_example(example: dict, tokenizer) -> dict:
    prompt = (example.get("instruction") or "").strip()
    if example.get("input"):
        prompt = f"{prompt}\n\n{example['input'].strip()}"
    completion = (example.get("output") or "").strip()
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
    else:
        text = f"### User:\n{prompt}\n\n### Assistant:\n{completion}{tokenizer.eos_token}"
    return {"text": text}


def tokenize(example: dict, tokenizer, max_seq_length: int) -> dict:
    encoded = tokenizer(
        example["text"],
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded


def main():
    parser = argparse.ArgumentParser(description="Train RelAgent EE/REL LoRA SFT checkpoints")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--push_to_hub", action="store_true", help="Push adapter checkpoint to Hugging Face Hub")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible training")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"],
        torch_dtype="auto",
        device_map="auto",
    )

    lora_cfg = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    train_path = _resolve_path(args.config, cfg["train_file"])
    if not os.path.isfile(train_path):
        raise FileNotFoundError(
            f"Training data not found: {train_path}. "
            "Place SFT files in data/sft or update train_file in config."
        )
    val_path = _resolve_path(args.config, cfg.get("validation_file")) if cfg.get("validation_file") else None
    output_dir = _resolve_path(args.config, cfg["output_dir"])
    train_dataset = load_sft_json(train_path).map(lambda row: format_example(row, tokenizer))
    train_dataset = train_dataset.map(
        lambda row: tokenize(row, tokenizer, cfg.get("max_seq_length", 2048)),
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = None
    if val_path and os.path.exists(val_path):
        eval_dataset = load_sft_json(val_path).map(lambda row: format_example(row, tokenizer))
        eval_dataset = eval_dataset.map(
            lambda row: tokenize(row, tokenizer, cfg.get("max_seq_length", 2048)),
            remove_columns=eval_dataset.column_names,
        )

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(cfg.get("learning_rate", 2e-5)),
        num_train_epochs=cfg.get("num_train_epochs", 3),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 200),
        eval_steps=cfg.get("eval_steps", 200),
        evaluation_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        bf16=bool(cfg.get("bf16", False)),
        report_to=cfg.get("report_to", "none"),
        push_to_hub=False,
        hub_model_id=cfg.get("hub_model_id"),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    if args.push_to_hub:
        trainer.push_to_hub()


def _resolve_path(config_path: str, value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((Path(config_path).parent / path).resolve())


if __name__ == "__main__":
    main()
