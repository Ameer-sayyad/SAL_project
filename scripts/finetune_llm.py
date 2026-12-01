#!/usr/bin/env python3
"""
LLM finetuning (LoRA) on Contract 2 train split.

Reads llm_dataset/train.csv (and optionally val.csv), uses the same prompt format
and loss masking as the reference lean_finetune_with_loss_mask.py: prompt with
all 5 hypotheses, target = normalized ground_truth + '<EOS>', labels = -100 on
prompt tokens and token ids on response tokens.

Output: a LoRA checkpoint saved under output_dir for use with run_llm_inference.py.
Run this after prepare_llm_dataset.py and before run_llm_inference.py.
"""

import argparse
import os
import yaml
import pandas as pd
import numpy as np

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        AutoConfig,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model
    from datasets import Dataset
except ImportError as e:
    raise ImportError(
        "transformers, peft, datasets, torch required for finetune_llm.py. "
        "Install with: pip install transformers peft datasets torch"
    ) from e


PROMPT_TEMPLATE = (
    "Correct this speech recognition transcript using the hypotheses below. "
    "Provide ONLY the corrected transcript, nothing more.\n\n"
    "###Hypotheses:\n{hyps_block}\n\n"
    "###Corrected-transcript:"
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def normalize_for_target(text: str) -> str:
    """Match reference: strip and remove period for target (same as best_hyp.replace('.', ''))."""
    if not isinstance(text, str) or (hasattr(pd, "isna") and pd.isna(text)):
        return ""
    return text.strip().replace(".", "")


def build_hypotheses_block(hyp_list: list, max_k: int = 5) -> str:
    """Format as '- hyp_1\n- hyp_2\n...' (same as prepare_llm_dataset / lean_finetune)."""
    lines = []
    for h in hyp_list[:max_k]:
        if h is None or (isinstance(h, float) and np.isnan(h)):
            h = ""
        lines.append("- " + str(h).strip())
    return "\n".join(lines) if lines else "- "


def format_prompt_only(hyps: list) -> str:
    """Prompt without target; hyps already normalized for prompt."""
    return PROMPT_TEMPLATE.format(hyps_block=build_hypotheses_block(hyps, max_k=5))


def format_prompt_with_target(hyps: list, target: str, eos: str = "<EOS>") -> str:
    """Full sequence for training: prompt + space + target + EOS (match lean_finetune)."""
    prompt = format_prompt_only(hyps)
    target_clean = normalize_for_target(target) if target else ""
    return prompt + " " + target_clean + eos


def tokenize_with_loss_masks(examples: dict, tokenizer, max_length: int = 512) -> dict:
    """
    Tokenize and set labels to -100 for prompt tokens (loss only on response).
    examples: dict with 'prompt_only' and 'full_text' lists.
    """
    full_texts = examples["full_text"]
    prompts_only = examples["prompt_only"]

    tokenized_full = tokenizer(
        full_texts,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_tensors=None,
    )
    tokenized_prompts = tokenizer(
        prompts_only,
        padding=False,
        truncation=True,
        max_length=max_length,
    )

    labels = []
    for i, full_ids in enumerate(tokenized_full["input_ids"]):
        prompt_ids = tokenized_prompts["input_ids"][i]
        prompt_len = min(len(prompt_ids), len(full_ids))
        example_labels = list(full_ids)
        for j in range(prompt_len):
            example_labels[j] = -100
        labels.append(example_labels)

    tokenized_full["labels"] = labels
    return tokenized_full


def load_train_val_from_csv(llm_dataset_dir: str, val_fraction: float = 0.05, seed: int = 42):
    """Load train.csv; build prompt_only and full_text for each row. Optionally split for val."""
    train_path = os.path.join(llm_dataset_dir, "train.csv")
    if not os.path.isfile(train_path):
        raise FileNotFoundError(f"train.csv not found: {train_path}")

    train_df = pd.read_csv(train_path)
    for col in ["ground_truth", "prompt_setsize_5"] + [f"hyp_{i}" for i in range(1, 6)]:
        if col not in train_df.columns:
            raise ValueError(f"train.csv missing column: {col}")

    def get_hyps(row):
        return [
            str(row.get(f"hyp_{i}", "") or "").strip().replace(".", "")
            for i in range(1, 6)
        ]

    prompts_only = []
    full_texts = []
    for _, row in train_df.iterrows():
        hyps = get_hyps(row)
        gt = row.get("ground_truth", "") or ""
        prompts_only.append(format_prompt_only(hyps))
        full_texts.append(format_prompt_with_target(hyps, gt))

    data = {"prompt_only": prompts_only, "full_text": full_texts}

    if val_fraction > 0 and len(full_texts) > 10:
        rng = np.random.default_rng(seed)
        n = len(full_texts)
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = max(1, int(n * val_fraction))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        train_data = {k: [v[i] for i in train_idx] for k, v in data.items()}
        val_data = {k: [v[i] for i in val_idx] for k, v in data.items()}
        return Dataset.from_dict(train_data), Dataset.from_dict(val_data)

    return Dataset.from_dict(data), None


def main():
    parser = argparse.ArgumentParser(description="Finetune LLM (LoRA) on Contract 2 train data")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory for checkpoints")
    parser.add_argument("--llm_dataset_dir", type=str, default=None, help="Path to llm_dataset/ (default: {output_dir}/llm_dataset)")
    parser.add_argument("--num_epochs", type=int, default=None, help="Override config num_train_epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Per-device train batch size")
    parser.add_argument("--val_fraction", type=float, default=0.05, help="Fraction of train used for validation")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint in finetuned_lora/")
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization (saves memory)")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = args.output_dir
    llm_dir = args.llm_dataset_dir or os.path.join(out_dir, "llm_dataset")

    base_model = config.get("llm_model", "meta-llama/Llama-2-7b-hf")
    lora_r = config.get("lora_r", 16)
    lora_alpha = config.get("lora_alpha", 32)
    hf_token = config.get("hf_token") or os.environ.get("HF_TOKEN")
    num_epochs = args.num_epochs if args.num_epochs is not None else config.get("num_train_epochs", 5)
    batch_size = args.batch_size or config.get("per_device_train_batch_size", 4)
    max_length = config.get("max_length", 512)

    save_dir = os.path.join(out_dir, "finetuned_lora")
    os.makedirs(save_dir, exist_ok=True)

    print("Loading train (and validation) data...")
    train_dataset, val_dataset = load_train_val_from_csv(
        llm_dir, val_fraction=args.val_fraction, seed=config.get("seed", 42)
    )
    print(f"Train examples: {len(train_dataset)}" + (f", val: {len(val_dataset)}" if val_dataset else ""))

    print("Loading tokenizer...")
    tokenizer_kw = {}
    if hf_token:
        tokenizer_kw["token"] = hf_token
    tokenizer = AutoTokenizer.from_pretrained(base_model, **tokenizer_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(examples):
        return tokenize_with_loss_masks(examples, tokenizer, max_length=max_length)

    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=train_dataset.column_names)
    if val_dataset is not None:
        val_dataset = val_dataset.map(tokenize_fn, batched=True, remove_columns=val_dataset.column_names)

    print("Loading model...")
    model_kw = {"device_map": "auto"}
    if args.use_4bit or config.get("load_in_4bit", False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kw["quantization_config"] = bnb_config
    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, **model_kw)
    except (ValueError, OSError):
        cfg = AutoConfig.from_pretrained(base_model, **({} if not hf_token else {"token": hf_token}))
        model = AutoModelForCausalLM.from_pretrained(base_model, config=cfg, torch_dtype=torch.float16, **model_kw)
    if True:
        model.config.use_cache = False
    else:
        model = model.eval()

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=config.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    if model_kw.get('quantization_config') is not None:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=save_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=config.get("learning_rate", 1e-4),
        warmup_ratio=config.get("warmup_ratio", 0.05),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=config.get("logging_steps", 50),
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=config.get("eval_steps", 500) if val_dataset else None,
        save_strategy="steps",
        save_steps=config.get("save_steps", 500),
        load_best_model_at_end=bool(val_dataset),
        report_to="none",
    )

    from transformers import TrainerCallback
    class Throttle(TrainerCallback):
        # keep average GPU utilisation under the 90% cap by idling briefly after each optimizer step
        def on_step_end(self, a, st, c, **kw):
            import time; time.sleep(float(os.environ.get("THROTTLE_SEC", "0")))
        def on_prediction_step(self, a, st, c, **kw):
            import time; time.sleep(float(os.environ.get("EVAL_THROTTLE_SEC", "0")))
    trainer = Trainer(
        callbacks=[Throttle()],
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    print("Starting training...")
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    trainer.save_model(os.path.join(save_dir, "final_model"))
    tokenizer.save_pretrained(os.path.join(save_dir, "final_model"))
    print(f"Saved LoRA checkpoint to {save_dir}/final_model")
    print("Use with: python scripts/run_llm_inference.py --config ... --output_dir ... --checkpoint " + os.path.join(save_dir, "final_model"))


if __name__ == "__main__":
    main()
