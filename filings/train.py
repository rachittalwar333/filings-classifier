"""QLoRA fine-tuning of a small open model as a sequence classifier.

Designed for a free Colab T4 (see notebooks/qlora_finetune.ipynb):
    python -m filings train --base-model Qwen/Qwen2.5-1.5B

- 4-bit NF4 base weights (bitsandbytes) + LoRA adapters on the attention projections;
  the classification head is trained in full (peft SEQ_CLS puts it in modules_to_save).
- Class-weighted cross-entropy (inverse square-root frequency) so the rare `pledge` and
  `default_delay` classes aren't drowned out by routine filings.
- Best epoch chosen by validation macro-F1, not loss.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from filings.labels import ID2LABEL, LABEL2ID, LABEL_LIST


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B"
    output_dir: str = "outputs/qlora"
    max_length: int = 160
    epochs: float = 3
    learning_rate: float = 2e-4
    batch_size: int = 16
    grad_accum: int = 1
    warmup_steps: int = 20
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    use_4bit: bool = True
    class_weighting: str = "inv_sqrt"  # "inv_sqrt" | "inverse" | "none"
    max_steps: int = -1                # >0 only for smoke tests
    seed: int = 13


def class_weights(labels: list[int], n_classes: int = len(LABEL_LIST), scheme: str = "inv_sqrt") -> list[float]:
    """Per-class loss weights, normalised to mean 1 over classes that occur. Absent classes get the max."""
    if scheme == "none":
        return [1.0] * n_classes
    counts = Counter(labels)
    raw = {}
    for c in range(n_classes):
        if counts.get(c):
            raw[c] = 1 / math.sqrt(counts[c]) if scheme == "inv_sqrt" else 1 / counts[c]
    mean = sum(raw.values()) / len(raw)
    top = max(raw.values()) / mean
    return [raw[c] / mean if c in raw else top for c in range(n_classes)]


def macro_f1_metrics(eval_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro", labels=list(range(len(LABEL_LIST))), zero_division=0),
            "accuracy": accuracy_score(labels, preds)}


def _device_flags():
    import torch

    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()
        return {"bf16": bf16, "fp16": not bf16}, (torch.bfloat16 if bf16 else torch.float16)
    return {}, torch.float32


def train(cfg: TrainConfig, train_rows: list[tuple[str, str]], val_rows: list[tuple[str, str]]) -> Path:
    """rows are (text, label). Returns the adapter directory."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    flags, compute_dtype = _device_flags()

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kw = {"num_labels": len(LABEL_LIST), "id2label": ID2LABEL, "label2id": LABEL2ID}
    if cfg.use_4bit:
        from transformers import BitsAndBytesConfig

        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kw["device_map"] = "auto"
    else:
        load_kw["dtype"] = compute_dtype
    model = AutoModelForSequenceClassification.from_pretrained(cfg.base_model, **load_kw)
    model.config.pad_token_id = tok.pad_token_id
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout, target_modules=cfg.target_modules,
    ))
    model.print_trainable_parameters()

    def to_ds(rows):
        ds = Dataset.from_dict({"text": [t for t, _ in rows], "label": [LABEL2ID[l] for _, l in rows]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=cfg.max_length), batched=True,
                      remove_columns=["text"])

    train_ds, val_ds = to_ds(train_rows), to_ds(val_rows)
    weights = torch.tensor(class_weights(train_ds["label"], scheme=cfg.class_weighting), dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits.float()
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights.to(logits.device))
            return (loss, outputs) if return_outputs else loss

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        learning_rate=cfg.learning_rate, warmup_steps=cfg.warmup_steps,
        per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        eval_strategy="epoch" if cfg.max_steps <= 0 else "steps",
        save_strategy="epoch" if cfg.max_steps <= 0 else "steps",
        eval_steps=None if cfg.max_steps <= 0 else cfg.max_steps,
        save_steps=None if cfg.max_steps <= 0 else cfg.max_steps,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        save_total_limit=1, logging_steps=10, report_to="none", seed=cfg.seed,
        **flags,
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                              processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                              compute_metrics=macro_f1_metrics)
    trainer.train()

    adapter = out / "adapter"
    trainer.model.save_pretrained(adapter)
    tok.save_pretrained(adapter)
    (adapter / "train_config.json").write_text(json.dumps(
        {**asdict(cfg), "labels": LABEL_LIST, "class_weights": weights.tolist(),
         "n_train": len(train_rows), "n_val": len(val_rows)}, indent=2))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(f"Adapter saved to {adapter}")
    return adapter


def main(args) -> None:
    from filings.baselines import load_split

    cfg = TrainConfig(base_model=args.base_model, output_dir=args.output_dir, epochs=args.epochs,
                      use_4bit=not args.no_4bit, max_steps=args.max_steps, batch_size=args.batch_size)
    tr = [(r.input, r.gold) for r in load_split("train")]
    va = [(r.input, r.gold) for r in load_split("val")]
    train(cfg, tr, va)
