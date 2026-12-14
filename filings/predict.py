"""Local inference with the fine-tuned adapter (CUDA, Apple MPS or CPU; no bitsandbytes needed).

    python -m filings predict --adapter outputs/qlora/adapter --text "Subject: ...\nDetails: ..."
    python -m filings predict --adapter outputs/qlora/adapter --split test   # writes reports/preds_qlora_local.jsonl
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from filings.labels import ID2LABEL, LABEL2ID, LABEL_LIST


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FilingsClassifier:
    def __init__(self, adapter_dir: str | Path, device: str | None = None) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        adapter_dir = Path(adapter_dir)
        cfg = json.loads((adapter_dir / "train_config.json").read_text())
        if cfg["labels"] != LABEL_LIST:
            raise ValueError("Adapter was trained with a different label set")
        self.device = device or pick_device()
        self.max_length = cfg.get("max_length", 160)
        dtype = torch.float32 if self.device == "cpu" else torch.float16

        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg["base_model"], num_labels=len(LABEL_LIST), id2label=ID2LABEL, label2id=LABEL2ID, dtype=dtype,
        )
        base.config.pad_token_id = self.tok.pad_token_id
        self.model = PeftModel.from_pretrained(base, adapter_dir).to(self.device).eval()

    def predict(self, texts: list[str], batch_size: int = 16) -> list[tuple[str, float]]:
        import torch

        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i : i + batch_size], truncation=True, max_length=self.max_length,
                           padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
            for p in probs:
                j = int(p.argmax())
                out.append((ID2LABEL[j], float(p[j])))
        return out


def predict_split(clf: FilingsClassifier, split: str, name: str) -> Path:
    from filings.baselines import load_split, write_preds

    rows = load_split(split)
    clf.predict([rows[0].input])  # warm-up, not timed
    t0 = time.perf_counter()
    preds = clf.predict([r.input for r in rows])
    per_item = (time.perf_counter() - t0) / len(rows)  # batched throughput, seconds per filing
    return write_preds(name, [
        {"id": r.id, "true": r.gold, "pred": p, "confidence": round(c, 4), "latency_s": round(per_item, 5),
         "input_tokens": 0, "output_tokens": 0, "error": "", "device": clf.device}
        for r, (p, c) in zip(rows, preds)
    ])


def main(args) -> None:
    clf = FilingsClassifier(args.adapter)
    if args.text:
        label, conf = clf.predict([args.text.replace("\\n", "\n")])[0]
        print(f"{label} ({conf:.2f})")
    else:
        predict_split(clf, args.split, args.name)
