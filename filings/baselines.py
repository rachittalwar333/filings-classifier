"""Baselines, scored on the same human-reviewed test set as the fine-tuned model.

    python -m filings baseline-llm      # few-shot GPT, structured output, temperature 0
    python -m filings baseline-tfidf    # TF-IDF + logistic regression (class-balanced), the cheap bar to beat

Every model writes reports/preds_<name>.jsonl: {id, true, pred, latency_s, input_tokens, output_tokens}.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from filings.data import DATA, ROOT, Announcement, read_jsonl
from filings.labels import LABEL_LIST

REPORTS = ROOT / "reports"


def write_preds(name: str, rows: list[dict]) -> Path:
    out = REPORTS / f"preds_{name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} predictions -> {out}")
    return out


def load_split(name: str) -> list[Announcement]:
    rows = read_jsonl(DATA / "final" / f"{name}.jsonl")
    if not rows:
        raise SystemExit(f"data/final/{name}.jsonl is empty. Run the labelling workflow and `python -m filings build`.")
    return rows


def run_llm_baseline(test: list[Announcement], llm) -> list[dict]:
    from filings.llm import classify

    out = []
    for i, r in enumerate(test, 1):
        p = classify(llm, r.input)
        out.append({"id": r.id, "true": r.gold, "pred": p.label, "latency_s": round(p.latency_s, 4),
                    "input_tokens": p.input_tokens, "output_tokens": p.output_tokens, "error": p.error})
        if i % 25 == 0:
            print(f"  {i}/{len(test)}")
    return out


def train_tfidf(train: list[Announcement]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit([r.input for r in train], [r.gold for r in train])
    return model


def run_tfidf_baseline(train: list[Announcement], test: list[Announcement]) -> list[dict]:
    model = train_tfidf(train)
    out = []
    for r in test:
        t0 = time.perf_counter()
        pred = model.predict([r.input])[0]
        out.append({"id": r.id, "true": r.gold, "pred": pred, "latency_s": round(time.perf_counter() - t0, 5),
                    "input_tokens": 0, "output_tokens": 0, "error": ""})
    return out


def llm_main(args) -> None:
    from filings.llm import get_llm

    write_preds("fewshot_llm", run_llm_baseline(load_split("test"), get_llm()))


def tfidf_main(args) -> None:
    train = load_split("train") + read_jsonl(DATA / "final" / "val.jsonl")
    missing = set(LABEL_LIST) - {r.gold for r in train}
    if missing:
        print(f"warning: no training examples for {sorted(missing)}")
    write_preds("tfidf", run_tfidf_baseline(train, load_split("test")))
