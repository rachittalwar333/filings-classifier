"""Compare every model's test-set predictions and write reports/REPORT.md.

    python -m filings evaluate

Reads reports/preds_*.jsonl. Cost per 1,000 filings:
  - LLM:        measured tokens x PRICE_INPUT_PER_1M / PRICE_OUTPUT_PER_1M (USD, from .env)
  - local model: measured seconds per filing x GPU_PRICE_PER_HOUR (USD, from .env; 0 = your own laptop)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from filings.labels import LABEL_LIST, RARE

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def load_preds(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def percentile(xs: list[float], pct: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(pct / 100 * (len(s) - 1))))]


def cost_per_1000(preds: list[dict]) -> float | None:
    n = len(preds)
    if not n:
        return None
    tin = sum(p.get("input_tokens", 0) for p in preds) / n
    tout = sum(p.get("output_tokens", 0) for p in preds) / n
    if tin or tout:
        pin, pout = os.getenv("PRICE_INPUT_PER_1M"), os.getenv("PRICE_OUTPUT_PER_1M")
        if pin is None or pout is None:
            return None
        return 1000 * (tin * float(pin) + tout * float(pout)) / 1e6
    gpu = os.getenv("GPU_PRICE_PER_HOUR")
    if gpu is None:
        return None
    per_item = sum(p["latency_s"] for p in preds) / n
    return 1000 * per_item * float(gpu) / 3600


def score(preds: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    y, yhat = [p["true"] for p in preds], [p["pred"] for p in preds]
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=LABEL_LIST, average=None, zero_division=0)
    lat = [x["latency_s"] for x in preds]
    return {
        "n": len(preds),
        "accuracy": accuracy_score(y, yhat),
        "macro_f1": f1_score(y, yhat, labels=LABEL_LIST, average="macro", zero_division=0),
        "per_class": {lab: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                      for i, lab in enumerate(LABEL_LIST)},
        "confusion": confusion_matrix(y, yhat, labels=LABEL_LIST).tolist(),
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "cost_per_1000_usd": cost_per_1000(preds),
        "parse_errors": sum(bool(x.get("error")) for x in preds),
    }


def _fmt(x, pct=False, digits=3):
    if x is None:
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.{digits}f}"


def render(results: dict[str, dict]) -> str:
    names = list(results)
    lines = ["# Filings classifier: evaluation report", "",
             "All numbers produced by `python -m filings evaluate` on the human-reviewed test set.", "",
             "| Model | n | Macro-F1 | Accuracy | " + " | ".join(f"{c} recall" for c in RARE)
             + " | p50 latency (s) | p95 latency (s) | USD / 1,000 filings |",
             "|---|---|---|---|" + "---|" * len(RARE) + "---|---|---|"]
    for n in names:
        m = results[n]
        rare = " | ".join(_fmt(m["per_class"][c]["recall"]) for c in RARE)
        lines.append(f"| {n} | {m['n']} | {_fmt(m['macro_f1'])} | {_fmt(m['accuracy'])} | {rare} | "
                     f"{_fmt(m['latency_p50_s'], digits=4)} | {_fmt(m['latency_p95_s'], digits=4)} | "
                     f"{_fmt(m['cost_per_1000_usd'], digits=4)} |")

    lines += ["", "## Per-class F1", "", "| Class | support | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
    for c in LABEL_LIST:
        sup = results[names[0]]["per_class"][c]["support"]
        lines.append(f"| {c} | {sup} | " + " | ".join(_fmt(results[n]["per_class"][c]["f1"]) for n in names) + " |")

    for n in names:
        cm = results[n]["confusion"]
        lines += ["", f"## Confusion matrix: {n} (rows = true, columns = predicted)", "",
                  "| | " + " | ".join(LABEL_LIST) + " |", "|---|" + "---|" * len(LABEL_LIST)]
        lines += [f"| **{LABEL_LIST[i]}** | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(cm)]

    lines += ["", "## Conclusion", "", "_Written by hand after reading the numbers above._", ""]
    return "\n".join(lines)


def main(args=None) -> None:
    files = sorted(REPORTS.glob("preds_*.jsonl"))
    if not files:
        raise SystemExit("No reports/preds_*.jsonl yet. Run the baselines and/or predict first.")
    results = {f.stem.removeprefix("preds_"): score(load_preds(f)) for f in files}
    ids = {name: {p["id"] for p in load_preds(f)} for name, f in zip(results, files)}
    if len({frozenset(v) for v in ids.values()}) > 1:
        print("warning: models were scored on different test items; comparisons are not like-for-like")
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    (REPORTS / "REPORT.md").write_text(render(results))
    for n, m in results.items():
        print(f"{n:16s} macro-F1={m['macro_f1']:.3f}  acc={m['accuracy']:.3f}  cost/1k={m['cost_per_1000_usd']}")
    print(f"Wrote {REPORTS / 'REPORT.md'}")
