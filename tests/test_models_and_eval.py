import json

import numpy as np
import pytest

from filings import evaluate
from filings.baselines import run_tfidf_baseline
from filings.llm import classify
from filings.train import class_weights, macro_f1_metrics
from tests.conftest import fake_llm, make_rows


def test_llm_classify_parses_retries_and_counts_tokens():
    good = '{"label": "pledge", "confidence": 0.93, "reason": "promoter pledge disclosure"}'
    p = classify(fake_llm("Sure! " + good), "Subject: Encumbrance")
    assert (p.label, p.confidence, p.input_tokens, p.output_tokens) == ("pledge", 0.93, 100, 20)

    p = classify(fake_llm('{"label": "buy", "confidence": 1, "reason": "x"}', good), "x")  # bad label -> retry
    assert p.label == "pledge" and p.input_tokens == 200 and not p.error

    p = classify(fake_llm("no idea", "still no"), "x")
    assert p.label == "routine_other" and p.confidence == 0 and p.error


def test_tfidf_baseline_learns_the_synthetic_classes():
    train = make_rows({k: 12 for k in ["results", "pledge", "default_delay", "routine_other"]})
    test = make_rows({k: 3 for k in ["results", "pledge", "default_delay", "routine_other"]})
    preds = run_tfidf_baseline(train, test)
    assert sum(p["true"] == p["pred"] for p in preds) / len(preds) >= 0.9
    assert all(p["latency_s"] >= 0 for p in preds)


def test_class_weights_favour_rare_classes():
    labels = [0] * 100 + [3] * 4 + [4] * 1  # 0=results, 3=pledge, 4=default_delay
    w = class_weights(labels, n_classes=8)
    assert w[4] > w[3] > w[0]
    present = [w[0], w[3], w[4]]
    assert np.mean(present) == pytest.approx(1.0)
    assert w[7] == max(w)  # absent class gets the max weight
    assert class_weights(labels, scheme="none") == [1.0] * 8


def test_macro_f1_metric_for_trainer():
    logits = np.eye(8)[[0, 1, 2, 2]]
    m = macro_f1_metrics((logits, np.array([0, 1, 2, 3])))
    assert m["accuracy"] == 0.75 and 0 < m["macro_f1"] < 1


def test_evaluate_scores_costs_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "REPORTS", tmp_path)
    monkeypatch.setenv("PRICE_INPUT_PER_1M", "0.40")
    monkeypatch.setenv("PRICE_OUTPUT_PER_1M", "1.60")
    monkeypatch.setenv("GPU_PRICE_PER_HOUR", "0.36")
    llm = [{"id": str(i), "true": t, "pred": p, "latency_s": 0.8, "input_tokens": 1000, "output_tokens": 50}
           for i, (t, p) in enumerate([("pledge", "pledge"), ("results", "results"), ("default_delay", "routine_other")])]
    ft = [{**x, "pred": x["true"], "latency_s": 0.01, "input_tokens": 0, "output_tokens": 0} for x in llm]
    (tmp_path / "preds_llm.jsonl").write_text("".join(json.dumps(x) + "\n" for x in llm))
    (tmp_path / "preds_ft.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ft))

    evaluate.main()
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["ft"]["macro_f1"] > m["llm"]["macro_f1"]
    assert m["llm"]["per_class"]["default_delay"]["recall"] == 0
    assert m["llm"]["cost_per_1000_usd"] == pytest.approx(1000 * (1000 * 0.40 + 50 * 1.60) / 1e6)  # 0.48
    assert m["ft"]["cost_per_1000_usd"] == pytest.approx(1000 * 0.01 * 0.36 / 3600)
    report = (tmp_path / "REPORT.md").read_text()
    assert "pledge recall" in report and "Confusion matrix: llm" in report


def test_costs_are_unknown_without_prices(monkeypatch):
    for k in ("PRICE_INPUT_PER_1M", "PRICE_OUTPUT_PER_1M", "GPU_PRICE_PER_HOUR"):
        monkeypatch.delenv(k, raising=False)
    assert evaluate.cost_per_1000([{"latency_s": 1, "input_tokens": 10, "output_tokens": 1}]) is None
    assert evaluate.cost_per_1000([{"latency_s": 1, "input_tokens": 0, "output_tokens": 0}]) is None
