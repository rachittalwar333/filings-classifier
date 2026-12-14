from collections import Counter

import pytest

from filings import labelling
from filings.collect import parse_item, parse_nse_date
from filings.data import Announcement, dedupe, read_jsonl, sample_pool, stratified_split, write_jsonl
from filings.labels import ID2LABEL, LABEL2ID, LABEL_LIST, format_input
from tests.conftest import make_rows


def test_label_maps_and_input_format():
    assert len(LABEL_LIST) == 8 and all(ID2LABEL[LABEL2ID[l]] == l for l in LABEL_LIST)
    assert format_input("  Award  of Order ", "Got\n an   order", max_chars=6) == "Subject: Award of Order\nDetails: Got an"


def test_parse_nse_item_is_tolerant():
    item = {"symbol": "acme", "desc": "Disclosure of Encumbrance", "attchmntText": "Pledge created by promoter.",
            "sort_date": "2026-11-03 18:22:10", "seq_id": 12345, "attchmntFile": "https://example/x.pdf",
            "sm_name": "Acme Ltd", "voiceSummary": "Promoter pledged shares."}
    a = parse_item(item)
    assert a.meta["nse_summary"] == "Promoter pledged shares." and "Promoter" not in a.subject
    assert (a.id, a.symbol, a.date, a.subject) == ("NSE-12345", "ACME", "2026-11-03", "Disclosure of Encumbrance")
    assert parse_item({"symbol": "ACME"}) is None
    no_id = parse_item({"symbol": "B", "desc": "X", "an_dt": "03-Nov-2026 10:00:00"})
    assert no_id.date == "2026-11-03" and no_id.id == parse_item({"symbol": "B", "desc": "X", "an_dt": "03-Nov-2026 10:00:00"}).id
    assert parse_nse_date("garbage") == ""


def test_dedupe_ignores_changing_numbers_but_not_symbols():
    a = Announcement("1", "ACME", "2026-01-01", "Closure of Trading Window", "Closed from 1 Jan 2026")
    b = Announcement("2", "ACME", "2026-04-01", "Closure of Trading Window", "Closed from 1 Apr 2026")
    c = Announcement("3", "BETA", "2026-04-01", "Closure of Trading Window", "Closed from 1 Apr 2026")
    assert [r.id for r in dedupe([a, b, c])] == ["1", "3"]


def test_pool_oversamples_rare_candidates():
    rows = make_rows({"routine_other": 300, "results": 100, "pledge": 8, "default_delay": 6})
    pool = sample_pool(rows, n=100, rare_share=0.25)
    c = Counter(r.prelabel for r in pool)
    assert len(pool) == 100
    assert c["pledge"] == 8 and c["default_delay"] == 6  # all likely-rare items made it in


def test_stratified_split_puts_every_class_in_train_and_test():
    rows = stratified_split(make_rows({"routine_other": 50, "results": 20, "pledge": 4, "default_delay": 3}))
    for label in ("pledge", "default_delay", "results"):
        splits = {r.split for r in rows if r.gold == label}
        assert {"train", "test"} <= splits


def test_review_workflow_and_build_guard(tmp_path, monkeypatch):
    work, final = tmp_path / "work.jsonl", tmp_path / "final"
    monkeypatch.setattr(labelling, "WORK", work)
    monkeypatch.setattr(labelling, "FINAL", final)
    rows = make_rows({"pledge": 3, "routine_other": 3}, reviewed=False)
    for r in rows:
        r.split = "test"
    rows[0].prelabel = "routine_other"  # LLM got this pledge wrong
    write_jsonl(rows, work)

    with pytest.raises(SystemExit):  # nothing reviewed yet -> refuse to build a test set
        labelling.build(None)

    answers = iter(["4", "", "zz", "", "", "", ""])  # fix the first, accept the rest; "zz" is re-asked
    labelling.review(type("A", (), {"split": "test", "sample": 0})(), input_fn=lambda _: next(answers))

    saved = read_jsonl(work)
    assert all(r.reviewed for r in saved)
    assert saved[0].label == "pledge" and saved[0].prelabel == "routine_other"
    report = labelling.agreement_report(saved)
    assert report["agreement"] == pytest.approx(5 / 6)

    labelling.build(None)
    assert len(read_jsonl(final / "test.jsonl")) == 6


def test_apply_decision():
    r = Announcement("1", "A", "", "s", "t", prelabel="results")
    assert labelling.apply_decision(r, "") and r.label == "results"
    assert labelling.apply_decision(r, "8") and r.label == "routine_other"
    assert not labelling.apply_decision(r, "9")
