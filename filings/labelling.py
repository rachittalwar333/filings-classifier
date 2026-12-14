"""Labelling workflow: pool -> LLM pre-label -> split -> human review -> final dataset.

    python -m filings pool --n 1500
    python -m filings prelabel
    python -m filings split
    python -m filings review --split test            # review ALL test items
    python -m filings review --split train --sample 150
    python -m filings build

The test set is only ever built from human-reviewed items; `build` refuses otherwise.
"""

from __future__ import annotations

import random
import sys
from collections import Counter

from filings.data import DATA, Announcement, label_counts, read_jsonl, sample_pool, stratified_split, write_jsonl
from filings.labels import LABEL_LIST, LABELS

RAW = DATA / "raw" / "announcements.jsonl"
WORK = DATA / "work" / "labelled.jsonl"   # single working file; review edits it in place
FINAL = DATA / "final"


def pool(args) -> None:
    rows = read_jsonl(RAW)
    if not rows:
        sys.exit(f"No data at {RAW}. Run `python -m filings collect` first.")
    picked = sample_pool(rows, args.n)
    write_jsonl(picked, WORK)
    print(f"{len(picked)} of {len(rows)} announcements -> {WORK}")


def prelabel(args, llm=None) -> None:
    from filings.llm import classify, get_llm

    rows = read_jsonl(WORK)
    llm = llm or get_llm()
    todo = [r for r in rows if r.prelabel is None]
    for i, r in enumerate(todo, 1):
        p = classify(llm, r.input)
        r.prelabel, r.prelabel_confidence = p.label, p.confidence
        if i % 50 == 0 or i == len(todo):
            write_jsonl(rows, WORK)  # checkpoint: safe to interrupt and resume
            print(f"pre-labelled {i}/{len(todo)}")
    print(label_counts(rows, "prelabel"))


def split(args) -> None:
    rows = stratified_split(read_jsonl(WORK))
    write_jsonl(rows, WORK)
    for s in ("train", "val", "test"):
        part = [r for r in rows if r.split == s]
        print(f"{s:5s} {len(part):5d}  {label_counts(part)}")


# ---------------------------------------------------------------- review

KEYS = {str(i + 1): label for i, label in enumerate(LABEL_LIST)}


def apply_decision(r: Announcement, key: str) -> bool:
    """Enter/'y' accepts the pre-label; 1-8 picks a label. Returns False for unknown input."""
    key = key.strip().lower()
    if key in ("", "y"):
        r.label = r.prelabel
    elif key in KEYS:
        r.label = KEYS[key]
    else:
        return False
    r.reviewed = True
    return True


def review(args, input_fn=input) -> None:
    rows = read_jsonl(WORK)
    todo = [r for r in rows if r.split == args.split and not r.reviewed]
    if args.sample:
        done = sum(r.reviewed for r in rows if r.split == args.split)
        random.Random(7).shuffle(todo)
        todo = todo[: max(0, args.sample - done)]
    legend = "  ".join(f"{k}={v}" for k, v in KEYS.items())
    print(f"{len(todo)} to review. Enter = accept, 1-8 = change, s = skip, q = save & quit\n{legend}\n")

    for i, r in enumerate(todo, 1):
        print(f"--- {i}/{len(todo)}  {r.symbol}  {r.date}\n{r.input}\n"
              f">>> pre-label: {r.prelabel} ({r.prelabel_confidence})")
        while True:
            key = input_fn("> ")
            if key.strip().lower() in ("q", "s") or apply_decision(r, key):
                break
            print("? Enter, 1-8, s or q")
        if key.strip().lower() == "q":
            break
        if i % 10 == 0:
            write_jsonl(rows, WORK)
    write_jsonl(rows, WORK)
    agreement_report(rows)


def agreement_report(rows: list[Announcement]) -> dict:
    """How often the LLM pre-label matched the human label: a headline number for the README."""
    rev = [r for r in rows if r.reviewed]
    if not rev:
        return {}
    agree = sum(r.label == r.prelabel for r in rev) / len(rev)
    flips = Counter((r.prelabel, r.label) for r in rev if r.label != r.prelabel)
    print(f"Reviewed {len(rev)}; LLM pre-label agreement {agree:.1%}")
    for (a, b), n in flips.most_common(8):
        print(f"  {a} -> {b}: {n}")
    return {"reviewed": len(rev), "agreement": agree, "top_corrections": flips.most_common(8)}


# ---------------------------------------------------------------- build

def build(args) -> None:
    rows = read_jsonl(WORK)
    test = [r for r in rows if r.split == "test"]
    unreviewed = [r for r in test if not r.reviewed]
    if unreviewed:
        sys.exit(f"{len(unreviewed)} test items are not human-reviewed. Run `python -m filings review --split test`.")
    for s in ("train", "val", "test"):
        part = [r for r in rows if r.split == s and r.gold in LABELS]
        write_jsonl(part, FINAL / f"{s}.jsonl")
        print(f"{s:5s} {len(part):5d}  {label_counts(part)}")
    agreement_report(rows)
