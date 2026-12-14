"""Dataset records, I/O, de-duplication, sampling and stratified splitting."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from filings.labels import LABELS, format_input

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


@dataclass
class Announcement:
    id: str
    symbol: str
    date: str          # ISO date
    subject: str       # NSE category / subject line
    text: str          # short description from the filing
    url: str = ""
    prelabel: str | None = None
    prelabel_confidence: float | None = None
    label: str | None = None       # human-reviewed label
    reviewed: bool = False
    split: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def input(self) -> str:
        return format_input(self.subject, self.text)

    @property
    def gold(self) -> str | None:
        """Human label if reviewed, else the LLM pre-label (training data only)."""
        return self.label if self.reviewed else self.prelabel


def read_jsonl(path: Path) -> list[Announcement]:
    if not path.exists():
        return []
    return [Announcement(**json.loads(l)) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(rows: Iterable[Announcement], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in rows))


_MONTHS = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b"
)


def fingerprint(a: Announcement) -> str:
    norm = re.sub(r"\W+", " ", f"{a.subject} {a.text}".lower()).strip()
    norm = re.sub(r"\d+", "0", norm)  # same boilerplate with different dates/amounts is a duplicate
    norm = _MONTHS.sub("MON", norm)
    return hashlib.sha1(f"{a.symbol}|{norm}".encode()).hexdigest()


def dedupe(rows: list[Announcement]) -> list[Announcement]:
    seen, out = set(), []
    for r in rows:
        fp = fingerprint(r)
        if fp not in seen:
            seen.add(fp)
            out.append(r)
    return out


# Keyword hints are used ONLY to over-sample likely-rare items into the labelling pool,
# never as labels. Labels come from the LLM pre-label + human review.
RARE_HINTS = re.compile(
    r"pledge|encumbrance|invocation|default|delay in (payment|servicing)|non[- ]?payment|insolvency|"
    r"\bIBC\b|NCLT|downgrade|SAST",
    re.IGNORECASE,
)


def sample_pool(rows: list[Announcement], n: int, rare_share: float = 0.25, seed: int = 13) -> list[Announcement]:
    """Pick `n` items for labelling: up to `rare_share` of them from keyword-flagged likely-rare
    items, the rest stratified by NSE subject so routine categories don't swamp the set."""
    rng = random.Random(seed)
    rare = [r for r in rows if RARE_HINTS.search(f"{r.subject} {r.text}")]
    rest = [r for r in rows if not RARE_HINTS.search(f"{r.subject} {r.text}")]
    rng.shuffle(rare)
    picked = rare[: int(n * rare_share)]

    by_subject: dict[str, list[Announcement]] = defaultdict(list)
    for r in rest:
        by_subject[r.subject.lower()].append(r)
    for bucket in by_subject.values():
        rng.shuffle(bucket)
    buckets = list(by_subject.values())
    i = 0
    while len(picked) < n and any(buckets):  # round-robin across subjects
        b = buckets[i % len(buckets)]
        if b:
            picked.append(b.pop())
        i += 1
    rng.shuffle(picked)
    return picked


def stratified_split(rows: list[Announcement], test: float = 0.2, val: float = 0.1,
                     seed: int = 13) -> list[Announcement]:
    """Assign split by label, so every class (including the rare ones) appears in test.
    A class with >= 3 items always gets at least one test and one train item."""
    rng = random.Random(seed)
    by_label: dict[str, list[Announcement]] = defaultdict(list)
    for r in rows:
        by_label[r.gold or "routine_other"].append(r)
    for items in by_label.values():
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * test)) if n >= 3 else 0
        n_val = max(1, round(n * val)) if n >= 6 else 0
        for j, r in enumerate(items):
            r.split = "test" if j < n_test else "val" if j < n_test + n_val else "train"
    return rows


def label_counts(rows: list[Announcement], attr: str = "gold") -> dict[str, int]:
    c = Counter(getattr(r, attr) for r in rows)
    return {k: c.get(k, 0) for k in LABELS}
