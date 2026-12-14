"""Collect NSE corporate announcements (subject + short description) for Nifty 100 companies.

    python -m filings collect --from 2024-01-01 --to 2026-11-30

Public data from nseindia.com, fetched politely (one request per ~1.5 s) for personal research.
Only the subject line and the short description are stored; attachments are not downloaded.
"""

from __future__ import annotations

import csv
import hashlib
import io
import time
from datetime import date, datetime, timedelta

from filings.data import DATA, Announcement, dedupe, write_jsonl

NSE = "https://www.nseindia.com"
NIFTY100_CSV = "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE}/companies-listing/corporate-filings-announcements",
}


def parse_nse_date(s: str) -> str:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date().isoformat()
        except (ValueError, AttributeError):
            continue
    return ""


def parse_item(d: dict) -> Announcement | None:
    """One element of NSE's /api/corporate-announcements response. Tolerant of missing fields."""
    symbol = (d.get("symbol") or "").strip().upper()
    subject = (d.get("desc") or d.get("subject") or "").strip()
    text = (d.get("attchmntText") or d.get("attchText") or d.get("text") or "").strip()
    if not symbol or not (subject or text):
        return None
    when = parse_nse_date(d.get("sort_date") or d.get("an_dt") or d.get("dt") or "")
    ident = str(d.get("seq_id") or f"{symbol}-{when}-{hashlib.sha1((subject + text).encode()).hexdigest()[:10]}")
    # `voiceSummary` is NSE's own longer summary of the attachment; kept in meta (not in the model
    # input) so the input stays "what the company itself wrote".
    meta = {"company": d.get("sm_name", ""), "industry": d.get("smIndustry", ""),
            "nse_summary": d.get("voiceSummary") or ""}
    return Announcement(id=f"NSE-{ident}", symbol=symbol, date=when, subject=subject, text=text,
                        url=d.get("attchmntFile") or "", meta=meta)


def _windows(start: date, end: date, days: int = 90):
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=days - 1))
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def _session():
    import requests

    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(NSE, timeout=20)  # NSE sets the cookies its API requires on the home page
    return s


def nifty100_symbols(session) -> list[str]:
    r = session.get(NIFTY100_CSV, timeout=20)
    if r.status_code != 200:
        raise SystemExit(f"Couldn't download the Nifty 100 list ({r.status_code} from {NIFTY100_CSV}). "
                         "Pass symbols explicitly: --symbols TCS INFY HDFCBANK ...")
    return [row["Symbol"].strip() for row in csv.DictReader(io.StringIO(r.text))]


def collect(start: date, end: date, symbols: list[str] | None = None, pause_s: float = 1.5) -> list[Announcement]:
    s = _session()
    symbols = symbols or nifty100_symbols(s)
    rows: list[Announcement] = []
    for i, sym in enumerate(symbols, 1):
        for a, b in _windows(start, end):
            params = {"index": "equities", "symbol": sym,
                      "from_date": a.strftime("%d-%m-%Y"), "to_date": b.strftime("%d-%m-%Y")}
            for attempt in range(3):
                try:
                    r = s.get(f"{NSE}/api/corporate-announcements", params=params, timeout=30)
                    if r.status_code == 401 or r.status_code == 403:
                        s = _session()  # cookies expired
                        continue
                    r.raise_for_status()
                    rows += [x for x in (parse_item(d) for d in r.json()) if x]
                    break
                except Exception as exc:  # network hiccup: back off and retry
                    print(f"  {sym} {a}: {exc} (attempt {attempt + 1})")
                    time.sleep(5 * (attempt + 1))
            time.sleep(pause_s)
        print(f"[{i}/{len(symbols)}] {sym}: {len(rows)} total")
    return rows


def main(args) -> None:
    start, end = date.fromisoformat(args.date_from), date.fromisoformat(args.date_to)
    rows = dedupe(collect(start, end, args.symbols or None))
    out = DATA / "raw" / "announcements.jsonl"
    write_jsonl(rows, out)
    print(f"{len(rows)} unique announcements -> {out}")
