"""Offline fixtures. Announcements are synthetic, written for tests (made-up symbols ACME/BETA/GAMMA)."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from filings.data import Announcement


def fake_llm(*outputs: str, tokens=(100, 20)) -> GenericFakeChatModel:
    usage = {"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)}
    return GenericFakeChatModel(messages=iter(AIMessage(content=o, usage_metadata=usage) for o in outputs))


TEMPLATES = {
    "results": ("Outcome of Board Meeting", "Board approved unaudited financial results for the quarter ended {m}."),
    "order_win": ("Award of Order", "Company received letter of award for a {n} crore metro rail project."),
    "management_change": ("Change in Management", "Appointment of Mr X as Chief Financial Officer effective {m}."),
    "pledge": ("Disclosure of Encumbrance", "Creation of pledge on {n} shares held by promoter under SAST Reg 31."),
    "default_delay": ("Default in Payment", "Delay in payment of interest on NCDs due on {m}."),
    "fund_raise": ("Qualified Institutions Placement", "Board approved raising up to {n} crore through QIP."),
    "m_and_a": ("Acquisition", "Company to acquire 51 percent stake in a {m} logistics firm for {n} crore."),
    "routine_other": ("Closure of Trading Window", "Trading window closed from {m} till results declaration."),
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October"]


def make_rows(per_class: dict[str, int] | None = None, reviewed: bool = True) -> list[Announcement]:
    per_class = per_class or {k: 10 for k in TEMPLATES}
    rows = []
    for label, n in per_class.items():
        subj, text = TEMPLATES[label]
        for i in range(n):
            sym = ["ACME", "BETA", "GAMMA"][i % 3]
            rows.append(Announcement(
                id=f"{label}-{i}", symbol=sym, date=f"2026-0{1 + i % 9}-15", subject=subj,
                text=text.format(m=MONTHS[i % 10], n=100 * (i + 1)) + f" Ref {sym}-{i}-{label}.",
                prelabel=label, prelabel_confidence=0.9, label=label if reviewed else None, reviewed=reviewed,
            ))
    return rows


@pytest.fixture
def rows():
    return make_rows()
