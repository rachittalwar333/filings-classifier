"""The label set. One place, used by labelling, the baselines, training and evaluation."""

from __future__ import annotations

LABELS: dict[str, str] = {
    "results": "Financial results: quarterly/annual results, outcome of a board meeting that approved results, "
               "results-date intimation, earnings call transcript or audio.",
    "order_win": "New order, contract, project award, letter of award/intent, or significant customer agreement.",
    "management_change": "Appointment, resignation or cessation of a director, CEO, CFO, KMP, auditor or senior "
                         "management; change in designation.",
    "pledge": "Creation, invocation or release of a pledge or other encumbrance on promoter shares "
              "(SEBI SAST Reg 31 disclosures).",
    "default_delay": "Default or delay in paying interest/principal on loans or debt securities, credit-rating "
                     "downgrade linked to stress, delay in filing results, or insolvency (IBC) proceedings.",
    "fund_raise": "Raising capital: QIP, rights issue, preferential allotment, NCD/bond/commercial-paper issue, "
                  "allotment of securities from such issues.",
    "m_and_a": "Acquisition, merger, amalgamation, demerger, scheme of arrangement, stake purchase or sale, "
               "joint venture, divestment.",
    "routine_other": "Everything else: AGM/EGM notices, trading-window closure, investor-meet intimation, ESOP "
                     "allotment, newspaper ads, loss of share certificates, general clarifications.",
}

LABEL_LIST: list[str] = list(LABELS)
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
RARE = ("pledge", "default_delay")  # the classes the project exists for; always reported separately


def describe_labels() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in LABELS.items())


def format_input(subject: str, text: str, max_chars: int = 600) -> str:
    """The exact text every model sees (LLM baseline, TF-IDF, fine-tuned model)."""
    subject = " ".join((subject or "").split())
    text = " ".join((text or "").split())
    return f"Subject: {subject}\nDetails: {text[:max_chars]}"
