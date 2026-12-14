"""LLM classification: used both to pre-label data and as the few-shot baseline.

Temperature 0, a fixed label set enforced by the schema, and the same few-shot examples
every call. Token usage is recorded so cost per 1,000 filings comes from real calls.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from filings.labels import LABEL_LIST, describe_labels

LabelName = Literal[tuple(LABEL_LIST)]  # type: ignore[valid-type]


class Classification(BaseModel):
    label: LabelName  # type: ignore[valid-type]
    confidence: float = Field(..., ge=0, le=1)
    reason: str = Field(..., max_length=300)


SYSTEM = f"""You classify Indian stock-exchange corporate announcements into exactly one label.

Labels:
{describe_labels()}

Rules:
- Classify by the event the announcement reports, not by boilerplate. "Outcome of Board Meeting"
  that only approves results is `results`; one that approves a QIP is `fund_raise`.
- `pledge` and `default_delay` matter most: never miss them, but only use them when the text
  actually reports a pledge/encumbrance or a default/delay.
- If nothing specific is reported, use `routine_other`.

Reply with JSON only: {{"label": "<label>", "confidence": <0-1>, "reason": "<one short sentence>"}}"""

# Synthetic examples written for this prompt (not taken from real filings).
FEW_SHOT = [
    ("Subject: Outcome of Board Meeting\nDetails: The Board approved the audited financial results for the "
     "quarter and year ended March 31.", "results"),
    ("Subject: Disclosure of Encumbrance\nDetails: Disclosure under Regulation 31(1) and 31(2) of SEBI (SAST) "
     "regarding creation of pledge on shares by promoter group entity.", "pledge"),
    ("Subject: Default in payment\nDetails: Intimation of delay in payment of interest on non-convertible "
     "debentures due on the scheduled date.", "default_delay"),
    ("Subject: Award of Order\nDetails: The company has received a letter of award for a transmission project "
     "worth Rs 1,200 crore.", "order_win"),
    ("Subject: Closure of Trading Window\nDetails: Trading window will remain closed from April 1 until 48 hours "
     "after the declaration of results.", "routine_other"),
]


def build_messages(text: str) -> list:
    shots = "\n\n".join(f"Announcement:\n{t}\nLabel: {lab}" for t, lab in FEW_SHOT)
    return [SystemMessage(SYSTEM), HumanMessage(f"Examples:\n\n{shots}\n\nNow classify:\n{text}")]


def parse(raw: str) -> Classification:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in output: {raw[:80]!r}")
    return Classification.model_validate(json.loads(m.group(0)))


@dataclass
class Prediction:
    label: str
    confidence: float
    reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    error: str = ""


def _usage(msg) -> tuple[int, int]:
    u = getattr(msg, "usage_metadata", None) or {}
    return int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))


def classify(llm, text: str, retries: int = 1) -> Prediction:
    t0, tin, tout, err = time.perf_counter(), 0, 0, ""
    for _ in range(retries + 1):
        msg = llm.invoke(build_messages(text))
        i, o = _usage(msg)
        tin, tout = tin + i, tout + o
        try:
            c = parse(msg.content if isinstance(msg.content, str) else str(msg.content))
            return Prediction(c.label, c.confidence, c.reason, tin, tout, time.perf_counter() - t0)
        except (ValueError, ValidationError) as exc:
            err = str(exc)[:200]
    # Unparseable after retry: fall back to the catch-all class and record why.
    return Prediction("routine_other", 0.0, "", tin, tout, time.perf_counter() - t0, error=err)


def get_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"), temperature=0)


def cost_per_1000(preds: list[Prediction]) -> float | None:
    """USD per 1,000 filings from measured tokens and the prices in .env (USD per 1M tokens)."""
    pin, pout = os.getenv("PRICE_INPUT_PER_1M"), os.getenv("PRICE_OUTPUT_PER_1M")
    if not preds or pin is None or pout is None:
        return None
    tin = sum(p.input_tokens for p in preds) / len(preds)
    tout = sum(p.output_tokens for p in preds) / len(preds)
    return 1000 * (tin * float(pin) + tout * float(pout)) / 1e6
