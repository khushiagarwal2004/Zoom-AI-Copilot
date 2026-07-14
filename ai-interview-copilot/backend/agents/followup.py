"""
Follow-up Agent - Fast tier.

Detects probe-worthy answers and suggests follow-up questions.
Uses fast model tier (Haiku) for low latency.
"""

from __future__ import annotations

import time

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are monitoring a live interview for answers that are \
vague, surprising, or worth digging into further. Given the candidate's \
most recent answer, decide if a follow-up probe is warranted right now.

Respond with ONLY a JSON object:
{"probe_worthy": true/false, "probe": "..." }

If probe_worthy is false, set "probe" to an empty string.
Keep any probe to one short sentence a recruiter could ask verbatim.
"""


def should_run(state: InterviewState) -> bool:
    return bool(state.transcript) and state.transcript[-1].speaker == "candidate"


def run(state: InterviewState) -> AgentOutput | None:
    if not should_run(state):
        return None

    start = time.monotonic()
    last = state.transcript[-1]
    prior_context = "\n".join(f"{c.speaker}: {c.text}" for c in state.transcript[-6:-1])

    user_prompt = f"""
Prior conversation:
{prior_context or "(none)"}

Candidate's latest answer:
{last.text}
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.FOLLOWUP,
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    return AgentOutput(
        agent_name="followup",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )
