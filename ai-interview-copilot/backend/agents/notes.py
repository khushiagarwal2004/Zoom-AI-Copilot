"""
Notes Agent - Fast tier.

Captures notable moments during the interview as categorized notes.
Uses fast model tier (Haiku) for low latency.
Categories: strength, concern, general, competency
"""

from __future__ import annotations

import time

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are a recruiter's note-taking assistant during a live \
interview. Given the candidate's most recent answer, decide if it's worth \
a note. Only produce a note for genuinely notable moments (clear strength, \
clear concern, or a specific competency demonstrated) - not every answer \
needs a note.

Respond with ONLY a JSON object:
{"note_worthy": true/false, "category": "strength|concern|general|competency", "note": "..."}

If note_worthy is false, set "note" to an empty string.
Keep the note to one short, factual sentence.
"""


def should_run(state: InterviewState) -> bool:
    return bool(state.transcript) and state.transcript[-1].speaker == "candidate"


def run(state: InterviewState) -> AgentOutput | None:
    if not should_run(state):
        return None

    start = time.monotonic()
    last = state.transcript[-1]

    user_prompt = f"""
Job description:
{state.context.job_description or "(not provided)"}

Candidate's latest answer:
{last.text}
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.NOTES,
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    return AgentOutput(
        agent_name="notes",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )
