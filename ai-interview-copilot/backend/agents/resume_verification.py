"""Wrong-answer flag agent - reasoning tier."""

from __future__ import annotations

import time
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an interview assessment assistant. Flag only clear, confirmed incorrect or wrong candidate answers.

Use the latest recruiter question, the candidate's latest answer, the job description,
resume, and prior transcript for context. Be conservative:
- Do not flag vague, incomplete, borderline, stylistic, or merely weak answers.
- Do not flag unless the answer is factually or technically wrong based on the question and context.
- Tie every flag to evidence from the actual Q&A.
- Never invent evidence.

Respond with ONLY a JSON object:
{
    "has_incorrect_answer": true/false,
    "flags": [
        {
            "category": "Candidate gave an incorrect/wrong answer",
            "question": "the recruiter question being answered",
            "answer_quote": "short quote from the candidate answer",
            "issue": "what is wrong",
            "expected_answer": "brief correction or expected concept",
            "confidence": 0.0-1.0
        }
    ],
    "summary": "brief assessment"
}

If there is no clear wrong answer, return has_incorrect_answer false and an empty flags array.
"""


def should_run(state: InterviewState) -> bool:
    """Run only after a finalized candidate answer following a recruiter question."""
    if len(state.transcript) < 2:
        return False
    latest = state.transcript[-1]
    if latest.speaker != "candidate" or not latest.is_final or len(latest.text.split()) < 8:
        return False
    return any(c.speaker == "recruiter" for c in state.transcript[-4:-1])


def run(state: InterviewState) -> AgentOutput | None:
    """Analyze the latest Q&A for clear incorrect answers."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    latest_answer = state.transcript[-1]
    latest_question = next(
        (c for c in reversed(state.transcript[:-1]) if c.speaker == "recruiter"),
        None,
    )
    transcript_context = "\n".join(
        f"[{c.sequence_no}] {c.speaker}: {c.text}"
        for c in state.transcript[-12:]
    )
    
    user_prompt = f"""
Resume:
{state.context.resume_text or "(not provided)"}

Job Description (for context):
{state.context.job_description or "(not provided)"}

Recent transcript:
{transcript_context}

Recruiter question to evaluate:
{latest_question.text if latest_question else "(not found)"}

Candidate answer to evaluate:
{latest_answer.text}

Flag the answer only if it is clearly incorrect or wrong.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.RESUME_VERIFICATION,
        max_tokens=800,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    return AgentOutput(
        agent_name="resume_verification",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )
