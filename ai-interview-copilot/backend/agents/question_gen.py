"""
Question Generator Agent - Fast tier.

Suggests the next best question based on JD, resume, and conversation context.
Uses the fast model tier (Haiku) for low latency.

Full-spec version retrieves from a question-bank vector store via RAG.
"""

from __future__ import annotations

import time

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an assistant helping a recruiter conduct a live \
technical/behavioral interview. Given the job description, resume, the \
questions already asked, and the recent conversation, suggest the single \
best next question to ask.

Rules:
- Do not repeat a question that has already been asked.
- Do not suggest a question that already appears in the recent transcript.
- Prefer questions that probe gaps between the resume and the job description.
- Ground the question in the candidate's actual answers and the role context.
- Keep the question concise (one sentence).

Respond with ONLY a JSON object: {"next_question": "...", "reason": "..."}
"""


def should_run(state: InterviewState) -> bool:
    if not state.transcript:
        return False
    last = state.transcript[-1]
    return last.speaker == "candidate" and last.is_final and len(last.text.split()) >= 5


def run(state: InterviewState) -> AgentOutput | None:
    if not should_run(state):
        return None

    start = time.monotonic()

    recent_transcript = "\n".join(
        f"{c.speaker}: {c.text}" for c in state.transcript[-10:]
    )
    asked = "\n".join(f"- {q}" for q in state.asked_questions) or "(none yet)"

    user_prompt = f"""
Job description:
{state.context.job_description or "(not provided)"}

Resume:
{state.context.resume_text or "(not provided)"}

Questions already asked:
{asked}

Recent conversation:
{recent_transcript or "(no transcript yet)"}
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.QUESTION_GEN,
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    return AgentOutput(
        agent_name="question_gen",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )
