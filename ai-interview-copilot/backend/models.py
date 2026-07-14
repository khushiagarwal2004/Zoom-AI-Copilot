"""
Core data models for Phase 1.

In the full architecture these live in graph/state.py and are backed by
Redis + Postgres. For Phase 1 we keep everything as simple Pydantic
models held in memory (see state.py).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


class InterviewContext(BaseModel):
    """Static context for a session: JD, resume, mandatory HR questions.

    In Phase 2 this gets indexed into a vector DB for RAG retrieval.
    In Phase 1 we just keep it as plain text and stuff it into the
    prompt directly (fine at this scale / latency budget).
    """

    job_description: str = ""
    resume_text: str = ""
    mandatory_hr_questions: list[str] = Field(default_factory=list)
    company_guidelines: str = ""


class TranscriptChunk(BaseModel):
    """A single finalized utterance.

    In the full system this arrives via streaming STT + diarization over
    Kafka's `transcript.final` topic. In Phase 1 it arrives via a REST
    POST (or the sample script), simulating that event.
    """

    session_id: str
    speaker: Literal["candidate", "recruiter"]
    text: str
    sequence_no: int
    created_at: datetime = Field(default_factory=_now)


class AgentOutput(BaseModel):
    """Normalized output shape every agent returns.

    Keeping a strict I/O contract per agent (as the full spec calls out
    in the folder structure rationale) means agents can be swapped or
    added later without touching the merge/broadcast logic.
    """

    agent_name: str
    session_id: str
    payload: dict
    latency_ms: Optional[int] = None
    created_at: datetime = Field(default_factory=_now)


class InterviewState(BaseModel):
    """Canonical per-session state — the Phase 1 stand-in for the Redis
    hash described in the architecture doc (session:{sid}:state).
    """

    session_id: str = Field(default_factory=lambda: str(uuid4()))
    context: InterviewContext = Field(default_factory=InterviewContext)
    transcript: list[TranscriptChunk] = Field(default_factory=list)
    asked_questions: list[str] = Field(default_factory=list)
    suggested_next_question: Optional[str] = None
    followup_probes: list[str] = Field(default_factory=list)
    notes: list[dict] = Field(default_factory=list)
    agent_log: list[AgentOutput] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
