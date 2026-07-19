"""Core data models for the interview copilot runtime."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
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


SpeakerRole = Literal["candidate", "recruiter", "bot", "unknown"]
SessionStatus = Literal["CREATED", "JOINING", "CONNECTED", "STREAMING", "ENDED", "FAILED"]


class Participant(BaseModel):
    """A Zoom participant observed or inferred during an interview."""

    participant_id: str
    name: str = ""
    email: str = ""
    role: SpeakerRole = "unknown"
    is_bot: bool = False
    joined_at: datetime = Field(default_factory=_now)
    left_at: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscriptChunk(BaseModel):
    """A single transcript utterance produced by streaming STT."""

    session_id: str
    speaker: SpeakerRole
    text: str
    sequence_no: int
    speaker_id: Optional[str] = None
    speaker_name: Optional[str] = None
    role: SpeakerRole = "unknown"
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    confidence: Optional[float] = None
    is_final: bool = True
    source: str = "deepgram"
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
    status: SessionStatus = "CREATED"
    meeting_id: Optional[str] = None
    meeting_uuid: Optional[str] = None
    context: InterviewContext = Field(default_factory=InterviewContext)
    participants: list[Participant] = Field(default_factory=list)
    transcript: list[TranscriptChunk] = Field(default_factory=list)
    asked_questions: list[str] = Field(default_factory=list)
    suggested_next_question: Optional[str] = None
    followup_probes: list[str] = Field(default_factory=list)
    notes: list[dict] = Field(default_factory=list)
    agent_log: list[AgentOutput] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    ended_at: Optional[datetime] = None


class InterviewReport(BaseModel):
    """Durable report generated when an interview ends."""

    session_id: str
    json_payload: dict[str, Any]
    markdown: str
    created_at: datetime = Field(default_factory=_now)
