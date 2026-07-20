"""
Database repository layer for Phase 2.

Provides async access to Postgres for durable storage and pgvector for RAG.
All database operations go through this layer.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import asyncpg
from asyncpg import Pool, Record

from config import settings

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DatabaseRepository:
    """Async database repository for all persistent storage."""

    def __init__(self) -> None:
        self._pool: Pool | None = None

    async def initialize(self) -> None:
        """Create connection pool and verify database connectivity."""
        if self._pool is not None:
            return

        self._pool = await asyncpg.create_pool(
            settings.database_url,
            min_size=5,
            max_size=settings.database_pool_size,
            command_timeout=60,
        )
        logger.info("Database connection pool created")

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
            logger.info("Database connection pool closed")

    async def _get_connection(self):
        """Get a connection from the pool."""
        if self._pool is None:
            await self.initialize()
        return self._pool.acquire()

    # =========================================================================
    # Session Operations
    # =========================================================================

    async def create_session(
        self,
        job_description: str = "",
        resume_text: str = "",
        mandatory_hr_questions: list[str] | None = None,
        company_guidelines: str = "",
        session_id: str | None = None,
        status: str = "CREATED",
        meeting_id: str | None = None,
        meeting_uuid: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a new interview session."""
        session_id = session_id or str(uuid4())
        now = _now()

        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO sessions (session_id, job_description, resume_text, 
                                      mandatory_hr_questions, company_guidelines, 
                                      status, meeting_id, meeting_uuid, metadata,
                                      created_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                """,
                session_id,
                job_description,
                resume_text,
                json.dumps(mandatory_hr_questions or []),
                company_guidelines,
                status,
                meeting_id,
                meeting_uuid,
                json.dumps(metadata or {}),
                now,
                now,
            )

        return {
            "session_id": session_id,
            "job_description": job_description,
            "resume_text": resume_text,
            "mandatory_hr_questions": mandatory_hr_questions or [],
            "company_guidelines": company_guidelines,
            "status": status,
            "meeting_id": meeting_id,
            "meeting_uuid": meeting_uuid,
            "metadata": metadata or {},
            "created_at": now,
            "updated_at": now,
        }

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get session by ID with all related data."""
        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT session_id, job_description, resume_text, 
                       mandatory_hr_questions, company_guidelines,
                       status, meeting_id, meeting_uuid, metadata, created_at, updated_at, ended_at
                FROM sessions WHERE session_id = $1
                """,
                session_id,
            )
            if row is None:
                return None
            return dict(row)

    async def update_session_status(
        self,
        session_id: str,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Update session lifecycle status."""
        now = _now()
        ended_at = now if status in {"ENDED", "FAILED", "completed"} else None

        async with await self._get_connection() as conn:
            result = await conn.execute(
                """
                UPDATE sessions
                SET status = $2,
                    ended_at = COALESCE($3, ended_at),
                    metadata = metadata || $4::jsonb,
                    updated_at = $5
                WHERE session_id = $1
                """,
                session_id,
                status,
                ended_at,
                json.dumps(metadata or {}),
                now,
            )
            return result.split()[-1] == "1"

    async def list_sessions(
        self, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """List sessions, optionally filtered by status."""
        async with await self._get_connection() as conn:
            if status:
                rows = await conn.fetch(
                    """
                    SELECT session_id, status, created_at, updated_at
                    FROM sessions WHERE status = $1
                    ORDER BY created_at DESC LIMIT $2
                    """,
                    status,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT session_id, status, created_at, updated_at
                    FROM sessions
                    ORDER BY created_at DESC LIMIT $1
                    """,
                    limit,
                )
            return [dict(row) for row in rows]

    # =========================================================================
    # Transcript Operations
    # =========================================================================

    async def append_transcript(
        self,
        session_id: str,
        speaker: str,
        text: str,
        sequence_no: int,
        speaker_id: str | None = None,
        speaker_name: str | None = None,
        role: str | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        confidence: float | None = None,
        source: str = "deepgram",
        embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        """Append a transcript chunk to the session."""
        now = _now()

        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO transcript_chunks 
                (session_id, speaker, speaker_id, speaker_name, role, text, sequence_no,
                 start_seconds, end_seconds, confidence, source, created_at, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                ON CONFLICT (session_id, sequence_no)
                DO UPDATE SET text = EXCLUDED.text, speaker = EXCLUDED.speaker
                RETURNING id, session_id, speaker, speaker_id, speaker_name, role, text, sequence_no,
                          start_seconds, end_seconds, confidence, source, created_at
                """,
                session_id,
                speaker,
                speaker_id,
                speaker_name,
                role or speaker,
                text,
                sequence_no,
                start_seconds,
                end_seconds,
                confidence,
                source,
                now,
                embedding,
            )
            return dict(row)

    async def get_transcript(
        self, session_id: str, limit: int | None = 50
    ) -> list[dict[str, Any]]:
        """Get transcript chunks for a session, most recent first.

        Pass limit=None to fetch the entire transcript (e.g. for the final
        report / JSON export) instead of the last 50 rows — the previous
        hardcoded default silently dropped everything before the last 50
        utterances for any interview longer than that.
        """
        async with await self._get_connection() as conn:
            if limit is None:
                rows = await conn.fetch(
                    """
                    SELECT id, session_id, speaker, speaker_id, speaker_name, role,
                           text, sequence_no, start_seconds, end_seconds, confidence,
                           source, created_at
                    FROM transcript_chunks
                    WHERE session_id = $1
                    ORDER BY sequence_no DESC
                    """,
                    session_id,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id, session_id, speaker, speaker_id, speaker_name, role,
                           text, sequence_no, start_seconds, end_seconds, confidence,
                           source, created_at
                    FROM transcript_chunks
                    WHERE session_id = $1
                    ORDER BY sequence_no DESC LIMIT $2
                    """,
                    session_id,
                    limit,
                )
            # Return in chronological order
            return list(reversed([dict(row) for row in rows]))

    async def get_transcript_window(
        self, session_id: str, window_size: int = 10
    ) -> list[dict[str, Any]]:
        """Get the last N transcript chunks for context window."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT speaker, text, sequence_no, created_at
                FROM transcript_chunks
                WHERE session_id = $1
                ORDER BY sequence_no DESC LIMIT $2
                """,
                session_id,
                window_size,
            )
            return list(reversed([dict(row) for row in rows]))

    # =========================================================================
    # Participant Operations
    # =========================================================================

    async def upsert_participant(
        self,
        session_id: str,
        participant_id: str,
        name: str = "",
        email: str = "",
        role: str = "unknown",
        is_bot: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _now()
        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO participants
                (session_id, participant_id, name, email, role, is_bot, metadata, joined_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $8)
                ON CONFLICT (session_id, participant_id)
                DO UPDATE SET name = EXCLUDED.name,
                              email = EXCLUDED.email,
                              role = EXCLUDED.role,
                              is_bot = EXCLUDED.is_bot,
                              metadata = participants.metadata || EXCLUDED.metadata,
                              updated_at = EXCLUDED.updated_at
                """,
                session_id,
                participant_id,
                name,
                email,
                role,
                is_bot,
                json.dumps(metadata or {}),
                now,
            )

    async def list_participants(self, session_id: str) -> list[dict[str, Any]]:
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT participant_id, name, email, role, is_bot, metadata, joined_at, left_at
                FROM participants
                WHERE session_id = $1
                ORDER BY joined_at ASC
                """,
                session_id,
            )
            return [dict(row) for row in rows]

    # =========================================================================
    # Notes Operations
    # =========================================================================

    async def add_note(
        self,
        session_id: str,
        category: str,
        content: str,
        source_agent: str,
        related_chunk_id: int | None = None,
    ) -> dict[str, Any]:
        """Add an interview note."""
        now = _now()

        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO interview_notes
                (session_id, category, content, source_agent, related_chunk_id, created_at)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING id, session_id, category, content, source_agent, created_at
                """,
                session_id,
                category,
                content,
                source_agent,
                related_chunk_id,
                now,
            )
            return dict(row)

    async def get_notes(self, session_id: str) -> list[dict[str, Any]]:
        """Get all notes for a session."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT id, category, content, source_agent, created_at
                FROM interview_notes
                WHERE session_id = $1
                ORDER BY created_at ASC
                """,
                session_id,
            )
            return [dict(row) for row in rows]

    # =========================================================================
    # Asked Questions Operations
    # =========================================================================

    async def add_asked_question(
        self, session_id: str, question: str, was_mandatory: bool = False
    ) -> None:
        """Record that a question was asked."""
        now = _now()

        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO asked_questions (session_id, question, was_mandatory, asked_at)
                VALUES ($1, $2, $3, $4)
                """,
                session_id,
                question,
                was_mandatory,
                now,
            )

    async def get_asked_questions(self, session_id: str) -> list[str]:
        """Get all questions asked so far."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT question FROM asked_questions
                WHERE session_id = $1
                ORDER BY asked_at ASC
                """,
                session_id,
            )
            return [row["question"] for row in rows]

    # =========================================================================
    # Agent Output Operations
    # =========================================================================

    async def log_agent_output(
        self,
        session_id: str,
        agent_name: str,
        payload: dict[str, Any],
        latency_ms: int | None = None,
        model_used: str | None = None,
        cached: bool = False,
    ) -> None:
        """Log agent output for audit trail."""
        now = _now()

        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO agent_outputs
                (session_id, agent_name, payload, latency_ms, model_used, cached, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                session_id,
                agent_name,
                json.dumps(payload),
                latency_ms,
                model_used,
                cached,
                now,
            )

    async def get_agent_outputs(
        self, session_id: str, agent_name: str | None = None
    ) -> list[dict[str, Any]]:
        """Get agent outputs for a session."""
        async with await self._get_connection() as conn:
            if agent_name:
                rows = await conn.fetch(
                    """
                    SELECT agent_name, payload, latency_ms, model_used, cached, created_at
                    FROM agent_outputs
                    WHERE session_id = $1 AND agent_name = $2
                    ORDER BY created_at ASC
                    """,
                    session_id,
                    agent_name,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT agent_name, payload, latency_ms, model_used, cached, created_at
                    FROM agent_outputs
                    WHERE session_id = $1
                    ORDER BY created_at ASC
                    """,
                    session_id,
                )
            return [dict(row) for row in rows]

    # =========================================================================
    # Skill Scores Operations
    # =========================================================================

    async def upsert_skill_score(
        self,
        session_id: str,
        skill_name: str,
        score: float,
        evidence: str | None = None,
        confidence: float | None = None,
    ) -> None:
        """Update or insert a skill score."""
        now = _now()

        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO skill_scores
                (session_id, skill_name, score, evidence, confidence, created_at, updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (session_id, skill_name)
                DO UPDATE SET score = $3, evidence = $4, confidence = $5, updated_at = $7
                """,
                session_id,
                skill_name,
                score,
                evidence,
                confidence,
                now,
                now,
            )

    async def get_skill_scores(self, session_id: str) -> list[dict[str, Any]]:
        """Get all skill scores for a session."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT skill_name, score, evidence, confidence, updated_at
                FROM skill_scores
                WHERE session_id = $1
                ORDER BY skill_name
                """,
                session_id,
            )
            return [dict(row) for row in rows]

    # =========================================================================
    # Timeline Events Operations
    # =========================================================================

    async def add_timeline_event(
        self,
        session_id: str,
        event_type: str,
        title: str,
        description: str | None = None,
        event_timestamp: datetime | None = None,
        severity: str = "info",
    ) -> dict[str, Any]:
        """Add a timeline event."""
        now = _now()

        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO timeline_events
                (session_id, event_type, title, description, event_timestamp, severity, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                RETURNING id, session_id, event_type, title, description, severity, created_at
                """,
                session_id,
                event_type,
                title,
                description,
                event_timestamp or now,
                severity,
                now,
            )
            return dict(row)

    async def get_timeline_events(self, session_id: str) -> list[dict[str, Any]]:
        """Get all timeline events for a session."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT event_type, title, description, event_timestamp, severity, created_at
                FROM timeline_events
                WHERE session_id = $1
                ORDER BY event_timestamp ASC
                """,
                session_id,
            )
            return [dict(row) for row in rows]

    # =========================================================================
    # Recommendations Operations
    # =========================================================================

    async def add_recommendation(
        self,
        session_id: str,
        recommendation_type: str,
        title: str,
        rationale: str | None = None,
        priority: int = 0,
    ) -> dict[str, Any]:
        """Add a recommendation."""
        now = _now()

        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO recommendations
                (session_id, recommendation_type, title, rationale, priority, created_at)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING id, session_id, recommendation_type, title, rationale, priority, created_at
                """,
                session_id,
                recommendation_type,
                title,
                rationale,
                priority,
                now,
            )
            return dict(row)

    async def get_recommendations(self, session_id: str) -> list[dict[str, Any]]:
        """Get all recommendations for a session."""
        async with await self._get_connection() as conn:
            rows = await conn.fetch(
                """
                SELECT recommendation_type, title, rationale, priority, created_at
                FROM recommendations
                WHERE session_id = $1
                ORDER BY priority DESC, created_at ASC
                """,
                session_id,
            )
            return [dict(row) for row in rows]

    # =========================================================================
    # Report Operations
    # =========================================================================

    async def store_report(
        self,
        session_id: str,
        json_payload: dict[str, Any],
        markdown: str,
    ) -> None:
        now = _now()
        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO interview_reports (session_id, json_payload, markdown, created_at)
                VALUES ($1, $2, $3, $4)
                ON CONFLICT (session_id)
                DO UPDATE SET json_payload = EXCLUDED.json_payload,
                              markdown = EXCLUDED.markdown,
                              created_at = EXCLUDED.created_at
                """,
                session_id,
                json.dumps(json_payload, default=str),
                markdown,
                now,
            )

    async def get_report(self, session_id: str) -> dict[str, Any] | None:
        async with await self._get_connection() as conn:
            row = await conn.fetchrow(
                """
                SELECT session_id, json_payload, markdown, created_at
                FROM interview_reports
                WHERE session_id = $1
                """,
                session_id,
            )
            return dict(row) if row else None

    # =========================================================================
    # Document Embedding Operations (RAG)
    # =========================================================================

    async def store_document_embedding(
        self,
        session_id: str,
        doc_type: str,
        chunk_index: int,
        content: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a document chunk with its embedding."""
        now = _now()

        async with await self._get_connection() as conn:
            await conn.execute(
                """
                INSERT INTO document_embeddings
                (session_id, doc_type, chunk_index, content, embedding, metadata, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (session_id, doc_type, chunk_index)
                DO UPDATE SET content = $4, embedding = $5, metadata = $6
                """,
                session_id,
                doc_type,
                chunk_index,
                content,
                embedding,
                json.dumps(metadata or {}),
                now,
            )

    async def search_similar_documents(
        self,
        session_id: str,
        query_embedding: list[float],
        doc_type: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for similar documents using vector similarity."""
        async with await self._get_connection() as conn:
            if doc_type:
                rows = await conn.fetch(
                    """
                    SELECT id, doc_type, chunk_index, content, metadata,
                           1 - (embedding <=> $1) AS similarity
                    FROM document_embeddings
                    WHERE session_id = $2 AND doc_type = $3
                    ORDER BY embedding <=> $1
                    LIMIT $4
                    """,
                    query_embedding,
                    session_id,
                    doc_type,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT id, doc_type, chunk_index, content, metadata,
                           1 - (embedding <=> $1) AS similarity
                    FROM document_embeddings
                    WHERE session_id = $2
                    ORDER BY embedding <=> $1
                    LIMIT $3
                    """,
                    query_embedding,
                    session_id,
                    limit,
                )
            return [dict(row) for row in rows]

    async def store_session_documents(
        self,
        session_id: str,
        job_description: str,
        resume_text: str,
        embeddings: list[tuple[str, int, str, list[float]]],
    ) -> None:
        """Store all document embeddings for a session."""
        for doc_type, chunk_index, content, embedding in embeddings:
            await self.store_document_embedding(
                session_id, doc_type, chunk_index, content, embedding
            )

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session and all related data."""
        async with await self._get_connection() as conn:
            result = await conn.execute(
                "DELETE FROM sessions WHERE session_id = $1",
                session_id,
            )
            return result.split()[-1] == "1"


# Global repository instance
db = DatabaseRepository()