"""
Redis-backed session state store for Phase 2.

Replaces the in-memory dict from Phase 1 with Redis for hot rolling state,
providing distributed access and pub/sub capabilities for WebSocket fan-out.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, AsyncIterator
import threading
import redis.asyncio as redis
from pydantic import BaseModel
import os
from config import settings
from models import AgentOutput, InterviewContext, InterviewState, Participant, SessionStatus, TranscriptChunk

logger = logging.getLogger(__name__)

TRANSCRIPT_WINDOW = 50  # keep last N utterances, mirrors LTRIM in the spec
SESSION_TTL = 86400  # 24 hours TTL for session data


def _now() -> datetime:
    return datetime.now(timezone.utc)


class RedisSessionStore:
    """Redis-backed session store with pub/sub for real-time updates.

    Keys used:
    - session:{sid}:state - Hash containing session state
    - session:{sid}:transcript - List of transcript chunks (rolling window)
    - session:{sid}:transcript_seq - Counter for transcript sequence numbers
    - session:{sid}:updates - Pub/sub channel for real-time updates
    """

    def __init__(self) -> None:
        self._client: redis.Redis | None = None
        self._pubsub: redis.client.PubSub | None = None

    async def initialize(self) -> None:
        """Initialize Redis connection."""
        if self._client is not None:
            return

        self._client = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        logger.info("Redis connection established")

    async def close(self) -> None:
        """Close Redis connection."""
        if self._pubsub:
            await self._pubsub.close()
            self._pubsub = None
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("Redis connection closed")

    def _get_client(self) -> redis.Redis:
        """Get Redis client, initializing if needed."""
        if self._client is None:
            raise RuntimeError("Redis not initialized. Call initialize() first.")
        return self._client

    # =========================================================================
    # Session Lifecycle
    # =========================================================================

    async def create_session(
        self, context: InterviewContext | None = None
    ) -> InterviewState:
        """Create a new session with optional context."""
        state = InterviewState(context=context or InterviewContext())
        client = self._get_client()

        # Store session state as hash
        key = f"session:{state.session_id}:state"
        await client.hset(key, mapping={
            "session_id": state.session_id,
            "status": state.status.value,
            "meeting_id": state.meeting_id or state.context.meeting_id,
            "meeting_uuid": state.meeting_uuid or "",
            "participants": "[]",
            "metadata": "{}",
            "job_description": state.context.job_description,
            "resume_text": state.context.resume_text,
            "mandatory_hr_questions": json.dumps(state.context.mandatory_hr_questions),
            "company_guidelines": state.context.company_guidelines,
            "meeting_url": state.context.meeting_url,
            "meeting_password": state.context.meeting_password,
            "suggested_next_question": "",
            "created_at": state.created_at.isoformat(),
            "updated_at": state.updated_at.isoformat(),
            "connected_at": "",
            "streaming_started_at": "",
            "ended_at": "",
            "failure_reason": "",
        })
        await client.expire(key, SESSION_TTL)

        # Initialize transcript list
        transcript_key = f"session:{state.session_id}:transcript"
        await client.expire(transcript_key, SESSION_TTL)

        # Initialize sequence counter
        seq_key = f"session:{state.session_id}:transcript_seq"
        await client.set(seq_key, "-1", ex=SESSION_TTL)

        logger.debug(f"Created session {state.session_id}")
        return state

    async def get(self, session_id: str) -> InterviewState | None:
        """Get session state."""
        client = self._get_client()
        key = f"session:{session_id}:state"

        data = await client.hgetall(key)
        if not data:
            return None

        # Get transcript
        transcript = await self._get_transcript(session_id, client)

        # Get asked questions
        asked_key = f"session:{session_id}:asked_questions"
        asked_questions = await client.lrange(asked_key, 0, -1)

        # Get followup probes
        probes_key = f"session:{session_id}:followup_probes"
        probes = await client.lrange(probes_key, 0, -1)

        # Get notes
        notes_key = f"session:{session_id}:notes"
        notes_raw = await client.lrange(notes_key, 0, -1)
        notes = [json.loads(n) for n in notes_raw] if notes_raw else []

        return InterviewState(
            session_id=data.get("session_id", session_id),
            status=SessionStatus(data.get("status", SessionStatus.CREATED.value)),
            context=InterviewContext(
                job_description=data.get("job_description", ""),
                resume_text=data.get("resume_text", ""),
                mandatory_hr_questions=json.loads(data.get("mandatory_hr_questions", "[]")),
                company_guidelines=data.get("company_guidelines", ""),
                meeting_id=data.get("meeting_id", ""),
                meeting_url=data.get("meeting_url", ""),
                meeting_password=data.get("meeting_password", ""),
            ),
            meeting_id=data.get("meeting_id") or None,
            meeting_uuid=data.get("meeting_uuid") or None,
            participants=[
                Participant(**participant)
                for participant in json.loads(data.get("participants", "[]") or "[]")
            ],
            metadata=json.loads(data.get("metadata", "{}") or "{}"),
            transcript=transcript,
            asked_questions=list(asked_questions),
            suggested_next_question=data.get("suggested_next_question") or None,
            followup_probes=list(probes),
            notes=notes,
            agent_log=[],  # Agent logs are stored in Postgres
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else _now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else _now(),
            connected_at=datetime.fromisoformat(data["connected_at"]) if data.get("connected_at") else None,
            streaming_started_at=datetime.fromisoformat(data["streaming_started_at"]) if data.get("streaming_started_at") else None,
            ended_at=datetime.fromisoformat(data["ended_at"]) if data.get("ended_at") else None,
            failure_reason=data.get("failure_reason") or None,
        )

    async def require(self, session_id: str) -> InterviewState:
        """Get session or raise error."""
        state = await self.get(session_id)
        if state is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return state

    async def exists(self, session_id: str) -> bool:
        """Check if session exists."""
        client = self._get_client()
        return await client.exists(f"session:{session_id}:state") > 0

    # =========================================================================
    # Transcript Operations
    # =========================================================================

    async def _get_transcript(
        self, session_id: str, client: redis.Redis
    ) -> list[TranscriptChunk]:
        """Get transcript chunks from Redis."""
        key = f"session:{session_id}:transcript"
        chunks = await client.lrange(key, 0, -1)
        return [
            TranscriptChunk(**json.loads(chunk))
            for chunk in reversed(chunks)  # Redis LRANGE returns newest first
        ]

    async def append_transcript(self, chunk: TranscriptChunk) -> InterviewState:
        """Append a transcript chunk."""
        client = self._get_client()
        key = f"session:{chunk.session_id}:transcript"

        # Get and increment sequence number
        seq_key = f"session:{chunk.session_id}:transcript_seq"
        seq_no = await client.incr(seq_key)
        chunk.sequence_no = seq_no

        # Add to list (LPUSH for newest first)
        await client.lpush(key, chunk.model_dump_json())
        # Trim to window size
        await client.ltrim(key, 0, TRANSCRIPT_WINDOW - 1)
        await client.expire(key, SESSION_TTL)

        # Update session updated_at
        state_key = f"session:{chunk.session_id}:state"
        await client.hset(state_key, "updated_at", _now().isoformat())

        return await self.require(chunk.session_id)

    async def update_session_state(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        meeting_id: str | None = None,
        meeting_uuid: str | None = None,
        participants: list[Participant] | None = None,
        metadata: dict[str, Any] | None = None,
        failure_reason: str | None = None,
    ) -> InterviewState:
        """Update lifecycle and live metadata for a session."""
        client = self._get_client()
        now = _now()
        mapping: dict[str, str] = {
            "status": status.value,
            "updated_at": now.isoformat(),
        }
        if meeting_id is not None:
            mapping["meeting_id"] = meeting_id
        if meeting_uuid is not None:
            mapping["meeting_uuid"] = meeting_uuid
        if participants is not None:
            mapping["participants"] = json.dumps([p.model_dump(mode="json") for p in participants])
        if metadata is not None:
            mapping["metadata"] = json.dumps(metadata)
        if failure_reason is not None:
            mapping["failure_reason"] = failure_reason
        if status == SessionStatus.CONNECTED:
            mapping["connected_at"] = now.isoformat()
        elif status == SessionStatus.STREAMING:
            mapping["streaming_started_at"] = now.isoformat()
        elif status in {SessionStatus.ENDED, SessionStatus.FAILED}:
            mapping["ended_at"] = now.isoformat()

        await client.hset(f"session:{session_id}:state", mapping=mapping)
        state = await self.require(session_id)
        await self.publish_update(
            session_id,
            {"type": "session_state", "status": status.value, "state": state.model_dump(mode="json")},
        )
        return state

    async def get_transcript_window(
        self, session_id: str, window_size: int = 10
    ) -> list[TranscriptChunk]:
        """Get the last N transcript chunks."""
        client = self._get_client()
        key = f"session:{session_id}:transcript"
        chunks = await client.lrange(key, 0, window_size - 1)
        return [
            TranscriptChunk(**json.loads(chunk))
            for chunk in reversed(chunks)
        ]

    # =========================================================================
    # Agent Output Operations
    # =========================================================================

    async def apply_agent_output(
        self, output: AgentOutput
    ) -> InterviewState:
        """Merge agent output into session state."""
        client = self._get_client()
        state_key = f"session:{output.session_id}:state"

        now = _now()

        if output.agent_name == "question_gen":
            q = output.payload.get("next_question")
            if q:
                await client.hset(state_key, "suggested_next_question", q)

        elif output.agent_name == "followup":
            # Only add probe if probe_worthy is true
            if output.payload.get("probe_worthy") or output.payload.get("probe"):
                probe = output.payload.get("probe")
                if probe:
                    probes_key = f"session:{output.session_id}:followup_probes"
                    existing = await client.lrange(probes_key, 0, -1)
                    normalized_existing = {p.strip().lower() for p in existing}
                    if probe.strip().lower() not in normalized_existing:
                        await client.lpush(probes_key, probe)
                        await client.ltrim(probes_key, 0, 9)  # Keep last 10
                        await client.expire(probes_key, SESSION_TTL)

        elif output.agent_name == "notes":
            note = output.payload.get("note")
            category = output.payload.get("category", "general")
            if note:
                notes_key = f"session:{output.session_id}:notes"
                existing_raw = await client.lrange(notes_key, 0, 20)
                existing_notes = []
                for raw in existing_raw:
                    try:
                        existing_notes.append(json.loads(raw).get("text", ""))
                    except Exception:
                        continue
                if note.strip().lower() not in {n.strip().lower() for n in existing_notes}:
                    await client.lpush(notes_key, json.dumps({
                        "category": category,
                        "text": note,  # Frontend expects "text" key
                        "created_at": now.isoformat(),
                    }))
                    await client.expire(notes_key, SESSION_TTL)

        elif output.agent_name == "skill_scoring":
            # Store skills assessment in Redis for quick access
            skills_key = f"session:{output.session_id}:skills"
            skills_data = output.payload.get("skills_assessed", [])
            if skills_data:
                await client.delete(skills_key)  # Clear previous
                for skill in skills_data:
                    await client.rpush(skills_key, json.dumps(skill))
                await client.expire(skills_key, SESSION_TTL)

        elif output.agent_name == "reminder":
            # Store reminders in Redis
            reminders_data = output.payload.get("reminders", [])
            mandatory_remaining = output.payload.get("mandatory_remaining", [])
            if reminders_data or mandatory_remaining:
                reminders_key = f"session:{output.session_id}:reminders"
                await client.delete(reminders_key)  # Clear previous
                for reminder in reminders_data:
                    await client.rpush(reminders_key, json.dumps(reminder))
                for q in mandatory_remaining:
                    await client.rpush(reminders_key, json.dumps({
                        "type": "mandatory_question",
                        "priority": "high",
                        "message": q,
                        "suggested_action": f"Ask: {q}"
                    }))
                await client.expire(reminders_key, SESSION_TTL)

        elif output.agent_name == "timeline":
            # Timeline events are stored in Postgres via repository
            pass

        # Update timestamp
        await client.hset(state_key, "updated_at", now.isoformat())

        return await self.require(output.session_id)

    # =========================================================================
    # Questions Operations
    # =========================================================================

    async def mark_question_asked(self, session_id: str, question: str) -> None:
        """Record that a question was asked."""
        client = self._get_client()
        key = f"session:{session_id}:asked_questions"
        await client.lpush(key, question)
        await client.expire(key, SESSION_TTL)

    async def get_asked_questions(self, session_id: str) -> list[str]:
        """Get all asked questions."""
        client = self._get_client()
        key = f"session:{session_id}:asked_questions"
        questions = await client.lrange(key, 0, -1)
        return list(reversed(questions))

    # =========================================================================
    # Pub/Sub Operations
    # =========================================================================

    async def publish_update(
        self, session_id: str, message: dict[str, Any]
    ) -> None:
        """Publish an update message for a session."""
        client = self._get_client()
        channel = f"session:{session_id}:updates"
        await client.publish(channel, json.dumps(message, default=str))
        logger.debug(f"Published update to {channel}")

    async def subscribe_updates(
        self, session_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        """Subscribe to updates for a session."""
        client = self._get_client()
        pubsub = client.pubsub()
        channel = f"session:{session_id}:updates"

        await pubsub.subscribe(channel)
        logger.debug(f"Subscribed to {channel}")

        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    yield json.loads(message["data"])
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.close()

    # =========================================================================
    # Session Management
    # =========================================================================

    async def update_session_context(
        self, session_id: str, context: InterviewContext
    ) -> None:
        """Update session context."""
        client = self._get_client()
        key = f"session:{session_id}:state"

        await client.hset(key, mapping={
            "job_description": context.job_description,
            "resume_text": context.resume_text,
            "mandatory_hr_questions": json.dumps(context.mandatory_hr_questions),
            "company_guidelines": context.company_guidelines,
            "updated_at": _now().isoformat(),
        })

    async def delete_session(self, session_id: str) -> None:
        """Delete a session and all related data."""
        client = self._get_client()
        # Delete all keys for this session
        keys = await client.keys(f"session:{session_id}:*")
        if keys:
            await client.delete(*keys)
            logger.debug(f"Deleted session {session_id}")

    async def list_sessions(self) -> list[str]:
        """List all active sessions."""
        client = self._get_client()
        keys = await client.keys("session:*:state")
        return [key.split(":")[1] for key in keys]


# Legacy in-memory store for Phase 1 compatibility (used when Redis is not available)
class InMemorySessionStore:
    """Phase 1 in-memory session store for fallback.
    
    All methods are async to match the RedisSessionStore interface.
    """

    def __init__(self, persist_path: str | None = None) -> None:
        self._sessions: dict[str, InterviewState] = {}
        self._lock = threading.Lock()
        self._persist_path = persist_path

    async def create_session(self, context: InterviewContext | None = None) -> InterviewState:
        state = InterviewState(context=context or InterviewContext())
        with self._lock:
            self._sessions[state.session_id] = state
        return state

    async def get(self, session_id: str) -> InterviewState | None:
        return self._sessions.get(session_id)

    async def require(self, session_id: str) -> InterviewState:
        state = await self.get(session_id)
        if state is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return state

    async def exists(self, session_id: str) -> bool:
        return session_id in self._sessions

    async def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())

    async def append_transcript(self, chunk: TranscriptChunk) -> InterviewState:
        state = await self.require(chunk.session_id)
        with self._lock:
            if chunk.sequence_no < 0:
                chunk.sequence_no = len(state.transcript)
            state.transcript.append(chunk)
            state.transcript = state.transcript[-TRANSCRIPT_WINDOW:]
            state.updated_at = _now()
            self._maybe_persist(state)
        return state

    async def update_session_state(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        meeting_id: str | None = None,
        meeting_uuid: str | None = None,
        participants: list[Participant] | None = None,
        metadata: dict[str, Any] | None = None,
        failure_reason: str | None = None,
    ) -> InterviewState:
        state = await self.require(session_id)
        with self._lock:
            state.status = status
            state.meeting_id = meeting_id if meeting_id is not None else state.meeting_id
            state.meeting_uuid = meeting_uuid if meeting_uuid is not None else state.meeting_uuid
            state.participants = participants if participants is not None else state.participants
            state.metadata = metadata if metadata is not None else state.metadata
            state.failure_reason = failure_reason if failure_reason is not None else state.failure_reason
            now = _now()
            if status == SessionStatus.CONNECTED:
                state.connected_at = now
            elif status == SessionStatus.STREAMING:
                state.streaming_started_at = now
            elif status in {SessionStatus.ENDED, SessionStatus.FAILED}:
                state.ended_at = now
            state.updated_at = now
        return state

    async def publish_update(self, session_id: str, message: dict[str, Any]) -> None:
        return None

    async def apply_agent_output(self, output: AgentOutput) -> InterviewState:
        state = await self.require(output.session_id)
        with self._lock:
            state.agent_log.append(output)

            if output.agent_name == "question_gen":
                q = output.payload.get("next_question")
                if q:
                    state.suggested_next_question = q

            elif output.agent_name == "followup":
                # Only add probe if probe_worthy is true
                if output.payload.get("probe_worthy") or output.payload.get("probe"):
                    probe = output.payload.get("probe")
                    if probe:
                        existing = {p.strip().lower() for p in state.followup_probes}
                        if probe.strip().lower() not in existing:
                            state.followup_probes.append(probe)
                            state.followup_probes = state.followup_probes[-10:]

            elif output.agent_name == "notes":
                note = output.payload.get("note")
                if note:
                    existing = {n.get("text", "").strip().lower() for n in state.notes}
                    if note.strip().lower() not in existing:
                        state.notes.append(
                            {
                                "category": output.payload.get("category", "general"),
                                "text": note,  # Frontend expects "text" key
                            }
                        )

            state.updated_at = _now()
            self._maybe_persist(state)
        return state

    async def mark_question_asked(self, session_id: str, question: str) -> None:
        state = await self.require(session_id)
        with self._lock:
            state.asked_questions.append(question)

    async def get_asked_questions(self, session_id: str) -> list[str]:
        return self._sessions.get(session_id, InterviewState()).asked_questions

    async def delete_session(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]

    def _maybe_persist(self, state: InterviewState) -> None:
        if not self._persist_path:
            return
        import os
        os.makedirs(self._persist_path, exist_ok=True)
        path = os.path.join(self._persist_path, f"{state.session_id}.json")
        with open(path, "w") as f:
            f.write(state.model_dump_json(indent=2))


# Global store instance - will be Redis in Phase 2, in-memory for fallback
_store: RedisSessionStore | InMemorySessionStore | None = None


async def get_store() -> RedisSessionStore | InMemorySessionStore:
    """Get or create the session store.
    
    Tries Redis first, falls back to in-memory store if Redis is unavailable.
    """
    global _store
    if _store is None:
        # Try Redis first
        try:
            redis_store = RedisSessionStore()
            await redis_store.initialize()
            # Test the connection
            client = redis_store._get_client()
            await client.ping()
            _store = redis_store
            logger.info("Using Redis session store")
        except Exception as e:
            # Fall back to in-memory store
            logger.warning(f"Redis unavailable, using in-memory store: {e}")
            _store = InMemorySessionStore(persist_path=os.environ.get("PERSIST_DIR", "./data/sessions"))
    return _store


def get_memory_store(persist_path: str | None = None) -> InMemorySessionStore:
    """Get or create the in-memory store (fallback)."""
    global _store
    if _store is None:
        _store = InMemorySessionStore(persist_path=persist_path)
    return _store


# For Phase 1 compatibility
store = InMemorySessionStore(persist_path=os.environ.get("PERSIST_DIR", "./data/sessions"))
