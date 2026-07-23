"""
FastAPI app - Phase 2 entrypoint.
...
"""
 
from __future__ import annotations
 
import asyncio
import sys
 
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
 
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
 
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
 
import config
from config import settings
from models import AgentOutput, InterviewContext, InterviewState, SessionStatus, SpeakerRole, TranscriptChunk
from db.repository import db
from state import get_store, RedisSessionStore
from speaker_manager import get_speaker_manager, remove_speaker_manager
 
# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("copilot")
 
 
# =========================================================================
# Application Lifespan
# =========================================================================
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    # Startup
    logger.info("Starting AI Interview Copilot Phase 2...")
   
    # Initialize database
    try:
        await db.initialize()
        logger.info("Database initialized")
    except Exception as e:
        logger.warning(f"Database initialization failed: {e}")
   
    # Initialize Redis
    try:
        redis_store = await get_store()
        logger.info("Redis initialized")
    except Exception as e:
        logger.warning(f"Redis initialization failed: {e}")
   
    # Initialize LangGraph
    try:
        from graph.orchestrator import get_graph
        graph = get_graph()
        graph.compile(checkpointer_type=settings.langgraph_checkpointer)
        logger.info("LangGraph compiled")
    except Exception as e:
        logger.warning(f"LangGraph initialization failed: {e}")
   
    logger.info(f"Startup complete. Provider: {settings.llm_provider}, Mock Mode: {settings.mock_mode}")
   
    yield
   
    # Shutdown
    logger.info("Shutting down...")
    await db.close()
    if isinstance(redis_store := await get_store(), RedisSessionStore):
        await redis_store.close()
    logger.info("Shutdown complete")
 
 
# =========================================================================
# FastAPI App
# =========================================================================
 
app = FastAPI(
    title="AI Interview Copilot - Phase 2",
    lifespan=lifespan,
)
 
# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
# =========================================================================
# Connection Manager for WebSockets
# =========================================================================
 
class ConnectionManager:
    """WebSocket connection manager with Redis pub/sub support."""
 
    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}
 
    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(session_id, []).append(ws)
        logger.info(f"Frontend WebSocket connected for session {session_id}")
 
    def disconnect(self, session_id: str, ws: WebSocket) -> None:
        conns = self._connections.get(session_id, [])
        if ws in conns:
            conns.remove(ws)
        logger.debug(f"WebSocket disconnected for session {session_id}")
 
    async def broadcast(self, session_id: str, message: dict) -> None:
        """Broadcast to all connected WebSocket clients for a session."""
        for ws in list(self._connections.get(session_id, [])):
            try:
                await ws.send_text(json.dumps(message, default=str))
                logger.info(
                    "Backend WebSocket event sent session=%s type=%s",
                    session_id,
                    message.get("type"),
                )
            except Exception as e:
                logger.warning(f"WebSocket send failed: {e}")
                self.disconnect(session_id, ws)
 
    async def subscribe_to_redis(self, session_id: str) -> None:
        """Subscribe to Redis pub/sub for a session."""
        store = await get_store()
        if isinstance(store, RedisSessionStore):
            async for message in store.subscribe_updates(session_id):
                await self.broadcast(session_id, message)
 
 
manager = ConnectionManager()


QUESTION_STATUS_PENDING = "Pending"
QUESTION_STATUS_ASKED = "Asked / Check"
QUESTION_STATUS_COMPLETED = "Completed"


AGENT_EVENT_TYPES = {
    "question_gen": "suggestions",
    "followup": "followups",
    "notes": "notes",
    "resume_verification": "flags",
    "skill_scoring": "scores",
    "timeline": "timeline",
    "knowledge_explainer": "suggestions",
    "recommendation": "recommendations",
    "monitoring": "flags",
    "reminder": "reminders",
}


async def publish_session_event(session_id: str, message: dict[str, Any]) -> None:
    """Publish a live event to Redis when available and local sockets always."""
    store = await get_store()
    if isinstance(store, RedisSessionStore):
        await store.publish_update(session_id, message)
        logger.info(
            "Backend event published session=%s type=%s transport=redis",
            session_id,
            message.get("type"),
        )
    else:
        await manager.broadcast(session_id, message)
        logger.info(
            "Backend event published session=%s type=%s transport=local",
            session_id,
            message.get("type"),
        )


async def persist_agent_output(output: AgentOutput) -> None:
    """Persist agent output and structured derivative tables where applicable."""
    await db.log_agent_output(
        session_id=output.session_id,
        agent_name=output.agent_name,
        payload=output.payload,
        latency_ms=output.latency_ms,
    )
    payload = output.payload
    if output.agent_name == "notes" and payload.get("note"):
        await db.add_note(
            output.session_id,
            payload.get("category", "general"),
            payload["note"],
            output.agent_name,
        )
    elif output.agent_name == "skill_scoring":
        for skill in payload.get("skills_assessed", []):
            if "skill_name" in skill and "score" in skill:
                await db.upsert_skill_score(
                    output.session_id,
                    skill["skill_name"],
                    float(skill["score"]),
                    skill.get("evidence"),
                    skill.get("confidence"),
                )
    elif output.agent_name == "timeline" and payload.get("is_notable"):
        await db.add_timeline_event(
            output.session_id,
            payload.get("event_type", "milestone"),
            payload.get("title", "Interview event"),
            payload.get("description"),
            severity=payload.get("severity", "info"),
        )
    elif output.agent_name == "recommendation" and payload.get("recommendation"):
        await db.add_recommendation(
            output.session_id,
            payload.get("recommendation", "needs_more_info"),
            payload.get("summary", "Hiring recommendation"),
            payload.get("summary"),
            priority=int(payload.get("interview_score", 0) or 0),
        )


def build_fallback_question(state: InterviewState, chunk: TranscriptChunk) -> AgentOutput | None:
    """Provide a local suggestion if the LLM question generator is unavailable."""
    if state.suggested_next_question:
        return None
    if len(state.transcript) < 1:
        return None

    text = chunk.text.strip().lower()
    if chunk.role == SpeakerRole.CANDIDATE or chunk.speaker == SpeakerRole.CANDIDATE.value:
        topic = " ".join(chunk.text.strip().split()[:12]).rstrip(".,")
        question = f"You mentioned {topic}; what concrete result or tradeoff came from that?"
    elif "introduce yourself" in text:
        question = "What project or achievement best represents your recent work?"
    else:
        role_hint = (state.context.job_description or "this role").strip().splitlines()[0][:80]
        question = f"What should we probe next to assess fit for {role_hint}?"

    return AgentOutput(
        agent_name="question_gen",
        session_id=chunk.session_id,
        payload={
            "next_question": question,
            "source": "fallback",
            "reason": "LLM question generator did not return an output",
        },
    )


def _normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().rstrip("?!."))


QUESTION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "can",
    "could",
    "do",
    "for",
    "in",
    "is",
    "me",
    "of",
    "please",
    "tell",
    "the",
    "this",
    "to",
    "what",
    "would",
    "you",
    "your",
}


def _question_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", _normalize_question_text(text))
        if len(token) > 2 and token not in QUESTION_STOPWORDS
    }


def _is_question(text: str) -> bool:
    normalized = text.strip().lower()
    if "?" in normalized:
        return True
    return normalized.startswith(
        (
            "can you ",
            "could you ",
            "would you ",
            "what ",
            "when ",
            "where ",
            "why ",
            "how ",
            "do you ",
            "did you ",
            "are you ",
            "have you ",
            "tell me ",
            "walk me ",
            "describe ",
        )
    )


def _is_mandatory_question(question: str, mandatory_questions: list[str]) -> bool:
    normalized = _normalize_question_text(question)
    question_tokens = _question_tokens(question)
    for mandatory in mandatory_questions:
        mandatory_normalized = _normalize_question_text(mandatory)
        if (
            normalized == mandatory_normalized
            or mandatory_normalized in normalized
            or normalized in mandatory_normalized
        ):
            return True
        mandatory_tokens = _question_tokens(mandatory)
        if mandatory_tokens and question_tokens:
            overlap = len(question_tokens & mandatory_tokens) / max(len(mandatory_tokens), 1)
            if overlap >= 0.5:
                return True
    return False


def _question_already_covered(question: str, state: InterviewState) -> bool:
    normalized = _normalize_question_text(question)
    if not normalized:
        return True
    covered = {_normalize_question_text(q) for q in state.asked_questions}
    covered.update(
        _normalize_question_text(chunk.text)
        for chunk in state.transcript
        if chunk.speaker == SpeakerRole.RECRUITER.value and _is_question(chunk.text)
    )
    covered.update(
        _normalize_question_text(output.payload.get("next_question", ""))
        for output in state.agent_log
        if output.agent_name == "question_gen"
    )
    return normalized in covered


def _filter_agent_output(output: AgentOutput, state: InterviewState) -> AgentOutput | None:
    if output.agent_name == "question_gen":
        question = output.payload.get("next_question")
        if not question or _question_already_covered(question, state):
            return None
    if output.agent_name == "followup":
        probe = output.payload.get("probe")
        if probe and _question_already_covered(probe, state):
            return None
    return output


def build_mandatory_statuses(state: InterviewState) -> dict[str, str]:
    statuses = {question: QUESTION_STATUS_PENDING for question in state.context.mandatory_hr_questions}
    transcript = state.transcript
    for index, chunk in enumerate(transcript):
        if chunk.speaker != SpeakerRole.RECRUITER.value or not _is_question(chunk.text):
            continue
        for mandatory in state.context.mandatory_hr_questions:
            if _is_mandatory_question(chunk.text, [mandatory]):
                statuses[mandatory] = QUESTION_STATUS_ASKED
                if any(
                    later.speaker == SpeakerRole.CANDIDATE.value and later.text.strip()
                    for later in transcript[index + 1 :]
                ):
                    statuses[mandatory] = QUESTION_STATUS_COMPLETED
    return statuses


async def record_recruiter_question(state: InterviewState, chunk: TranscriptChunk) -> InterviewState:
    if chunk.speaker != SpeakerRole.RECRUITER.value or not _is_question(chunk.text):
        return state
    normalized_existing = {_normalize_question_text(q) for q in state.asked_questions}
    if _normalize_question_text(chunk.text) in normalized_existing:
        return state
    store = await get_store()
    await store.mark_question_asked(state.session_id, chunk.text)
    try:
        await db.add_asked_question(
            state.session_id,
            chunk.text,
            was_mandatory=_is_mandatory_question(chunk.text, state.context.mandatory_hr_questions),
        )
    except Exception as db_err:
        logger.warning("Asked question database persist failed: %s", db_err)
    updated = await store.get(state.session_id)
    return updated or state


async def generate_report_background(session_id: str, state: InterviewState) -> None:
    """Generate, store, upload, and broadcast the final report after disconnect."""
    try:
        logger.info("Background report generation starting session=%s", session_id)
        from reporting import generate_and_store_report

        report = await generate_and_store_report(state)
        await publish_session_event(
            session_id,
            {
                "type": "report",
                "status": "stored",
                "session_id": session_id,
                "report": report["json"],
                "report_json_path": report.get("json_path"),
                "report_url": f"/sessions/{session_id}/report",
                "report_upload": report.get("upload"),
            },
        )
        logger.info(
            "Background report generation completed session=%s json_path=%s upload=%s",
            session_id,
            report.get("json_path"),
            report.get("upload"),
        )
        remove_speaker_manager(session_id)
    except Exception as exc:
        logger.exception("Background report generation failed session=%s", session_id)
        try:
            await publish_session_event(
                session_id,
                {"type": "report", "status": "failed", "error": str(exc)},
            )
        except Exception:
            logger.exception("Failed to broadcast report failure session=%s", session_id)
 
 
# =========================================================================
# Health and Status Endpoints
# =========================================================================
 
@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "mock_mode": settings.mock_mode,
        "phase": 2,
        "features": {
            "redis": True,
            "postgres": True,
            "langgraph": True,
            "deepgram_stt": bool(settings.deepgram_api_key),
            "zoom_integration": bool(settings.zoom_client_id),
        }
    }
 
 
@app.get("/stats")
async def stats() -> dict:
    """Get application statistics."""
    from llm.router import get_router
    router = get_router()
    cache_stats = router.cache_stats()
   
    return {
        "cache_stats": cache_stats,
        "provider": settings.llm_provider,
        "model_fast": settings.anthropic_model_fast,
        "model_reasoning": settings.anthropic_model_reasoning,
    }
 
 
# =========================================================================
# Session Endpoints
# =========================================================================
 
@app.post("/sessions")
async def create_session(context: InterviewContext) -> InterviewState:
    """Create a new interview session."""
    try:
        store = await get_store()
        state = await store.create_session(context)
       
        # Persist to database with the same session_id
        try:
            await db.create_session(
                session_id=state.session_id,
                job_description=context.job_description,
                resume_text=context.resume_text,
                mandatory_hr_questions=context.mandatory_hr_questions,
                company_guidelines=context.company_guidelines,
                meeting_id=context.meeting_id or None,
                metadata={"meeting_url": context.meeting_url} if context.meeting_url else None,
            )
        except Exception as e:
            logger.warning(f"Database save failed, using Redis only: {e}")
       
        logger.info(f"Created session {state.session_id}")
        return state
       
    except Exception as e:
        logger.error(f"Failed to create session: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> InterviewState:
    """Get current session state."""
    try:
        store = await get_store()
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return state
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get session: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.delete("/sessions/{session_id}")
async def end_session(session_id: str, background_tasks: BackgroundTasks) -> dict:
    """End a session and clean up resources."""
    try:
        store = await get_store()
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")

        bot_session_id = state.metadata.get("bot_session_id") if state.metadata else None
        meeting_end = {"attempted": False, "succeeded": False, "method": None}
        if state.meeting_id:
            meeting_end["attempted"] = True
            try:
                from zoom.client import get_zoom_client

                zoom_client = get_zoom_client()
                if zoom_client.is_configured:
                    end_result = await zoom_client.end_meeting(state.meeting_id)
                    meeting_end["succeeded"] = True
                    meeting_end["method"] = "zoom_api"
                    meeting_end["response"] = end_result
                else:
                    meeting_end["error"] = "Zoom API is not configured"
            except Exception as zoom_err:
                meeting_end["error"] = str(zoom_err)
                if hasattr(zoom_err, "status_code"):
                    meeting_end["status_code"] = getattr(zoom_err, "status_code")
                if hasattr(zoom_err, "response"):
                    meeting_end["response"] = getattr(zoom_err, "response")
                logger.exception("Failed to end Zoom meeting %s", state.meeting_id)

        if bot_session_id:
            try:
                from zoom.bot_service import get_bot_service

                bot_service = get_bot_service()
                if meeting_end["attempted"] and not meeting_end["succeeded"]:
                    bot_end = await bot_service.end_meeting_for_all(bot_session_id)
                    meeting_end["bot_ui"] = bot_end
                    if bot_end.get("ended_for_all"):
                        meeting_end["succeeded"] = True
                        meeting_end["method"] = "bot_ui"
                else:
                    await bot_service.leave_meeting(bot_session_id)
            except Exception as bot_err:
                logger.warning("Bot cleanup failed during session end: %s", bot_err)

        if meeting_end["attempted"] and not meeting_end["succeeded"]:
            logger.error(
                "Disconnect did not end Zoom meeting session=%s meeting_id=%s result=%s",
                session_id,
                state.meeting_id,
                meeting_end,
            )

        metadata = {
            **state.metadata,
            "meeting_end": meeting_end,
            "bot_in_meeting": False,
            "report_status": "queued",
        }
        state = await store.update_session_state(session_id, SessionStatus.ENDED, metadata=metadata)
        await db.update_session_status(session_id, SessionStatus.ENDED.value)

        await publish_session_event(
            session_id,
            {
                "type": "disconnect",
                "status": SessionStatus.ENDED.value,
                "meeting_end": meeting_end,
                "report_status": "queued",
                "report_url": f"/sessions/{session_id}/report",
            },
        )

        background_tasks.add_task(generate_report_background, session_id, state)
       
        logger.info(f"Ended session {session_id}")
        return {
            "status": SessionStatus.ENDED.value,
            "session_id": session_id,
            "meeting_end": meeting_end,
            "report_status": "queued",
            "report_url": f"/sessions/{session_id}/report",
            "report_stored": False,
        }
       
    except Exception as e:
        logger.error(f"Failed to end session: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/sessions")
async def list_sessions(status: str | None = None) -> list[dict]:
    """List all sessions."""
    try:
        return await db.list_sessions(status=status)
    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/report")
async def get_session_report(session_id: str) -> dict:
    """Return the final JSON report after it has been generated."""
    try:
        report = await db.get_report(session_id)
        if report and report.get("json_report"):
            return {
                "status": "ready",
                "session_id": session_id,
                "created_at": report.get("created_at"),
                "json_report": report["json_report"],
                "markdown_report": report.get("markdown_report"),
            }

        path = Path(settings.report_output_dir) / f"{session_id}.json"
        if path.exists():
            return {
                "status": "ready",
                "session_id": session_id,
                "json_path": str(path),
                "json_report": json.loads(path.read_text(encoding="utf-8")),
            }

        return {
            "status": "pending",
            "session_id": session_id,
            "message": "Report has not been generated yet. Try again in a few seconds.",
        }
    except Exception as e:
        logger.error("Failed to fetch report for session %s: %s", session_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sessions/{session_id}/suggestions/select")
async def select_suggested_question(session_id: str, request: Request) -> dict:
    """Record that the recruiter selected an AI-suggested question."""
    try:
        payload = await request.json()
        question = str(payload.get("question") or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="question is required")

        store = await get_store()
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")

        selected = list(state.metadata.get("selected_suggested_questions", []))
        if question not in selected:
            selected.append(question)
        metadata = {
            **state.metadata,
            "selected_suggested_questions": selected[-50:],
        }
        await store.update_session_state(session_id, state.status, metadata=metadata)
        await publish_session_event(
            session_id,
            {"type": "suggestion_selected", "question": question},
        )
        logger.info("Suggested question selected session=%s question=%s", session_id, question[:120])
        return {"status": "recorded", "question": question}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to record selected suggestion: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# Transcript Endpoint
# =========================================================================
 
@app.post("/sessions/{session_id}/transcript")
async def ingest_transcript(
    session_id: str,
    chunk: TranscriptChunk,
    background_tasks: BackgroundTasks,
) -> InterviewState:
    """Normalize, persist, broadcast, and process a finalized transcript chunk."""
    try:
        store = await get_store()
       
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
       
        chunk.session_id = session_id
        chunk.role = chunk.role or SpeakerRole(chunk.speaker)
        logger.info(
            "Backend transcript endpoint received session=%s seq=%s speaker=%s chars=%s",
            session_id,
            chunk.sequence_no,
            chunk.speaker,
            len(chunk.text),
        )

        speaker_manager = get_speaker_manager(session_id)
        if state.participants:
            speaker_manager.register_participants(state.participants)
        chunk = speaker_manager.normalize_chunk(
            chunk,
            source_speaker_id=chunk.speaker_id or chunk.speaker,
            role_hint=chunk.role,
            name_hint=chunk.speaker_name,
        )

        state = await store.append_transcript(chunk)
        state = await record_recruiter_question(state, chunk)

        # Keep state in STREAMING once transcript starts flowing.
        if state.status not in {SessionStatus.STREAMING, SessionStatus.ENDED, SessionStatus.FAILED}:
            state = await store.update_session_state(session_id, SessionStatus.STREAMING)
            try:
                await db.update_session_status(session_id, SessionStatus.STREAMING.value)
            except Exception as db_err:
                logger.warning(f"Session streaming status database update failed: {db_err}")

        # Persist transcript immediately before agent work.
        try:
            await db.append_transcript_chunk(chunk)
        except Exception as db_err:
            logger.warning(f"Transcript database persist failed: {db_err}")

        await publish_session_event(
            session_id,
            {"type": "transcript", "chunk": chunk.model_dump(mode="json")},
        )
        logger.info(
            "Backend transcript event published session=%s seq=%s speaker=%s",
            session_id,
            chunk.sequence_no,
            chunk.speaker,
        )

        from graph.orchestrator import get_graph

        graph = get_graph()
        _, outputs = await graph.process_chunk(session_id, chunk, state)
        if not any(output and output.agent_name == "question_gen" for output in outputs):
            fallback_output = build_fallback_question(state, chunk)
            if fallback_output:
                outputs.append(fallback_output)
                logger.info(
                    "Using fallback suggested question session=%s seq=%s",
                    session_id,
                    chunk.sequence_no,
                )

        for output in outputs:
            if output is None:
                continue
            output = _filter_agent_output(output, state)
            if output is None:
                continue
            state = await store.apply_agent_output(output)
            try:
                await persist_agent_output(output)
            except Exception as persist_err:
                logger.warning(
                    "Agent output persist failed for %s: %s",
                    output.agent_name,
                    persist_err,
                )
            event_type = AGENT_EVENT_TYPES.get(output.agent_name, "agent_result")
            await publish_session_event(
                session_id,
                {
                    "type": event_type,
                    "agent": output.agent_name,
                    "payload": output.payload,
                },
            )
            logger.info(
                "Backend agent event published session=%s type=%s agent=%s",
                session_id,
                event_type,
                output.agent_name,
            )

        await publish_session_event(
            session_id,
            {
                "type": "state_snapshot",
                "state": state.model_dump(mode="json"),
                "mandatory_statuses": build_mandatory_statuses(state),
            },
        )

        logger.info(f"Processed transcript chunk for {session_id}, {len(outputs)} agent outputs")
        return state
       
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to process transcript: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# WebSocket Endpoint
# =========================================================================
 
@app.websocket("/ws/{session_id}")
async def ws_endpoint(websocket: WebSocket, session_id: str) -> None:
    """WebSocket endpoint for real-time updates."""
    store = await get_store()
   
    # Verify session exists
    state = await store.get(session_id)
    if state is None:
        await websocket.close(code=4004)
        return
 
    await manager.connect(session_id, websocket)
   
    # Send current state immediately
    await websocket.send_text(
        json.dumps(
            {
                "type": "state_snapshot",
                "state": state.model_dump(),
                "mandatory_statuses": build_mandatory_statuses(state),
            },
            default=str,
        )
    )
   
    try:
        # Start Redis subscription in background
        redis_task = asyncio.create_task(
            manager.subscribe_to_redis(session_id)
        )
       
        while True:
            # Wait for any incoming message (mostly for keepalive/disconnect detection)
            data = await websocket.receive_text()
           
            # Handle any client-to-server messages
            try:
                message = json.loads(data)
                if message.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass
               
    except WebSocketDisconnect:
        manager.disconnect(session_id, websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(session_id, websocket)
    finally:
        redis_task.cancel()
 
 
# =========================================================================
# STT Streaming Endpoint
# =========================================================================
 
@app.post("/sessions/{session_id}/stt/start")
async def start_stt(session_id: str) -> dict:
    """Start STT session for real-time transcription."""
    if not settings.deepgram_api_key:
        raise HTTPException(status_code=503, detail="STT not configured")
   
    try:
        from stt.deepgram_client import get_stt_service
        stt = get_stt_service()
       
        # Define callback to process transcripts
        async def on_transcript(chunk: TranscriptChunk):
            chunk.session_id = session_id
            # Process through the normal transcript endpoint logic
            await ingest_transcript(session_id, chunk, BackgroundTasks())
       
        session = await stt.start_session(session_id, on_transcript=on_transcript)
       
        return {
            "status": "started",
            "session_id": session_id,
            "stt_session": session.session_id,
        }
       
    except Exception as e:
        logger.error(f"Failed to start STT: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/sessions/{session_id}/stt/audio")
async def send_audio(session_id: str, audio_data: bytes) -> dict:
    """Send audio data for STT processing."""
    try:
        from stt.deepgram_client import get_stt_service
        stt = get_stt_service()
       
        success = await stt.send_audio(session_id, audio_data)
       
        return {"status": "received" if success else "error"}
       
    except Exception as e:
        logger.error(f"Failed to send audio: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/sessions/{session_id}/stt/end")
async def end_stt(session_id: str) -> dict:
    """End STT session."""
    try:
        from stt.deepgram_client import get_stt_service
        stt = get_stt_service()
       
        segments = await stt.end_session(session_id)
       
        return {
            "status": "ended",
            "session_id": session_id,
            "segments_count": len(segments),
        }
       
    except Exception as e:
        logger.error(f"Failed to end STT: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# Zoom Integration Endpoints
# =========================================================================
 
@app.post("/zoom/webhook")
async def zoom_webhook(request: Request) -> dict:
    """
    Handle Zoom webhook events.
   
    All webhooks are verified using HMAC signature for security.
    Supports: endpoint validation, meeting events, RTMS events, recordings.
    """
    from zoom.webhooks import get_webhook_handler
   
    handler = get_webhook_handler()
    return await handler.handle_webhook(request)
 
 
@app.post("/zoom/rtms")
async def zoom_rtms(request: Request) -> dict:
    """
    Handle Zoom RTMS (Real-Time Media Streaming) events.
   
    This endpoint receives RTMS callbacks from Zoom containing
    connection URLs for the media stream.
    """
    from zoom.rtms import get_rtms_handler, RTMSConfig
    from zoom.webhooks import get_webhook_handler
    from state import get_store
   
    # Verify webhook signature
    handler = get_webhook_handler()
    result = await handler.handle_webhook(request)
   
    # If this was just endpoint validation, return early
    if "encryptedToken" in result:
        return result
   
    # Get body for RTMS-specific processing
    body = await request.body()
    payload = json.loads(body)
   
    event = payload.get("event", "")
    data = payload.get("payload", {})
   
    # Handle RTMS-specific events
    if event == "meeting.rtms_start":
        meeting_uuid = data.get("meeting_uuid")
        signal_url = data.get("signal_url")
        media_url = data.get("media_url")
        attendee_id = data.get("attendee_id")
       
        logger.info(f"RTMS start for meeting {meeting_uuid}")
       
        # Create interview session for this meeting
        store = await get_store()
        state = await store.create_session()
       
        # Start RTMS session
        rtms = get_rtms_handler()
        config = RTMSConfig(
            meeting_uuid=meeting_uuid,
            session_id=state.session_id,
            signal_url=signal_url,
            media_url=media_url,
            participant_id=attendee_id,
        )
       
        session = await rtms.start_rtms(config)
       
        # Connect to media channels
        if signal_url:
            await rtms.connect_signal_channel(state.session_id, signal_url, attendee_id)
        if media_url:
            await rtms.connect_media_channel(state.session_id, media_url, attendee_id)
       
        # Broadcast session creation to WebSocket clients
        await manager.broadcast(
            state.session_id,
            {
                "type": "session_created",
                "session_id": state.session_id,
                "meeting_uuid": meeting_uuid,
            }
        )
       
        return {
            "status": "rtms_started",
            "session_id": state.session_id,
            "meeting_uuid": meeting_uuid,
        }
   
    elif event == "meeting.rtms_stop":
        meeting_uuid = data.get("meeting_uuid")
       
        logger.info(f"RTMS stop for meeting {meeting_uuid}")
       
        # End RTMS session
        rtms = get_rtms_handler()
        session = rtms.get_session_by_meeting(meeting_uuid)
       
        if session:
            stats = await rtms.end_session(session.session_id)
            return {"status": "rtms_ended", **stats}
       
        return {"status": "session_not_found"}
   
    return result
 
 
@app.get("/zoom/meeting/{meeting_id}")
async def get_zoom_meeting(meeting_id: str) -> dict:
    """Get details about a Zoom meeting."""
    from zoom.client import get_zoom_client
   
    client = get_zoom_client()
   
    if not client.is_configured:
        raise HTTPException(status_code=503, detail="Zoom integration not configured")
   
    try:
        meeting = await client.get_meeting(meeting_id)
        return meeting
    except Exception as e:
        logger.error(f"Failed to get meeting: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/zoom/meeting/{meeting_id}/participants")
async def get_zoom_participants(meeting_id: str) -> list[dict]:
    """Get participants from a Zoom meeting."""
    from zoom.client import get_zoom_client
   
    client = get_zoom_client()
   
    if not client.is_configured:
        raise HTTPException(status_code=503, detail="Zoom integration not configured")
   
    try:
        participants = await client.list_live_participants(meeting_id)
        return participants
    except Exception as e:
        logger.error(f"Failed to get participants: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/zoom/meeting/{meeting_id}/start-rtms")
async def start_zoom_rtms(
    meeting_id: str,
    callback_url: str | None = None,
) -> dict:
    """
    Manually start RTMS for a meeting.
   
    This is an alternative to automatic RTMS via webhooks.
    Useful for testing or manual intervention.
    """
    from zoom.client import get_zoom_client
    from zoom.rtms import get_rtms_handler, RTMSConfig
    from state import get_store
   
    client = get_zoom_client()
   
    if not client.is_configured:
        raise HTTPException(status_code=503, detail="Zoom integration not configured")
   
    try:
        # Get meeting details
        meeting = await client.get_meeting(meeting_id)
       
        # Create interview session
        store = await get_store()
        state = await store.create_session()
       
        # Start RTMS
        rtms = get_rtms_handler()
        config = RTMSConfig(
            meeting_uuid=meeting.get("uuid", meeting_id),
            session_id=state.session_id,
        )
       
        session = await rtms.start_rtms(config)
       
        # Get RTMS token from Zoom
        rtms_info = await client.start_rtms(meeting_id, callback_url or f"{settings.host}:{settings.port}/zoom/rtms")
       
        return {
            "status": "started",
            "session_id": state.session_id,
            "meeting_id": meeting_id,
            "meeting_topic": meeting.get("topic", ""),
            **rtms_info,
        }
       
    except Exception as e:
        logger.error(f"Failed to start RTMS: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# Zoom Bot Endpoints
# =========================================================================
 
@app.post("/bot/join")
async def bot_join_meeting(
    meeting_id: str,
    invite_url: str | None = None,
    meeting_password: str | None = None,
    display_name: str | None = None,
    context: InterviewContext | None = None,
) -> dict:
    """
    Have the bot join a Zoom meeting.
   
    This creates a bot that joins the meeting via headless Chrome,
    captures audio, and provides real-time AI suggestions.
   
    Args:
        meeting_id: Zoom meeting ID (numeric or UUID)
        meeting_password: Meeting password if required
        display_name: Name shown for the bot in the meeting
        context: Interview context (JD, resume, etc.)
       
    Returns:
        Bot session info and interview session ID
    """
    try:
        from zoom.bot_service import get_bot_service
       
        store = await get_store()
        interview_context = context or InterviewContext()
        interview_context.meeting_id = meeting_id
        interview_context.meeting_url = invite_url or interview_context.meeting_url
        interview_context.meeting_password = meeting_password or interview_context.meeting_password
        interview_state = await store.create_session(interview_context)
        interview_state = await store.update_session_state(
            interview_state.session_id,
            SessionStatus.JOINING,
            meeting_id=meeting_id,
            metadata={"invite_url": invite_url} if invite_url else {},
        )
        await db.create_session(
            session_id=interview_state.session_id,
            job_description=interview_context.job_description,
            resume_text=interview_context.resume_text,
            mandatory_hr_questions=interview_context.mandatory_hr_questions,
            company_guidelines=interview_context.company_guidelines,
            meeting_id=meeting_id,
            metadata={"invite_url": invite_url} if invite_url else None,
        )
        await db.update_session_status(interview_state.session_id, SessionStatus.JOINING.value)
       
        # Get bot service and set transcript callback
        bot_service = get_bot_service()
       
        # Define callback to process transcripts from the bot
        async def on_bot_transcript(session_id: str, chunk: TranscriptChunk):
            if session_id:
                chunk.session_id = session_id
                logger.info(
                    "Bot transcript callback forwarding to backend transcript endpoint session=%s seq=%s speaker=%s chars=%s",
                    session_id,
                    chunk.sequence_no,
                    chunk.speaker,
                    len(chunk.text),
                )
                # Process through agents
                await ingest_transcript(session_id, chunk, BackgroundTasks())
                logger.info(
                    "Bot transcript callback completed backend processing session=%s seq=%s",
                    session_id,
                    chunk.sequence_no,
                )
       
        bot_service.set_transcript_callback(on_bot_transcript)
       
        # Have bot join the meeting
        bot_session = await bot_service.join_meeting(
            meeting_id=meeting_id,
            invite_url=invite_url or interview_context.meeting_url or None,
            meeting_password=meeting_password,
            display_name=display_name,
            interview_session_id=interview_state.session_id,
        )
       
        participants = []
        if bot_session.bot_participant:
            participants.append(bot_session.bot_participant)
        interview_state = await store.update_session_state(
            interview_state.session_id,
            SessionStatus.CONNECTED,
            meeting_id=meeting_id,
            meeting_uuid=bot_session.meeting_uuid,
            participants=participants,
            metadata={"bot_session_id": bot_session.session_id},
        )
        await db.update_session_status(
            interview_state.session_id,
            SessionStatus.CONNECTED.value,
            meeting_id=meeting_id,
            meeting_uuid=bot_session.meeting_uuid,
            participants=participants,
            metadata={"bot_session_id": bot_session.session_id},
        )
        await db.upsert_participants(interview_state.session_id, participants)
       
        logger.info(f"Bot joined meeting {meeting_id}, interview session: {interview_state.session_id}")
       
        return {
            "status": SessionStatus.CONNECTED.value,
            "bot_session_id": bot_session.session_id,
            "interview_session_id": interview_state.session_id,
            "meeting_id": meeting_id,
            "message": f"Bot '{bot_session.display_name}' has joined the meeting. Connect to WebSocket for real-time updates.",
        }
       
    except Exception as e:
        logger.error(f"Failed to join meeting: {e}")
        if "interview_state" in locals():
            try:
                await (await get_store()).update_session_state(
                    interview_state.session_id,
                    SessionStatus.FAILED,
                    failure_reason=str(e),
                )
                await db.update_session_status(
                    interview_state.session_id,
                    SessionStatus.FAILED.value,
                    failure_reason=str(e),
                )
            except Exception:
                logger.exception("Failed to mark interview session failed")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.post("/bot/leave/{bot_session_id}")
async def bot_leave_meeting(bot_session_id: str) -> dict:
    """
    Have the bot leave a Zoom meeting.
   
    Args:
        bot_session_id: The bot session ID returned from /bot/join
       
    Returns:
        Statistics from the bot session
    """
    try:
        from zoom.bot_service import get_bot_service
       
        bot_service = get_bot_service()
        session = bot_service.get_session(bot_session_id)
        stats = await bot_service.leave_meeting(bot_session_id)

        if session and session.interview_session_id:
            store = await get_store()
            state = await store.get(session.interview_session_id)
            if state and state.status not in {SessionStatus.ENDED, SessionStatus.FAILED}:
                metadata = {**state.metadata, "bot_in_meeting": False, "bot_left_at": datetime.now(timezone.utc).isoformat()}
                state = await store.update_session_state(
                    session.interview_session_id,
                    state.status,
                    metadata=metadata,
                )
                await publish_session_event(
                    session.interview_session_id,
                    {
                        "type": "bot_left",
                        "state": state.model_dump(mode="json"),
                        "stats": stats,
                    },
                )
       
        return {"status": "left", **stats}
       
    except Exception as e:
        logger.error(f"Failed to leave meeting: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/bot/status/{bot_session_id}")
async def bot_status(bot_session_id: str) -> dict:
    """
    Get the status of a bot session.
   
    Args:
        bot_session_id: The bot session ID
       
    Returns:
        Current status of the bot
    """
    try:
        from zoom.bot_service import get_bot_service
       
        bot_service = get_bot_service()
        session = bot_service.get_session(bot_session_id)
       
        if session is None:
            return {"status": "not_found", "session_id": bot_session_id}
       
        return {
            "status": "active" if session.is_active else "inactive",
            "session_id": session.session_id,
            "meeting_id": session.meeting_id,
            "interview_session_id": session.interview_session_id,
            "audio_chunks_captured": session.audio_chunks_captured,
            "transcript_segments": session.transcript_segments,
            "started_at": session.started_at.isoformat(),
        }
       
    except Exception as e:
        logger.error(f"Failed to get bot status: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
@app.get("/bot/sessions")
async def list_bot_sessions() -> list[dict]:
    """
    List all active bot sessions.
   
    Returns:
        List of active bot sessions
    """
    try:
        from zoom.bot_service import get_bot_service
       
        bot_service = get_bot_service()
        return await bot_service.list_sessions()
       
    except Exception as e:
        logger.error(f"Failed to list bot sessions: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# RAG Endpoints
# =========================================================================
 
@app.post("/sessions/{session_id}/embed")
async def embed_documents(session_id: str) -> dict:
    """Embed session documents for RAG."""
    try:
        state = await (await get_store()).get(session_id)
        if not state:
            raise HTTPException(status_code=404, detail="Session not found")
       
        raise HTTPException(
            status_code=501,
            detail="Document embedding generation is not configured for this deployment",
        )
       
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to embed documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))
 
 
# =========================================================================
# Main
# =========================================================================
 
if __name__ == "__main__":
    import uvicorn
 
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
