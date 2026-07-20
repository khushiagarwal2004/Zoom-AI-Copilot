from __future__ import annotations

"""
FastAPI app - Phase 2 entrypoint.
...
"""
import sys
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware

import config
from config import settings
from models import AgentOutput, InterviewContext, InterviewState, TranscriptChunk
from db.repository import db
from state import get_store, RedisSessionStore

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
        logger.debug(f"WebSocket connected for session {session_id}")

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


# =========================================================================
# Internal helpers
# =========================================================================

async def _persist_structured_output(session_id: str, agent_name: str, payload: dict) -> None:
    """Route each agent's payload into its typed DB table (best-effort)."""
    try:
        if agent_name == "skill_scoring":
            for skill in payload.get("skills_assessed") or []:
                skill_name = skill.get("skill_name")
                score = skill.get("score")
                if skill_name and score is not None:
                    await db.upsert_skill_score(
                        session_id=session_id,
                        skill_name=skill_name,
                        score=float(score),
                        evidence=skill.get("evidence"),
                        confidence=skill.get("confidence"),
                    )

        elif agent_name == "timeline":
            for event in payload.get("events") or []:
                await db.add_timeline_event(
                    session_id=session_id,
                    event_type=event.get("event_type", "general"),
                    title=event.get("title", ""),
                    description=event.get("description"),
                    severity=event.get("severity", "info"),
                )

        elif agent_name == "notes":
            content = payload.get("content") or payload.get("note", "")
            category = payload.get("category", "general")
            if content:
                await db.add_note(
                    session_id=session_id,
                    category=category,
                    content=content,
                    source_agent="notes",
                )

        elif agent_name == "recommendation":
            rec_decision = payload.get("recommendation", "")
            rec_summary = payload.get("summary", "")
            if rec_decision:
                priority_map = {"high": 8, "medium": 5, "low": 2}
                await db.add_recommendation(
                    session_id=session_id,
                    recommendation_type="hiring_decision",
                    title=rec_decision.replace("_", " ").title(),
                    rationale=rec_summary,
                    priority=10,
                )
            for action in payload.get("follow_up_actions") or []:
                p = {"high": 8, "medium": 5, "low": 2}.get(action.get("priority", "low"), 2)
                await db.add_recommendation(
                    session_id=session_id,
                    recommendation_type="follow_up_action",
                    title=action.get("action", ""),
                    rationale=action.get("reason"),
                    priority=p,
                )

        elif agent_name == "question_gen":
            question = payload.get("question") or payload.get("suggested_question", "")
            if question:
                await db.add_asked_question(session_id=session_id, question=question)

    except Exception as e:
        logger.warning(f"[{session_id}] Structured persist failed for {agent_name}: {e}")


async def _generate_report_task(session_id: str) -> None:
    """Background task: generate the final report and broadcast it."""
    try:
        from reports.report_service import generate_and_store_report
        payload = await generate_and_store_report(session_id)
        await manager.broadcast(
            session_id,
            {"type": "report_ready", "session_id": session_id, "payload": payload},
        )
        logger.info(f"[{session_id}] Report generated and broadcast")
    except Exception as e:
        logger.error(f"[{session_id}] Report generation failed: {e}", exc_info=True)


async def _export_transcript_task(session_id: str) -> None:
    """Background task: dump the full transcript + questions to JSON/MD on disk."""
    try:
        from reports.transcript_export import export_session
        store = await get_store()
        state = await store.get(session_id)
        if state is None:
            logger.warning(f"[{session_id}] Export skipped — session not found")
            return
        json_path, md_path = export_session(state)
        await manager.broadcast(
            session_id,
            {
                "type": "export_ready",
                "session_id": session_id,
                "json_path": json_path,
                "md_path": md_path,
            },
        )
        logger.info(f"[{session_id}] Transcript export written: {json_path}, {md_path}")
    except Exception as e:
        logger.error(f"[{session_id}] Transcript export failed: {e}", exc_info=True)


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

async def _persist_new_session_to_db(
    state: InterviewState,
    meeting_id: str | None = None,
    meeting_uuid: str | None = None,
) -> None:
    """Create the matching Postgres `sessions` row for a Redis-created session.

    CRITICAL: every code path that calls `store.create_session(...)` (Redis)
    MUST also call this, or the session_id never exists in Postgres and every
    later write that has a foreign key on sessions.session_id — transcript
    persistence, agent_output logging, and the final report — fails silently
    (transcript/agent logging) or loudly (report generation, which is not
    wrapped in a try/except). This was previously missing from /bot/join and
    both /zoom/rtms paths, which only ever called store.create_session().
    """
    try:
        await db.create_session(
            session_id=state.session_id,
            job_description=state.context.job_description,
            resume_text=state.context.resume_text,
            mandatory_hr_questions=state.context.mandatory_hr_questions,
            company_guidelines=state.context.company_guidelines,
            meeting_id=meeting_id,
            meeting_uuid=meeting_uuid,
        )
    except Exception as e:
        logger.warning(
            f"[{state.session_id}] Database session row creation failed, "
            f"using Redis only (transcript/agent-output/report persistence "
            f"will not work for this session): {e}"
        )


@app.post("/sessions")
async def create_session(context: InterviewContext) -> InterviewState:
    """Create a new interview session."""
    try:
        store = await get_store()
        state = await store.create_session(context)

        await _persist_new_session_to_db(state)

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
    """End a session, generate the final report, and clean up resources."""
    try:
        # Mark session as ENDED in Redis state
        store = await get_store()
        state = await store.get(session_id)

        # Idempotency guard: if this session was already ended, don't repeat
        # the final agent run / report generation / export. The bot-leave
        # flow and an explicit client DELETE can both land here for the same
        # session_id within the same second, and re-running report
        # generation against an already-cleaned-up state is what produced
        # the "State not found in store; building minimal state" + FK
        # traceback seen in production logs.
        if state is not None and state.status in ("ENDED", "FAILED"):
            logger.info(f"Session {session_id} already ended; ignoring duplicate end_session call")
            return {"status": state.status, "session_id": session_id}

        if state is not None:
            try:
                await store.update_session_status(session_id, "ENDED")
                # Re-fetch state with updated status for the agent run
                state = await store.get(session_id)
            except Exception as redis_err:
                logger.warning(f"Redis status update failed: {redis_err}")
                # Mutate in-memory copy so the graph sees ENDED status
                state = state.model_copy(update={"status": "ENDED"})

        # Update database status
        await db.update_session_status(session_id, "ENDED")

        # Trigger final agent run with ENDED status so slow agents produce final output
        if state is not None:
            from graph.orchestrator import get_graph
            graph = get_graph()
            try:
                _, final_outputs = await graph.process_chunk(
                    session_id=session_id,
                    chunk=None,  # type: ignore[arg-type]
                    interview_state=state,
                )
                for output in final_outputs:
                    await manager.broadcast(
                        session_id,
                        {"type": "agent_result", "agent": output.agent_name, "payload": output.payload},
                    )
                    try:
                        await db.log_agent_output(
                            session_id=session_id,
                            agent_name=output.agent_name,
                            payload=output.payload,
                            latency_ms=output.latency_ms,
                        )
                        await _persist_structured_output(session_id, output.agent_name, output.payload)
                    except Exception as db_err:
                        logger.warning(f"Final agent DB persist failed: {db_err}")
                    # Keep the canonical (Redis/in-memory) state in sync with the
                    # final agent pass too, so the export below is complete.
                    try:
                        store = await get_store()
                        await store.apply_agent_output(output)
                    except Exception as apply_err:
                        logger.warning(f"Final agent state apply failed: {apply_err}")
            except Exception as graph_err:
                logger.error(f"Final agent run failed: {graph_err}")

        # Generate and persist the full report (background to not block response)
        background_tasks.add_task(_generate_report_task, session_id)

        # Dump transcript + questions to JSON/MD on disk (background)
        background_tasks.add_task(_export_transcript_task, session_id)

        # Broadcast session ended event
        await manager.broadcast(session_id, {"type": "session_ended", "session_id": session_id})

        logger.info(f"Ended session {session_id}")
        return {"status": "ENDED", "session_id": session_id}

    except Exception as e:
        logger.error(f"Failed to end session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/report")
async def get_report(session_id: str) -> dict:
    """Retrieve the final interview report for a session."""
    try:
        report = await db.get_report(session_id)
        if report is None:
            raise HTTPException(status_code=404, detail="Report not yet available")
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to retrieve report: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/sessions/{session_id}/export")
async def export_session_now(session_id: str) -> dict:
    """On-demand JSON/MD export of the transcript + questions so far (doesn't end the session)."""
    try:
        store = await get_store()
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        from reports.transcript_export import export_session
        json_path, md_path = export_session(state)
        return {"status": "exported", "json_path": json_path, "md_path": md_path}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to export session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions")
async def list_sessions(status: str | None = None) -> list[dict]:
    """List all sessions."""
    try:
        return await db.list_sessions(status=status)
    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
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
    """Process a transcript chunk through the agent graph."""
    try:
        store = await get_store()
        
        # Verify session exists
        state = await store.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        
        chunk.session_id = session_id
        
        # Append to transcript
        state = await store.append_transcript(chunk)

        # --- Fast, non-LLM mandatory-question detection -------------------
        # This runs immediately (pure string matching, no network call) so the
        # overlay checklist ticks with near-zero latency instead of waiting
        # for the periodic `reminder` LLM pass (every 5 utterances).
        #
        # NOTE: intentionally NOT gated on chunk.speaker == "recruiter"/"bot".
        # Speaker role is inferred from accumulating evidence across several
        # utterances (see speaker_manager.py) and can legitimately stay
        # "unknown" for the first exchanges — gating on role here would
        # delay or miss ticks during exactly the window when the recruiter
        # is most likely asking their opening mandatory questions. The
        # similarity/token-overlap threshold in find_matching_mandatory_question
        # is already a strong filter against false positives regardless of
        # who said it.
        if chunk.is_final:
            try:
                from mandatory_match import find_matching_mandatory_question
                matched = find_matching_mandatory_question(
                    utterance=chunk.text,
                    mandatory_questions=state.context.mandatory_hr_questions,
                    already_asked=state.asked_questions,
                )
                if matched:
                    await store.mark_question_asked(session_id, matched)
                    await manager.broadcast(
                        session_id,
                        {
                            "type": "mandatory_status",
                            "session_id": session_id,
                            "question": matched,
                            "asked": True,
                        },
                    )
            except Exception as match_err:
                logger.warning(f"[{session_id}] Mandatory-question matching failed: {match_err}")

        # Process agents via LangGraph orchestrator
        from graph.orchestrator import get_graph
        graph = get_graph()
        interview_state = state
        try:
            interview_state, agent_outputs = await graph.process_chunk(
                session_id=session_id,
                chunk=chunk,
                interview_state=interview_state,
            )
            # Broadcast each agent output via WebSocket as soon as it's ready
            for output in agent_outputs:
                await manager.broadcast(
                    session_id,
                    {
                        "type": "agent_result",
                        "agent": output.agent_name,
                        "payload": output.payload,
                    },
                )
            # Apply every agent output into the canonical session state (Redis /
            # in-memory) BEFORE we snapshot it below. Previously this call was
            # missing entirely, so suggested_next_question / followup_probes /
            # notes / reminders never made it into InterviewState and the
            # state_snapshot broadcast the overlay relies on was always stale.
            for output in agent_outputs:
                try:
                    await store.apply_agent_output(output)
                except Exception as apply_err:
                    logger.warning(f"Failed to apply {output.agent_name} output to state: {apply_err}")
                # The reminder agent runs periodically and does a smarter,
                # LLM-judged semantic re-check of mandatory questions the
                # fast fuzzy matcher (above) wasn't confident about. Anything
                # it confirms as covered should tick the overlay too.
                if output.agent_name == "reminder":
                    for covered_q in output.payload.get("covered_mandatory_questions") or []:
                        try:
                            await store.mark_question_asked(session_id, covered_q)
                            await manager.broadcast(
                                session_id,
                                {
                                    "type": "mandatory_status",
                                    "session_id": session_id,
                                    "question": covered_q,
                                    "asked": True,
                                },
                            )
                        except Exception as mark_err:
                            logger.warning(f"Failed to mark reminder-confirmed question: {mark_err}")
            # Persist agent outputs + structured data to DB (non-blocking)
            for output in agent_outputs:
                try:
                    await db.log_agent_output(
                        session_id=session_id,
                        agent_name=output.agent_name,
                        payload=output.payload,
                        latency_ms=output.latency_ms,
                    )
                    # Structured persistence per agent type
                    await _persist_structured_output(session_id, output.agent_name, output.payload)
                except Exception as db_err:
                    logger.warning(f"Failed to persist {output.agent_name} output: {db_err}")
        except Exception as graph_err:
            logger.error(f"LangGraph processing error: {graph_err}")
            # Continue without graph results

        # Re-fetch state so the snapshot below includes everything just applied
        # above (mandatory-question marks + agent outputs), not the stale copy
        # captured before the graph ran.
        interview_state = await store.get(session_id) or interview_state

        # Broadcast state snapshot with updated data
        await manager.broadcast(
            session_id, {"type": "state_snapshot", "state": interview_state.model_dump()}
        )

        # Persist transcript to database (non-blocking)
        try:
            await db.append_transcript(
                session_id=session_id,
                speaker=chunk.speaker,
                text=chunk.text,
                sequence_no=chunk.sequence_no,
            )
        except Exception as db_err:
            logger.warning(f"Database persist failed (non-critical): {db_err}")

        logger.info(f"Processed transcript chunk for {session_id}")
        return interview_state
        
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
        json.dumps({"type": "state_snapshot", "state": state.model_dump()}, default=str)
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
async def send_audio(session_id: str, audio_data: bytes = Body(...)) -> dict:
    """Send audio data for STT processing.

    NOTE: `audio_data: bytes` MUST be marked `Body(...)`. Without it, FastAPI
    resolves a bare `bytes` parameter as a query parameter instead of the
    raw request body — so audio chunks sent by the client were silently
    misrouted and never reached Deepgram, which was the root cause of
    "audio reaches the backend but no transcript is ever produced."
    """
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
        await _persist_new_session_to_db(state, meeting_uuid=meeting_uuid)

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
        await _persist_new_session_to_db(
            state, meeting_id=meeting_id, meeting_uuid=meeting.get("uuid", meeting_id)
        )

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
    meeting_password: str | None = None,
    display_name: str = "AI Interview Copilot",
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
        
        # Create an interview session for this meeting
        store = await get_store()
        interview_state = await store.create_session(context or InterviewContext())

        # Persist the matching Postgres row — without this, transcript
        # persistence, agent-output logging, and final report generation
        # all fail (the report fails loudly with a foreign-key violation;
        # this was the root cause of past "Report generation failed" errors).
        await _persist_new_session_to_db(interview_state, meeting_id=meeting_id)

        # Get bot service and set transcript callback
        bot_service = get_bot_service()
        
        # Define callback to process transcripts from the bot
        async def on_bot_transcript(session_id: str, chunk: TranscriptChunk):
            if session_id:
                chunk.session_id = session_id
                # Process through agents
                await ingest_transcript(session_id, chunk, BackgroundTasks())
        
        bot_service.set_transcript_callback(on_bot_transcript)
        
        # Have bot join the meeting
        bot_session = await bot_service.join_meeting(
            meeting_id=meeting_id,
            meeting_password=meeting_password,
            display_name=display_name,
            interview_session_id=interview_state.session_id,
        )
        
        # Link bot session to interview session
        bot_session.interview_session_id = interview_state.session_id
        
        logger.info(f"Bot joined meeting {meeting_id}, interview session: {interview_state.session_id}")
        
        return {
            "status": "joined",
            "bot_session_id": bot_session.session_id,
            "interview_session_id": interview_state.session_id,
            "meeting_id": meeting_id,
            "message": f"Bot '{display_name}' has joined the meeting. Connect to WebSocket for real-time updates.",
        }
        
    except Exception as e:
        logger.error(f"Failed to join meeting: {e}")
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
        stats = await bot_service.leave_meeting(bot_session_id)
        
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


@app.post("/sessions/{session_id}/speaker/{diarization_id}/role")
async def set_speaker_role(session_id: str, diarization_id: str, role: str) -> dict:
    """
    Manually assign/lock a speaker's role, bypassing keyword-based guessing.

    Intended for a one-tap "that's me" / "that's the candidate" control in
    the overlay: the first time a speaker is mislabeled (or stuck on
    "unknown"), the recruiter taps a button, this fires, and the role is
    locked for the rest of the session — far more reliable than waiting on
    accumulating keyword evidence.

    Args:
        session_id: interview_session_id (used to key transcript/state)
        diarization_id: the Deepgram diarization speaker index (as seen on
            the transcript chunk's speaker_id, e.g. "dg:0" -> pass "0")
        role: "recruiter" or "candidate"
    """
    if role not in ("recruiter", "candidate"):
        raise HTTPException(status_code=400, detail="role must be 'recruiter' or 'candidate'")

    from speaker_manager import get_speaker_manager
    manager_sm = get_speaker_manager(session_id)
    participant = manager_sm.set_known_role(diarization_id, role)  # type: ignore[arg-type]

    if participant is None:
        raise HTTPException(
            status_code=404,
            detail=f"No speaker found for diarization_id={diarization_id} in session {session_id}",
        )

    await manager.broadcast(
        session_id,
        {
            "type": "speaker_role_updated",
            "session_id": session_id,
            "diarization_id": diarization_id,
            "participant_id": participant.participant_id,
            "role": participant.role,
        },
    )

    return {
        "status": "updated",
        "participant_id": participant.participant_id,
        "role": participant.role,
    }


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
        
        # TODO: Implement embedding generation with OpenAI
        
        return {
            "status": "embedded",
            "session_id": session_id,
            "documents": ["job_description", "resume"],
        }
        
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
        reload=False,   # was True
    )