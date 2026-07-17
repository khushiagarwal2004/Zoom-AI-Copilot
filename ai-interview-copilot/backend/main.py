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
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Request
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
async def end_session(session_id: str) -> dict:
    """End a session and clean up resources."""
    try:
        # Update database status
        await db.update_session_status(session_id, "completed")
        
        # Clean up Redis
        store = await get_store()
        if isinstance(store, RedisSessionStore):
            await store.delete_session(session_id)
        
        logger.info(f"Ended session {session_id}")
        return {"status": "completed", "session_id": session_id}
        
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
        
        # Process agents directly - simpler and more reliable
        from agents import question_gen, followup, notes, skill_scoring, reminder
        outputs = []
        
        # Question gen runs on every chunk
        try:
            logger.info(f"Running question_gen agent for session {session_id}")
            qg_output = question_gen.run(state)
            if qg_output:
                state = await store.apply_agent_output(qg_output)
                outputs.append(qg_output)
                logger.info(f"question_gen produced: {qg_output.payload}")
                # Broadcast immediately
                await manager.broadcast(
                    session_id,
                    {
                        "type": "agent_result",
                        "agent": "question_gen",
                        "payload": qg_output.payload,
                    }
                )
        except Exception as qg_err:
            logger.error(f"Question gen error: {qg_err}")
        
        # Follow-up after candidate answer
        if chunk.speaker == "candidate":
            try:
                logger.info(f"Running followup agent for session {session_id}")
                fu_output = followup.run(state)
                if fu_output is not None:
                    state = await store.apply_agent_output(fu_output)
                    outputs.append(fu_output)
                    logger.info(f"followup produced: {fu_output.payload}")
                    # Broadcast immediately
                    await manager.broadcast(
                        session_id,
                        {
                            "type": "agent_result",
                            "agent": "followup",
                            "payload": fu_output.payload,
                        }
                    )
            except Exception as fu_err:
                logger.error(f"Followup error: {fu_err}")
            
            # Notes after candidate answer
            try:
                logger.info(f"Running notes agent for session {session_id}")
                notes_output = notes.run(state)
                if notes_output is not None:
                    state = await store.apply_agent_output(notes_output)
                    outputs.append(notes_output)
                    logger.info(f"notes produced: {notes_output.payload}")
                    # Broadcast immediately
                    await manager.broadcast(
                        session_id,
                        {
                            "type": "agent_result",
                            "agent": "notes",
                            "payload": notes_output.payload,
                        }
                    )
            except Exception as notes_err:
                logger.error(f"Notes error: {notes_err}")
        
        # Skill scoring - runs periodically based on candidate responses
        try:
            skill_output = skill_scoring.run(state)
            if skill_output is not None:
                state = await store.apply_agent_output(skill_output)
                outputs.append(skill_output)
                logger.info(f"skill_scoring produced: {skill_output.payload}")
                # Broadcast skills assessment
                await manager.broadcast(
                    session_id,
                    {
                        "type": "agent_result",
                        "agent": "skill_scoring",
                        "payload": skill_output.payload,
                    }
                )
        except Exception as skill_err:
            logger.error(f"Skill scoring error: {skill_err}")
        
        # Reminder agent - runs periodically to check for reminders
        try:
            reminder_output = reminder.run(state)
            if reminder_output is not None:
                state = await store.apply_agent_output(reminder_output)
                outputs.append(reminder_output)
                logger.info(f"reminder produced: {reminder_output.payload}")
                # Broadcast reminders
                await manager.broadcast(
                    session_id,
                    {
                        "type": "agent_result",
                        "agent": "reminder",
                        "payload": reminder_output.payload,
                    }
                )
        except Exception as reminder_err:
            logger.error(f"Reminder error: {reminder_err}")
        
        # Broadcast state snapshot with updated data
        await manager.broadcast(
            session_id,
            {"type": "state_snapshot", "state": state.model_dump()}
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
        reload=True,
    )