"""
Phase 1 FastAPI app - Core Loop Only.

A minimal implementation to prove the "transcript chunk → AI agent → live suggestion" loop works.

Features:
  - Single FastAPI process, no event bus (in-memory queue)
  - In-memory InterviewState dict instead of Redis
  - No Postgres — optional local JSON for persistence
  - 3 agents only, run sequentially: Question Generator, Follow-up Agent, Notes Agent
  - Manual/mock transcript input via REST endpoint
  - Plain WebSocket for real-time updates
  - One LLM call pattern (supports Anthropic, Groq, Ollama, or Mock)

Run:
    uvicorn main_phase1:app --reload
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("copilot-phase1")


# =========================================================================
# Configuration (Simplified for Phase 1)
# =========================================================================

class Settings(BaseModel):
    """Simple configuration for Phase 1."""
    llm_provider: str = "mock"
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    log_level: str = "INFO"

    @property
    def mock_mode(self) -> bool:
        return self.llm_provider == "mock"


# Try to import from config.py if available, otherwise use defaults
try:
    from config import settings as _settings
    settings = Settings(
        llm_provider=_settings.llm_provider,
        anthropic_api_key=_settings.anthropic_api_key,
        groq_api_key=_settings.groq_api_key,
        log_level=_settings.log_level,
    )
except ImportError:
    import os
    settings = Settings(
        llm_provider=os.environ.get("LLM_PROVIDER", "mock"),
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        groq_api_key=os.environ.get("GROQ_API_KEY", ""),
    )


# =========================================================================
# Models (Simplified for Phase 1)
# =========================================================================

class InterviewContext(BaseModel):
    """Interview context (JD, resume, etc.)."""
    job_description: str = ""
    resume_text: str = ""
    mandatory_hr_questions: list[str] = []
    company_guidelines: str = ""


class TranscriptChunk(BaseModel):
    """A chunk of transcript with speaker info."""
    session_id: str = ""
    speaker: str  # "candidate" or "recruiter"
    text: str
    sequence_no: int = 0


class AgentOutput(BaseModel):
    """Output from an agent."""
    agent_name: str
    session_id: str
    payload: dict[str, Any]
    latency_ms: int = 0


class InterviewState(BaseModel):
    """Full interview state."""
    session_id: str
    context: InterviewContext = InterviewContext()
    transcript: list[TranscriptChunk] = []
    asked_questions: list[str] = []
    suggested_next_question: str | None = None
    followup_probes: list[str] = []
    notes: list[dict[str, Any]] = []
    agent_log: list[AgentOutput] = []
    created_at: datetime = datetime.now(timezone.utc)
    updated_at: datetime = datetime.now(timezone.utc)


# =========================================================================
# In-Memory Session Store (Phase 1)
# =========================================================================

class InMemoryStore:
    """Simple in-memory session store for Phase 1."""
    
    def __init__(self) -> None:
        self._sessions: dict[str, InterviewState] = {}
        self._lock = threading.Lock()
    
    def create_session(self, context: InterviewContext | None = None) -> InterviewState:
        state = InterviewState(
            session_id=str(uuid4()),
            context=context or InterviewContext(),
        )
        with self._lock:
            self._sessions[state.session_id] = state
        logger.info(f"Created session {state.session_id}")
        return state
    
    def get(self, session_id: str) -> InterviewState | None:
        return self._sessions.get(session_id)
    
    def append_transcript(self, chunk: TranscriptChunk) -> InterviewState:
        with self._lock:
            state = self._sessions.get(chunk.session_id)
            if state is None:
                raise KeyError(f"Unknown session: {chunk.session_id}")
            state.transcript.append(chunk)
            state.updated_at = datetime.now(timezone.utc)
            return state
    
    def apply_agent_output(self, output: AgentOutput) -> InterviewState:
        with self._lock:
            state = self._sessions.get(output.session_id)
            if state is None:
                raise KeyError(f"Unknown session: {output.session_id}")
            
            state.agent_log.append(output)
            
            if output.agent_name == "question_gen":
                q = output.payload.get("next_question")
                if q:
                    state.suggested_next_question = q
            
            elif output.agent_name == "followup":
                probe = output.payload.get("probe")
                if probe:
                    state.followup_probes.append(probe)
                    state.followup_probes = state.followup_probes[-10:]
            
            elif output.agent_name == "notes":
                note = output.payload.get("note")
                if note:
                    state.notes.append({
                        "category": output.payload.get("category", "general"),
                        "content": note,
                    })
            
            state.updated_at = datetime.now(timezone.utc)
            return state


# Global store
store = InMemoryStore()


# =========================================================================
# LLM Client (Simplified for Phase 1)
# =========================================================================

def call_llm(system: str, user: str) -> dict[str, Any]:
    """Call LLM and return parsed JSON response."""
    import time
    
    # Try to use the router if available
    try:
        from llm.router import get_router, AgentType
        return get_router().call_json(
            system=system,
            user=user,
            agent_type=AgentType.QUESTION_GEN,
        )
    except ImportError:
        pass
    
    # Fallback to mock response
    if "next question" in system.lower():
        return {
            "next_question": "Can you tell me about a challenging project you've worked on?",
            "reason": "Mock response for testing",
        }
    elif "follow-up" in system.lower() or "probe" in system.lower():
        return {"probe_worthy": True, "probe": "Can you elaborate on that?"}
    elif "note" in system.lower():
        return {"note_worthy": True, "category": "general", "note": "Notable point mentioned"}
    else:
        return {"mock": True}


# =========================================================================
# Agents (Phase 1 - Only 3 Agents)
# =========================================================================

def run_question_gen(state: InterviewState) -> AgentOutput:
    """Generate next question suggestion."""
    import time
    start = time.monotonic()
    
    recent = "\n".join(f"{c.speaker}: {c.text}" for c in state.transcript[-10:])
    
    system = """You are an assistant helping a recruiter conduct an interview. 
Given the job description, resume, questions already asked, and recent conversation, 
suggest the single best next question to ask.

Respond with ONLY a JSON object: {"next_question": "...", "reason": "..."}"""
    
    user = f"""
Job description: {state.context.job_description or "(not provided)"}
Resume: {state.context.resume_text or "(not provided)"}
Recent conversation: {recent or "(no transcript yet)"}
"""
    
    result = call_llm(system, user)
    return AgentOutput(
        agent_name="question_gen",
        session_id=state.session_id,
        payload=result,
        latency_ms=int((time.monotonic() - start) * 1000),
    )


def run_followup(state: InterviewState) -> AgentOutput | None:
    """Generate follow-up probe if warranted."""
    import time
    
    # Only run after candidate speaks
    if not state.transcript or state.transcript[-1].speaker != "candidate":
        return None
    
    start = time.monotonic()
    last = state.transcript[-1]
    
    system = """You are monitoring an interview for answers that are vague or worth digging into.
Decide if a follow-up probe is warranted.

Respond with ONLY a JSON object: {"probe_worthy": true/false, "probe": "..."}"""
    
    user = f"Candidate's latest answer: {last.text}"
    
    result = call_llm(system, user)
    
    if result.get("probe_worthy") and result.get("probe"):
        return AgentOutput(
            agent_name="followup",
            session_id=state.session_id,
            payload=result,
            latency_ms=int((time.monotonic() - start) * 1000),
        )
    return None


def run_notes(state: InterviewState) -> AgentOutput | None:
    """Capture notable moments."""
    import time
    
    # Only run after candidate speaks
    if not state.transcript or state.transcript[-1].speaker != "candidate":
        return None
    
    start = time.monotonic()
    last = state.transcript[-1]
    
    system = """You are capturing notable moments from an interview.
If the candidate's answer contains something noteworthy (strength, concern, skill demonstration),
create a note.

Respond with ONLY a JSON object: {"note_worthy": true/false, "category": "...", "note": "..."}
Category should be one of: strength, concern, competency, experience"""
    
    user = f"Candidate's answer: {last.text}"
    
    result = call_llm(system, user)
    
    if result.get("note_worthy") and result.get("note"):
        return AgentOutput(
            agent_name="notes",
            session_id=state.session_id,
            payload=result,
            latency_ms=int((time.monotonic() - start) * 1000),
        )
    return None


# =========================================================================
# Orchestrator (Sequential for Phase 1)
# =========================================================================

def process_chunk(chunk: TranscriptChunk) -> tuple[InterviewState, list[AgentOutput]]:
    """Process a transcript chunk through agents sequentially."""
    state = store.append_transcript(chunk)
    outputs: list[AgentOutput] = []
    
    # Run question generator (always)
    qg_output = run_question_gen(state)
    state = store.apply_agent_output(qg_output)
    outputs.append(qg_output)
    
    # Run follow-up (if candidate spoke)
    fu_output = run_followup(state)
    if fu_output:
        state = store.apply_agent_output(fu_output)
        outputs.append(fu_output)
    
    # Run notes (if candidate spoke)
    notes_output = run_notes(state)
    if notes_output:
        state = store.apply_agent_output(notes_output)
        outputs.append(notes_output)
    
    return state, outputs


# =========================================================================
# WebSocket Connection Manager
# =========================================================================

class ConnectionManager:
    """Manage WebSocket connections."""
    
    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = {}
    
    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(session_id, []).append(ws)
    
    def disconnect(self, session_id: str, ws: WebSocket) -> None:
        conns = self._connections.get(session_id, [])
        if ws in conns:
            conns.remove(ws)
    
    async def broadcast(self, session_id: str, message: dict) -> None:
        for ws in list(self._connections.get(session_id, [])):
            try:
                await ws.send_text(json.dumps(message, default=str))
            except Exception:
                self.disconnect(session_id, ws)


manager = ConnectionManager()


# =========================================================================
# FastAPI Application
# =========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Simple lifespan for Phase 1."""
    logger.info(f"Starting AI Interview Copilot Phase 1 (Provider: {settings.llm_provider}, Mock: {settings.mock_mode})")
    yield
    logger.info("Shutting down Phase 1...")


app = FastAPI(
    title="AI Interview Copilot - Phase 1",
    description="Core loop: transcript → agents → suggestions",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------------
# Health
# -------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    """Health check."""
    return {
        "status": "ok",
        "phase": 1,
        "provider": settings.llm_provider,
        "mock_mode": settings.mock_mode,
    }


# -------------------------------------------------------------------------
# Sessions
# -------------------------------------------------------------------------

@app.post("/sessions")
async def create_session(context: InterviewContext) -> InterviewState:
    """Create a new interview session."""
    return store.create_session(context)


@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> InterviewState:
    """Get session state."""
    state = store.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return state


@app.delete("/sessions/{session_id}")
async def end_session(session_id: str) -> dict:
    """End a session."""
    state = store.get(session_id)
    if state:
        # In Phase 1, we just keep it in memory but mark as ended
        logger.info(f"Session {session_id} ended")
    return {"status": "completed", "session_id": session_id}


# -------------------------------------------------------------------------
# Transcripts
# -------------------------------------------------------------------------

@app.post("/sessions/{session_id}/transcript")
async def ingest_transcript(session_id: str, chunk: TranscriptChunk) -> InterviewState:
    """Process a transcript chunk."""
    state = store.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found")
    
    chunk.session_id = session_id
    
    # Process through agents
    state, outputs = process_chunk(chunk)
    
    # Broadcast updates via WebSocket
    for output in outputs:
        await manager.broadcast(
            session_id,
            {"type": "agent_result", "agent": output.agent_name, "payload": output.payload},
        )
    
    await manager.broadcast(
        session_id,
        {"type": "state_snapshot", "state": state.model_dump()},
    )
    
    return state


# -------------------------------------------------------------------------
# WebSocket
# -------------------------------------------------------------------------

@app.websocket("/ws/{session_id}")
async def ws_endpoint(websocket: WebSocket, session_id: str) -> None:
    """WebSocket for real-time updates."""
    state = store.get(session_id)
    if state is None:
        await websocket.close(code=4004)
        return
    
    await manager.connect(session_id, websocket)
    
    # Send current state
    await websocket.send_text(
        json.dumps({"type": "state_snapshot", "state": state.model_dump()}, default=str)
    )
    
    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        manager.disconnect(session_id, websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(session_id, websocket)


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main_phase1:app", host="0.0.0.0", port=8000, reload=True)