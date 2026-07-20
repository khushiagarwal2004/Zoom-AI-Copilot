"""
Deepgram STT integration for Phase 2.

Provides streaming speech-to-text with diarization (speaker identification)
for real-time transcription during interviews, featuring automatic reconnection
and keepalive heartbeats.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Callable, Optional

from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
    LiveResultResponse as LiveTranscriptionResponse,
)

from config import settings
from models import TranscriptChunk
from speaker_manager import get_speaker_manager

logger = logging.getLogger(__name__)


class SpeakerType(str, Enum):
    """Identify speaker role."""
    CANDIDATE = "candidate"
    RECRUITER = "recruiter"
    BOT = "bot"
    UNKNOWN = "unknown"


@dataclass
class TranscriptSegment:
    """A transcribed segment with speaker info."""
    text: str
    speaker: int
    speaker_type: SpeakerType
    start: float
    end: float
    confidence: float
    is_final: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class STTSession:
    """Manages a single STT session."""
    session_id: str
    deepgram_connection: Optional[Any] = None
    transcript_segments: list[TranscriptSegment] = field(default_factory=list)
    speaker_mapping: dict[int, SpeakerType] = field(default_factory=dict)
    sequence_counter: int = 0
    on_transcript: Callable[[TranscriptChunk], None] | None = None
    is_active: bool = False
    should_be_active: bool = False
    keepalive_task: Optional[asyncio.Task] = None
    reconnect_attempts: int = 0
    # The asyncio event loop that started this session. The Deepgram SDK's
    # websocket client (listen.websocket.v("1")) delivers on_message/on_error/
    # on_close callbacks from its OWN background thread, not from this loop.
    # asyncio.create_task() only works when called from within a running
    # loop in the CURRENT thread, so calling it from that callback thread
    # raises "RuntimeError: no running event loop" — silently swallowed by
    # the try/except in _emit_transcript_chunk, meaning on_transcript (and
    # everything downstream: transcript_segments count, overlay updates,
    # suggestions, mandatory-question ticks) never actually ran. We stash
    # the loop here so the callback thread can hand the coroutine back to
    # it via run_coroutine_threadsafe instead.
    event_loop: Optional[asyncio.AbstractEventLoop] = None


class DeepgramSTTService:
    """Deepgram streaming STT service with diarization, auto-reconnection, and heartbeats."""

    def __init__(self) -> None:
        self._client: DeepgramClient | None = None
        self._sessions: dict[str, STTSession] = {}

    def _get_client(self) -> DeepgramClient:
        """Get or create Deepgram client."""
        if self._client is None:
            if not settings.deepgram_api_key:
                raise RuntimeError("DEEPGRAM_API_KEY not configured")
            
            config = DeepgramClientOptions(
                options={"keepalive": "true"}
            )
            self._client = DeepgramClient(settings.deepgram_api_key, config)
            logger.info("Deepgram client initialized")
        return self._client

    async def start_session(
        self,
        session_id: str,
        on_transcript: Callable[[TranscriptChunk], None] | None = None,
    ) -> STTSession:
        """Start a new STT session for streaming transcription."""
        client = self._get_client()

        session = STTSession(
            session_id=session_id,
            on_transcript=on_transcript,
            should_be_active=True,
            event_loop=asyncio.get_running_loop(),
        )
        
        # Create live transcription connection
        dg_connection = client.listen.websocket.v("1")
        
        def on_message(_conn, result: LiveTranscriptionResponse, **kwargs):
            """Handle transcription results.

            NOTE: Deepgram always calls handlers as callback(connection, payload, **kwargs) —
            the first positional arg is the websocket connection itself, not `self`. Keep the
            throwaway `_conn` param (don't name it `self`) so this closure's own reference to
            the outer DeepgramSTTService instance's `self` isn't shadowed.
            """
            self._handle_transcript_result(session, result)
        
        def on_error(_conn, error, **kwargs):
            """Handle errors."""
            logger.error(f"Deepgram error in session {session_id}: {error}")
        
        def on_close(_conn, *args, **kwargs):
            """Handle connection close - trigger reconnect if it should be active."""
            logger.info(f"Deepgram connection closed for session {session_id}")
            session.is_active = False
            if session.should_be_active:
                # Fires from the SDK's background thread, same as on_message —
                # create_task() would raise "no running event loop" here too.
                if session.event_loop is not None:
                    asyncio.run_coroutine_threadsafe(
                        self._reconnect_deepgram(session), session.event_loop
                    )
                else:
                    logger.error(f"No event loop captured; cannot reconnect session {session_id}")
        
        # Register event handlers
        dg_connection.on(LiveTranscriptionEvents.Transcript, on_message)
        dg_connection.on(LiveTranscriptionEvents.Error, on_error)
        dg_connection.on(LiveTranscriptionEvents.Close, on_close)
        
        # Configure live transcription options
        options = LiveOptions(
            model=settings.deepgram_model,
            language=settings.deepgram_language,
            punctuate=settings.deepgram_punctuate,
            diarize=settings.deepgram_diarize,
            smart_format=settings.deepgram_smart_format,
            encoding="linear16",
            channels=1,
            sample_rate=16000,
            interim_results=True,
            endpointing=300,  # 300ms of silence triggers final
        )
        
        # Start the connection
        if dg_connection.start(options) is False:
            raise RuntimeError(f"Failed to start Deepgram connection for session {session_id}")
        
        session.deepgram_connection = dg_connection
        session.is_active = True
        self._sessions[session_id] = session
        
        # Start keepalive task
        async def keepalive_loop():
            while session.is_active and session.should_be_active:
                try:
                    await asyncio.sleep(10)
                    if session.deepgram_connection and session.is_active:
                        session.deepgram_connection.send(json.dumps({"type": "KeepAlive"}))
                        logger.debug(f"Sent keepalive heartbeat for STT session {session_id}")
                except Exception as ke:
                    logger.debug(f"Error in keepalive loop: {ke}")
                    
        session.keepalive_task = asyncio.create_task(keepalive_loop())
        
        logger.info(f"Started STT session {session_id}")
        return session

    async def _reconnect_deepgram(self, session: STTSession) -> None:
        """Reconnect Deepgram connection for a session with exponential backoff."""
        if not session.should_be_active:
            return
            
        logger.info(f"Deepgram connection lost. Reconnecting session {session.session_id}...")
        
        # Clean up old connection details
        session.is_active = False
        if session.deepgram_connection:
            try:
                session.deepgram_connection.finish()
            except Exception:
                pass
            session.deepgram_connection = None
            
        if session.keepalive_task:
            session.keepalive_task.cancel()
            session.keepalive_task = None
            
        attempt = 0
        max_attempts = 5
        
        while session.should_be_active and attempt < max_attempts:
            attempt += 1
            session.reconnect_attempts += 1
            delay = min(2 * attempt, 15)
            
            logger.info(f"Deepgram reconnect attempt {attempt}/{max_attempts} in {delay}s...")
            await asyncio.sleep(delay)
            
            if not session.should_be_active:
                return
                
            try:
                client = self._get_client()
                dg_connection = client.listen.websocket.v("1")
                
                def on_message(_conn, result, **kwargs):
                    self._handle_transcript_result(session, result)
                    
                def on_error(_conn, error, **kwargs):
                    logger.error(f"Deepgram error in session {session.session_id}: {error}")
                    
                def on_close(_conn, *args, **kwargs):
                    logger.info(f"Deepgram connection closed for session {session.session_id}")
                    session.is_active = False
                    if session.should_be_active:
                        if session.event_loop is not None:
                            asyncio.run_coroutine_threadsafe(
                                self._reconnect_deepgram(session), session.event_loop
                            )
                        else:
                            logger.error(f"No event loop captured; cannot reconnect session {session.session_id}")
                
                dg_connection.on(LiveTranscriptionEvents.Transcript, on_message)
                dg_connection.on(LiveTranscriptionEvents.Error, on_error)
                dg_connection.on(LiveTranscriptionEvents.Close, on_close)
                
                options = LiveOptions(
                    model=settings.deepgram_model,
                    language=settings.deepgram_language,
                    punctuate=settings.deepgram_punctuate,
                    diarize=settings.deepgram_diarize,
                    smart_format=settings.deepgram_smart_format,
                    encoding="linear16",
                    channels=1,
                    sample_rate=16000,
                    interim_results=True,
                    endpointing=300,
                )
                
                if dg_connection.start(options) is not False:
                    session.deepgram_connection = dg_connection
                    session.is_active = True
                    logger.info(f"Deepgram successfully reconnected on attempt {attempt}")
                    
                    # Restart keepalive
                    async def keepalive_loop():
                        while session.is_active and session.should_be_active:
                            try:
                                await asyncio.sleep(10)
                                if session.deepgram_connection and session.is_active:
                                    session.deepgram_connection.send(json.dumps({"type": "KeepAlive"}))
                            except Exception as ke:
                                logger.debug(f"Error in keepalive loop: {ke}")
                                
                    session.keepalive_task = asyncio.create_task(keepalive_loop())
                    return
            except Exception as e:
                logger.error(f"Deepgram reconnection attempt {attempt} failed: {e}")
                
        logger.error(f"Failed to reconnect Deepgram after {max_attempts} attempts.")

    def _handle_transcript_result(
        self, session: STTSession, result: LiveTranscriptionResponse
    ) -> None:
        """Process a transcription result from Deepgram."""
        if not result.channel or not result.channel.alternatives:
            return
        
        alternative = result.channel.alternatives[0]
        if not alternative.transcript:
            return
        
        is_final = result.is_final
        
        # Extract speaker info from diarization
        speaker_id = 0
        if alternative.words and settings.deepgram_diarize:
            # Get the most common speaker in this segment
            speakers = [w.speaker for w in alternative.words if w.speaker is not None]
            if speakers:
                speaker_id = max(set(speakers), key=speakers.count)
        
        # NOTE: role identification is intentionally NOT done here anymore.
        # speaker_manager.normalize_chunk() (called from _emit_transcript_chunk
        # below, via get_speaker_manager(session_id)) is the single source of
        # truth for diarization-id -> role mapping: it accumulates keyword
        # evidence across multiple utterances before locking a guess, and it's
        # also what the recruiter's manual "Tag as Recruiter/Candidate" button
        # in the overlay writes into. A second, independent keyword guesser
        # here used to run first and get silently overwritten by
        # normalize_chunk every single time — dead code that also risked
        # diverging from the real mapping. Leave speaker_type as UNKNOWN here;
        # normalize_chunk fills in the real role a few lines downstream.
        segment = TranscriptSegment(
            text=alternative.transcript,
            speaker=speaker_id,
            speaker_type=SpeakerType.UNKNOWN,
            start=result.start if hasattr(result, 'start') else 0.0,
            end=(result.start + result.duration) if hasattr(result, 'duration') and result.duration else (result.start + 1.0),
            confidence=alternative.confidence or 0.0,
            is_final=is_final,
        )
        
        if is_final:
            session.transcript_segments.append(segment)
            self._emit_transcript_chunk(session, segment)
        else:
            logger.debug(f"Interim transcript: {segment.text}")

    def _emit_transcript_chunk(
        self, session: STTSession, segment: TranscriptSegment
    ) -> None:
        """Emit a transcript chunk for processing."""
        if session.on_transcript is None:
            return
        
        chunk = TranscriptChunk(
            session_id=session.session_id,
            speaker=segment.speaker_type.value,
            text=segment.text,
            sequence_no=session.sequence_counter,
            start_seconds=segment.start,
            end_seconds=segment.end,
            confidence=segment.confidence,
        )
        session.sequence_counter += 1

        try:
            chunk = get_speaker_manager(session.session_id).normalize_chunk(
                chunk,
                diarization_id=segment.speaker,
            )
            if asyncio.iscoroutinefunction(session.on_transcript):
                if session.event_loop is None:
                    logger.error(
                        f"[{session.session_id}] No event loop captured for STT "
                        "session — dropping transcript chunk."
                    )
                else:
                    # This callback runs on the Deepgram SDK's own background
                    # thread, not on the asyncio loop. create_task() would
                    # raise "no running event loop" here and get swallowed
                    # below, silently dropping every transcript. Hand the
                    # coroutine back to the real loop instead.
                    asyncio.run_coroutine_threadsafe(
                        session.on_transcript(chunk), session.event_loop
                    )
            else:
                session.on_transcript(chunk)
        except Exception as e:
            logger.error(f"Error in transcript callback: {e}", exc_info=True)

    async def send_audio(
        self, session_id: str, audio_data: bytes
    ) -> bool:
        """Send audio data to Deepgram for transcription."""
        session = self._sessions.get(session_id)
        if session is None or session.deepgram_connection is None or not session.is_active:
            return False
        
        try:
            return session.deepgram_connection.send(audio_data)
        except Exception as e:
            logger.warning(f"Failed to send audio to Deepgram connection: {e}")
            return False

    async def end_session(self, session_id: str) -> list[TranscriptSegment]:
        """End an STT session and return final transcript."""
        session = self._sessions.get(session_id)
        if session is None:
            return []
        
        session.should_be_active = False
        session.is_active = False
        
        if session.keepalive_task:
            session.keepalive_task.cancel()
            session.keepalive_task = None
            
        if session.deepgram_connection:
            try:
                session.deepgram_connection.finish()
            except Exception:
                pass
            session.deepgram_connection = None
        
        final_segments = session.transcript_segments
        del self._sessions[session_id]
        
        logger.info(f"Ended STT session {session_id} with {len(final_segments)} segments")
        return final_segments

    def get_session(self, session_id: str) -> STTSession | None:
        """Get an active STT session."""
        return self._sessions.get(session_id)

    async def transcribe_file(
        self, audio_path: str, session_id: str | None = None
    ) -> list[TranscriptSegment]:
        """Transcribe an audio file (batch mode)."""
        client = self._get_client()
        
        with open(audio_path, "rb") as audio:
            response = await asyncio.to_thread(
                client.listen.prerecorded.v("1").transcribe_file,
                audio,
                options={
                    "model": settings.deepgram_model,
                    "language": settings.deepgram_language,
                    "punctuate": settings.deepgram_punctuate,
                    "diarize": settings.deepgram_diarize,
                    "smart_format": settings.deepgram_smart_format,
                }
            )
        
        segments = []
        if response.results and response.results.channels:
            channel = response.results.channels[0]
            if channel.alternatives:
                for word in channel.alternatives[0].words or []:
                    segments.append(TranscriptSegment(
                        text=word.punctuated_word if hasattr(word, 'punctuated_word') else word.word,
                        speaker=word.speaker or 0,
                        speaker_type=SpeakerType.UNKNOWN,
                        start=word.start,
                        end=word.end,
                        confidence=word.confidence or 0.0,
                        is_final=True,
                    ))
        
        return segments


class MockSTTService:
    """Mock STT service for testing without Deepgram."""

    def __init__(self) -> None:
        self._sessions: dict[str, STTSession] = {}

    async def start_session(
        self,
        session_id: str,
        on_transcript: Callable[[TranscriptChunk], None] | None = None,
    ) -> STTSession:
        """Start a mock STT session."""
        session = STTSession(
            session_id=session_id,
            on_transcript=on_transcript,
            is_active=True,
            should_be_active=True,
        )
        self._sessions[session_id] = session
        logger.info(f"Started mock STT session {session_id}")
        return session

    async def send_audio(self, session_id: str, audio_data: bytes) -> bool:
        """Mock send audio - does nothing."""
        return True

    async def end_session(self, session_id: str) -> list[TranscriptSegment]:
        """End mock session."""
        session = self._sessions.pop(session_id, None)
        return session.transcript_segments if session else []

    def get_session(self, session_id: str) -> STTSession | None:
        """Get mock session."""
        return self._sessions.get(session_id)

    async def transcribe_file(
        self, audio_path: str, session_id: str | None = None
    ) -> list[TranscriptSegment]:
        """Mock file transcription."""
        return []


# Global STT service instance
_stt_service: DeepgramSTTService | MockSTTService | None = None


def get_stt_service() -> DeepgramSTTService | MockSTTService:
    """Get or create the STT service."""
    global _stt_service
    if _stt_service is None:
        if settings.deepgram_api_key:
            _stt_service = DeepgramSTTService()
        else:
            logger.warning("Deepgram API key not set, using mock STT service")
            _stt_service = MockSTTService()
    return _stt_service