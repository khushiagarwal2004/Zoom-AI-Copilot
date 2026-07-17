"""
Deepgram STT integration for Phase 2.

Provides streaming speech-to-text with diarization (speaker identification)
for real-time transcription during interviews.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import AsyncIterator, Callable

from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
    LiveResultResponse as LiveTranscriptionResponse,  # alias
    Speaker,
)

from config import settings
from models import TranscriptChunk

logger = logging.getLogger(__name__)


class SpeakerType(str, Enum):
    """Identify speaker role."""
    CANDIDATE = "candidate"
    RECRUITER = "recruiter"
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
    deepgram_connection: object = None
    transcript_segments: list[TranscriptSegment] = field(default_factory=list)
    speaker_mapping: dict[int, SpeakerType] = field(default_factory=dict)  # Maps Deepgram speaker ID to role
    sequence_counter: int = 0
    on_transcript: Callable[[TranscriptChunk], None] | None = None
    is_active: bool = False


class DeepgramSTTService:
    """Deepgram streaming STT service with diarization."""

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
        )
        
        # Create live transcription connection
        dg_connection = client.listen.websocket.v("1")
        
        def on_message(result: LiveTranscriptionResponse, **kwargs):
            """Handle transcription results."""
            self._handle_transcript_result(session, result)
        
        def on_error(error, **kwargs):
            """Handle errors."""
            logger.error(f"Deepgram error in session {session_id}: {error}")
        
        def on_close(**kwargs):
            """Handle connection close."""
            logger.info(f"Deepgram connection closed for session {session_id}")
            session.is_active = False
        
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
        
        logger.info(f"Started STT session {session_id}")
        return session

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
        
        # Map speaker to role (candidate/recruiter)
        speaker_type = self._identify_speaker(session, speaker_id, alternative.transcript)
        
        segment = TranscriptSegment(
            text=alternative.transcript,
            speaker=speaker_id,
            speaker_type=speaker_type,
            start=result.start if hasattr(result, 'start') else 0.0,
            end=result.start + result.duration if hasattr(result, 'duration') else 0.0,
            confidence=result.channel.alternatives[0].confidence or 0.0,
            is_final=is_final,
        )
        
        if is_final:
            session.transcript_segments.append(segment)
            self._emit_transcript_chunk(session, segment)
        else:
            # Interim result - could emit for real-time display
            logger.debug(f"Interim transcript: {segment.text}")

    def _identify_speaker(
        self, session: STTSession, speaker_id: int, text: str
    ) -> SpeakerType:
        """Identify if speaker is candidate or recruiter."""
        # Check if we've already mapped this speaker
        if speaker_id in session.speaker_mapping:
            return session.speaker_mapping[speaker_id]
        
        # Heuristics for speaker identification
        text_lower = text.lower()
        
        # Recruiter typically asks questions
        recruiter_patterns = [
            "can you tell me",
            "tell me about",
            "what is your",
            "how did you",
            "why did you",
            "describe a time",
            "walk me through",
            "do you have",
            "have you ever",
            "what are your",
        ]
        
        # Candidate typically answers
        candidate_patterns = [
            "i have",
            "i was",
            "i worked",
            "in my previous",
            "at my company",
            "i led",
            "i managed",
            "my experience",
            "i believe",
            "i think",
        ]
        
        recruiter_score = sum(1 for p in recruiter_patterns if p in text_lower)
        candidate_score = sum(1 for p in candidate_patterns if p in text_lower)
        
        # Determine speaker type
        if recruiter_score > candidate_score:
            speaker_type = SpeakerType.RECRUITER
        elif candidate_score > recruiter_score:
            speaker_type = SpeakerType.CANDIDATE
        else:
            speaker_type = SpeakerType.UNKNOWN
        
        # Store the mapping
        session.speaker_mapping[speaker_id] = speaker_type
        logger.debug(f"Mapped speaker {speaker_id} to {speaker_type}")
        
        return speaker_type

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
        )
        session.sequence_counter += 1
        
        # Call the callback asynchronously
        try:
            if asyncio.iscoroutinefunction(session.on_transcript):
                asyncio.create_task(session.on_transcript(chunk))
            else:
                session.on_transcript(chunk)
        except Exception as e:
            logger.error(f"Error in transcript callback: {e}")

    async def send_audio(
        self, session_id: str, audio_data: bytes
    ) -> bool:
        """Send audio data to Deepgram for transcription."""
        session = self._sessions.get(session_id)
        if session is None or session.deepgram_connection is None:
            logger.warning(f"No active STT session {session_id}")
            return False
        
        return session.deepgram_connection.send(audio_data)

    async def end_session(self, session_id: str) -> list[TranscriptSegment]:
        """End an STT session and return final transcript."""
        session = self._sessions.get(session_id)
        if session is None:
            return []
        
        session.is_active = False
        
        if session.deepgram_connection:
            session.deepgram_connection.finish()
            session.deepgram_connection = None
        
        # Clean up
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