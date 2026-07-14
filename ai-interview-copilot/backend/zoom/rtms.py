"""
Zoom RTMS (Real-Time Media Streaming) Handler.

Implements real-time audio streaming from Zoom meetings to our backend.
This replaces the need for Zoom transcripts API by streaming audio directly.

How it works:
    1. Zoom sends a webhook when RTMS is enabled for a meeting
    2. We connect to Zoom's WebSocket server for the media stream
    3. Audio is streamed to Deepgram for real-time transcription
    4. Transcripts are processed through our agent pipeline

Requirements:
    - Zoom RTMS must be enabled in your Zoom App
    - Deepgram API key for STT
    - Public HTTPS endpoint for webhooks
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

import httpx
import websockets

from config import settings
from models import TranscriptChunk

logger = logging.getLogger(__name__)


# =========================================================================
# RTMS Data Types
# =========================================================================

@dataclass
class RTMSConfig:
    """Configuration for RTMS connection."""
    meeting_uuid: str
    session_id: str
    signal_url: str = ""
    media_url: str = ""
    participant_id: str = ""
    participant_email: str = ""
    
    # Callbacks
    on_audio: Callable[[bytes, str, int], None] | None = None
    on_transcript: Callable[[TranscriptChunk], None] | None = None


@dataclass
class AudioChunk:
    """Audio chunk from Zoom RTMS."""
    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    encoding: str = "linear16"
    participant_id: str = ""
    timestamp: float = 0.0


@dataclass
class RTMSSession:
    """Active RTMS session."""
    session_id: str
    meeting_uuid: str
    signal_ws: Any = None
    media_ws: Any = None
    is_active: bool = False
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    # Participant mapping (Zoom participant_id -> speaker type)
    participant_map: dict[str, str] = field(default_factory=dict)
    
    # Audio buffer for Deepgram
    audio_buffer: bytearray = field(default_factory=bytearray)
    
    # Stats
    audio_chunks_received: int = 0
    bytes_received: int = 0


# =========================================================================
# RTMS Handler
# =========================================================================

class ZoomRTMSHandler:
    """
    Handles Zoom RTMS connections and audio streaming.
    
    This connects to Zoom's websocket endpoints to receive real-time
    audio from meetings and forwards it to our STT service.
    """
    
    SIGNAL_ENDPOINT = "/signal"
    MEDIA_ENDPOINT = "/media"
    
    def __init__(self) -> None:
        self._sessions: dict[str, RTMSSession] = {}
        self._meeting_to_session: dict[str, str] = {}  # meeting_uuid -> session_id
        
    async def start_rtms(
        self,
        config: RTMSConfig,
        on_transcript: Callable[[TranscriptChunk], None] | None = None,
    ) -> RTMSSession:
        """
        Start RTMS streaming for a meeting.
        
        This is called when Zoom sends a meeting.started webhook with RTMS enabled.
        """
        session = RTMSSession(
            session_id=config.session_id,
            meeting_uuid=config.meeting_uuid,
        )
        
        self._sessions[config.session_id] = session
        self._meeting_to_session[config.meeting_uuid] = config.session_id
        
        logger.info(f"RTMS session {config.session_id} created for meeting {config.meeting_uuid}")
        
        return session
    
    async def connect_signal_channel(
        self,
        session_id: str,
        signal_url: str,
        attendee_id: str,
    ) -> bool:
        """
        Connect to Zoom's signal channel WebSocket.
        
        This is where we receive control messages and participant events.
        """
        session = self._sessions.get(session_id)
        if not session:
            logger.error(f"Session {session_id} not found")
            return False
        
        try:
            logger.info(f"Connecting to signal channel: {signal_url}")
            
            headers = {
                "Authorization": f"Bearer {settings.zoom_client_secret}",
            }
            
            session.signal_ws = await websockets.connect(
                signal_url,
                extra_headers=headers,
            )
            
            logger.info(f"Signal channel connected for session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect signal channel: {e}")
            return False
    
    async def connect_media_channel(
        self,
        session_id: str,
        media_url: str,
        attendee_id: str,
    ) -> bool:
        """
        Connect to Zoom's media channel WebSocket.
        
        This is where we receive audio data.
        """
        session = self._sessions.get(session_id)
        if not session:
            logger.error(f"Session {session_id} not found")
            return False
        
        try:
            logger.info(f"Connecting to media channel: {media_url}")
            
            session.media_ws = await websockets.connect(media_url)
            
            # Send subscription message
            subscribe_msg = {
                "msg_type": "subscribe",
                "content": {
                    "tracks": ["audio"],
                    "participant_ids": ["*"],  # Subscribe to all participants
                }
            }
            await session.media_ws.send(json.dumps(subscribe_msg))
            
            # Start listening for audio
            asyncio.create_task(self._receive_media_loop(session))
            
            session.is_active = True
            logger.info(f"Media channel connected for session {session_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect media channel: {e}")
            return False
    
    async def _receive_media_loop(self, session: RTMSSession) -> None:
        """Receive and process media from Zoom."""
        try:
            async for message in session.media_ws:
                if isinstance(message, bytes):
                    await self._process_audio_binary(session, message)
                else:
                    await self._process_media_json(session, json.loads(message))
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Media channel closed for session {session.session_id}")
        except Exception as e:
            logger.error(f"Media receive error: {e}")
        finally:
            session.is_active = False
    
    async def _process_audio_binary(
        self,
        session: RTMSSession,
        data: bytes,
    ) -> None:
        """
        Process binary audio data from Zoom.
        
        Zoom RTMS sends audio in this format:
        - 4 bytes: participant_id length (uint32)
        - N bytes: participant_id string
        - 4 bytes: sample_rate (uint32)
        - 4 bytes: duration_ms (uint32)
        - Rest: audio samples (16-bit PCM)
        """
        try:
            if len(data) < 12:
                return
            
            # Parse header
            offset = 0
            pid_len = struct.unpack('<I', data[offset:offset+4])[0]
            offset += 4
            
            participant_id = data[offset:offset+pid_len].decode('utf-8')
            offset += pid_len
            
            sample_rate = struct.unpack('<I', data[offset:offset+4])[0]
            offset += 4
            
            duration_ms = struct.unpack('<I', data[offset:offset+4])[0]
            offset += 4
            
            # Extract audio
            audio_data = data[offset:]
            
            session.audio_chunks_received += 1
            session.bytes_received += len(audio_data)
            
            # Determine speaker type
            speaker = self._identify_speaker(session, participant_id)
            
            # Stream to Deepgram
            await self._forward_to_stt(session, audio_data, speaker)
            
        except Exception as e:
            logger.error(f"Error processing audio: {e}")
    
    async def _process_media_json(
        self,
        session: RTMSSession,
        message: dict,
    ) -> None:
        """Process JSON control messages from Zoom."""
        msg_type = message.get("msg_type")
        content = message.get("content", {})
        
        if msg_type == "session_started":
            logger.info(f"RTMS session started: {content}")
        
        elif msg_type == "participant_joined":
            participant_id = content.get("participant_id")
            participant_name = content.get("participant_name", "Unknown")
            logger.info(f"Participant joined: {participant_name} ({participant_id})")
        
        elif msg_type == "participant_left":
            participant_id = content.get("participant_id")
            logger.info(f"Participant left: {participant_id}")
        
        elif msg_type == "session_ended":
            logger.info(f"RTMS session ended")
            session.is_active = False
    
    def _identify_speaker(
        self,
        session: RTMSSession,
        participant_id: str,
    ) -> str:
        """
        Identify if the speaker is a candidate or recruiter.
        
        Uses heuristics and configuration to map Zoom participants to roles.
        """
        # Check if we've already identified this participant
        if participant_id in session.participant_map:
            return session.participant_map[participant_id]
        
        # TODO: Integrate with Zoom participant API to get email
        # and match against recruiter email domain
        
        # Default to unknown - will be identified later via speech patterns
        return "unknown"
    
    async def _forward_to_stt(
        self,
        session: RTMSSession,
        audio_data: bytes,
        speaker: str,
    ) -> None:
        """Forward audio to STT service (Deepgram)."""
        try:
            from stt.deepgram_client import get_stt_service
            
            stt_service = get_stt_service()
            
            # Send audio to Deepgram
            await stt_service.send_audio(session.session_id, audio_data)
            
        except Exception as e:
            logger.error(f"Error forwarding to STT: {e}")
    
    async def end_session(self, session_id: str) -> dict:
        """End an RTMS session."""
        session = self._sessions.get(session_id)
        if not session:
            return {"status": "not_found"}
        
        session.is_active = False
        
        # Close websockets
        if session.signal_ws:
            await session.signal_ws.close()
        if session.media_ws:
            await session.media_ws.close()
        
        # Clean up
        stats = {
            "session_id": session_id,
            "audio_chunks_received": session.audio_chunks_received,
            "bytes_received": session.bytes_received,
            "duration_seconds": (datetime.now(timezone.utc) - session.started_at).total_seconds(),
        }
        
        del self._sessions[session_id]
        if session.meeting_uuid in self._meeting_to_session:
            del self._meeting_to_session[session.meeting_uuid]
        
        logger.info(f"RTMS session ended: {stats}")
        return stats
    
    def get_session(self, session_id: str) -> RTMSSession | None:
        """Get an active RTMS session."""
        return self._sessions.get(session_id)
    
    def get_session_by_meeting(self, meeting_uuid: str) -> RTMSSession | None:
        """Get session by meeting UUID."""
        session_id = self._meeting_to_session.get(meeting_uuid)
        if session_id:
            return self._sessions.get(session_id)
        return None


# =========================================================================
# Global instance
# =========================================================================

_rtms_handler: ZoomRTMSHandler | None = None


def get_rtms_handler() -> ZoomRTMSHandler:
    """Get or create the RTMS handler."""
    global _rtms_handler
    if _rtms_handler is None:
        _rtms_handler = ZoomRTMSHandler()
    return _rtms_handler