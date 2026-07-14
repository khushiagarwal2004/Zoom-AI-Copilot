"""STT module for Phase 2 - Deepgram streaming speech-to-text with diarization."""
from stt.deepgram_client import (
    DeepgramSTTService,
    MockSTTService,
    get_stt_service,
    STTSession,
    TranscriptSegment,
    SpeakerType,
)

__all__ = [
    "DeepgramSTTService",
    "MockSTTService",
    "get_stt_service",
    "STTSession",
    "TranscriptSegment",
    "SpeakerType",
]