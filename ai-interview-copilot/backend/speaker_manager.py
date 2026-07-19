"""Speaker identity and role normalization for interview transcripts."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from models import Participant, SpeakerRole, TranscriptChunk

logger = logging.getLogger(__name__)


@dataclass
class SpeakerManager:
    """Maps source speaker ids to stable interview participant roles."""

    session_id: str
    participants: dict[str, Participant] = field(default_factory=dict)
    source_speaker_map: dict[str, str] = field(default_factory=dict)

    def register_participants(self, participants: list[Participant]) -> None:
        for participant in participants:
            self.participants[participant.participant_id] = participant

    def register_participant(
        self,
        participant_id: str,
        display_name: str,
        role: SpeakerRole = SpeakerRole.UNKNOWN,
        zoom_user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Participant:
        participant = Participant(
            participant_id=participant_id,
            display_name=display_name,
            role=role,
            zoom_user_id=zoom_user_id,
            metadata=metadata or {},
        )
        self.participants[participant_id] = participant
        return participant

    def map_source_speaker(
        self,
        source_speaker_id: str | int,
        role_hint: SpeakerRole | None = None,
        name_hint: str | None = None,
    ) -> Participant:
        source_key = str(source_speaker_id)
        participant_id = self.source_speaker_map.get(source_key)
        if participant_id and participant_id in self.participants:
            participant = self.participants[participant_id]
            if role_hint and participant.role == SpeakerRole.UNKNOWN and role_hint != SpeakerRole.UNKNOWN:
                participant.role = role_hint
                participant.display_name = name_hint or role_hint.value.title()
            return participant

        role = role_hint or self._infer_role_from_name(name_hint) or SpeakerRole.UNKNOWN
        participant_id = f"{role.value}-{source_key}"
        participant = self.register_participant(
            participant_id=participant_id,
            display_name=name_hint or role.value.title(),
            role=role,
            metadata={"source_speaker_id": source_key},
        )
        self.source_speaker_map[source_key] = participant_id
        logger.info(
            "Mapped source speaker %s to %s (%s)",
            source_key,
            participant.display_name,
            participant.role.value,
        )
        return participant

    def normalize_chunk(
        self,
        chunk: TranscriptChunk,
        source_speaker_id: str | int | None = None,
        role_hint: SpeakerRole | None = None,
        name_hint: str | None = None,
    ) -> TranscriptChunk:
        participant = self.map_source_speaker(
            source_speaker_id if source_speaker_id is not None else chunk.speaker_id or "unknown",
            role_hint=role_hint or chunk.role,
            name_hint=name_hint or chunk.speaker_name,
        )
        chunk.speaker_id = participant.participant_id
        chunk.speaker_name = participant.display_name
        chunk.role = participant.role
        chunk.speaker = participant.role.value
        return chunk

    @staticmethod
    def _infer_role_from_name(name: str | None) -> SpeakerRole | None:
        if not name:
            return None
        normalized = name.lower()
        if "copilot" in normalized or "bot" in normalized or "ai interview" in normalized:
            return SpeakerRole.BOT
        if "recruiter" in normalized or "interviewer" in normalized:
            return SpeakerRole.RECRUITER
        if "candidate" in normalized:
            return SpeakerRole.CANDIDATE
        return None


_managers: dict[str, SpeakerManager] = {}


def get_speaker_manager(session_id: str) -> SpeakerManager:
    manager = _managers.get(session_id)
    if manager is None:
        manager = SpeakerManager(session_id=session_id)
        _managers[session_id] = manager
    return manager


def remove_speaker_manager(session_id: str) -> None:
    _managers.pop(session_id, None)
