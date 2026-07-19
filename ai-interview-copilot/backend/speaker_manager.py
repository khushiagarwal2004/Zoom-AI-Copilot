"""Participant and speaker-role mapping for live interviews."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable

from config import settings
from models import Participant, SpeakerRole, TranscriptChunk


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class SpeakerManager:
    """Keeps Zoom participants and STT diarization IDs mapped to roles."""

    session_id: str
    participants: dict[str, Participant] = field(default_factory=dict)
    diarization_to_participant: dict[str, str] = field(default_factory=dict)
    # Rolling keyword-score tally per diarization id, used to avoid locking
    # a role from a single (possibly uninformative) opening line.
    _role_scores: dict[str, dict[str, int]] = field(default_factory=dict)

    # A role guess needs at least this many scored utterances...
    MIN_UTTERANCES_BEFORE_LOCK = 2
    # ...and this much of a lead over the other role...
    MIN_SCORE_MARGIN = 2
    # ...before it's written to participant.role. Below that, role stays
    # "unknown" and keeps getting re-evaluated on every new utterance.

    def load_participants(self, participants: Iterable[Participant | dict]) -> None:
        for participant in participants:
            p = participant if isinstance(participant, Participant) else Participant(**participant)
            self.participants[p.participant_id] = p

    def observe_participant(
        self,
        participant_id: str,
        name: str = "",
        email: str = "",
        role: SpeakerRole = "unknown",
        metadata: dict | None = None,
    ) -> Participant:
        existing = self.participants.get(participant_id)
        is_bot = self._looks_like_bot(name=name, email=email)
        if existing:
            existing.name = name or existing.name
            existing.email = email or existing.email
            existing.role = role if role != "unknown" else existing.role
            existing.is_bot = existing.is_bot or is_bot
            existing.metadata.update(metadata or {})
            return existing

        participant = Participant(
            participant_id=participant_id,
            name=name,
            email=email,
            role="bot" if is_bot else role,
            is_bot=is_bot,
            metadata=metadata or {},
        )
        self.participants[participant_id] = participant
        return participant

    def set_known_role(self, diarization_id: str | int, role: SpeakerRole) -> Participant | None:
        """Deterministically assign a role for a diarization id, bypassing
        keyword guessing entirely. Use this when you have a reliable
        external signal — e.g. Zoom's participant list tells you who the
        host is (via GET /zoom/meeting/{id}/participants, already in your
        codebase), and in a 1:1 interview the host is virtually always the
        recruiter. This is far more reliable than text heuristics and
        should be preferred wherever you can wire it up.
        """
        diar_key = str(diarization_id)
        participant_id = self.diarization_to_participant.get(diar_key)
        if not participant_id or participant_id not in self.participants:
            return None
        participant = self.participants[participant_id]
        participant.role = role
        # Lock it — stop re-scoring once we know for certain.
        self._role_scores.pop(diar_key, None)
        self._role_scores[diar_key] = {"locked": 1}
        return participant

    def map_diarization_speaker(self, diarization_id: str, text: str = "") -> Participant:
        participant_id = self.diarization_to_participant.get(diarization_id)
        if participant_id and participant_id in self.participants:
            participant = self.participants[participant_id]
            if participant.role == "unknown" and participant.is_bot is False:
                self._update_role_guess(diarization_id, participant, text)
            return participant

        participant = self.observe_participant(
            participant_id=f"dg:{diarization_id}",
            name=f"Speaker {diarization_id}",
            role="unknown",
            metadata={"source": "deepgram"},
        )
        self.diarization_to_participant[diarization_id] = participant.participant_id
        if not participant.is_bot:
            self._update_role_guess(diarization_id, participant, text)
        return participant

    def _update_role_guess(self, diarization_id: str, participant: Participant, text: str) -> None:
        """Accumulate keyword-score evidence across multiple utterances
        instead of deciding from just the first thing this speaker says.
        A generic opener like 'hi, thanks for joining' shouldn't
        permanently lock someone to 'unknown'."""
        scores = self._role_scores.setdefault(diarization_id, {"recruiter": 0, "candidate": 0, "utterances": 0})
        if scores.get("locked"):
            return

        recruiter_hits, candidate_hits = self._score_text(text)
        scores["recruiter"] += recruiter_hits
        scores["candidate"] += candidate_hits
        scores["utterances"] += 1

        if scores["utterances"] < self.MIN_UTTERANCES_BEFORE_LOCK:
            return

        margin = scores["recruiter"] - scores["candidate"]
        if margin >= self.MIN_SCORE_MARGIN:
            participant.role = "recruiter"
        elif -margin >= self.MIN_SCORE_MARGIN:
            participant.role = "candidate"
        # Otherwise stays "unknown" and keeps accumulating evidence on
        # future utterances — no permanent lock until there's a clear lead.

    def normalize_chunk(
        self,
        chunk: TranscriptChunk,
        diarization_id: str | int | None = None,
    ) -> TranscriptChunk:
        if diarization_id is not None:
            participant = self.map_diarization_speaker(str(diarization_id), chunk.text)
            chunk.speaker_id = participant.participant_id
            chunk.speaker_name = participant.name
            chunk.role = participant.role
            chunk.speaker = participant.role
        elif chunk.speaker_id and chunk.speaker_id in self.participants:
            participant = self.participants[chunk.speaker_id]
            chunk.speaker_name = participant.name
            chunk.role = participant.role
            chunk.speaker = participant.role
        else:
            chunk.role = chunk.speaker
        return chunk

    def mark_left(self, participant_id: str) -> None:
        participant = self.participants.get(participant_id)
        if participant:
            participant.left_at = _now()

    def as_list(self) -> list[Participant]:
        return list(self.participants.values())

    def _looks_like_bot(self, name: str = "", email: str = "") -> bool:
        bot_name = settings.bot_name.lower()
        bot_email = settings.bot_email.lower()
        return bool(
            (bot_name and bot_name in name.lower())
            or (bot_email and bot_email == email.lower())
        )

    @staticmethod
    def _score_text(text: str) -> tuple[int, int]:
        """Return (recruiter_hits, candidate_hits) for one utterance."""
        text_lower = text.lower()
        recruiter_patterns = (
            "can you tell me",
            "tell me about",
            "what is your",
            "how did you",
            "why did you",
            "describe a time",
            "walk me through",
            "do you have",
            "what are your",
            "let's move on to",
            "next question",
            "any questions for me",
            "thanks for joining",
            "we'll be in touch",
            "?",
        )
        candidate_patterns = (
            "i have",
            "i was",
            "i worked",
            "in my previous",
            "at my company",
            "i led",
            "i managed",
            "my experience",
            "i think",
            "thank you for having me",
            "excited to be here",
            "my role was",
        )
        recruiter_score = sum(1 for pattern in recruiter_patterns if pattern in text_lower)
        candidate_score = sum(1 for pattern in candidate_patterns if pattern in text_lower)
        return recruiter_score, candidate_score


_managers: dict[str, SpeakerManager] = {}


def get_speaker_manager(session_id: str) -> SpeakerManager:
    manager = _managers.get(session_id)
    if manager is None:
        manager = SpeakerManager(session_id=session_id)
        _managers[session_id] = manager
    return manager


def remove_speaker_manager(session_id: str) -> None:
    _managers.pop(session_id, None)