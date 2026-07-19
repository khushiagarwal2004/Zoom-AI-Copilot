"""Final interview report generation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from db.repository import db
from models import InterviewState


def _agent_payloads(agent_outputs: list[dict[str, Any]], agent_name: str) -> list[dict[str, Any]]:
    return [
        output["payload"]
        for output in agent_outputs
        if output.get("agent_name") == agent_name
    ]


def _latest(agent_outputs: list[dict[str, Any]], agent_name: str) -> dict[str, Any]:
    payloads = _agent_payloads(agent_outputs, agent_name)
    return payloads[-1] if payloads else {}


def build_markdown_report(report: dict[str, Any]) -> str:
    meeting = report["meeting"]
    participants = report["participants"]
    transcript = report["transcript"]
    recommendation = report.get("recommendation") or {}

    lines = [
        "# Interview Report",
        "",
        "## Meeting",
        f"- Session: {report['session_id']}",
        f"- Meeting ID: {meeting.get('meeting_id') or 'unknown'}",
        f"- Meeting UUID: {meeting.get('meeting_uuid') or 'unknown'}",
        f"- Started: {meeting.get('created_at') or 'unknown'}",
        f"- Ended: {meeting.get('ended_at') or 'unknown'}",
        "",
        "## Participants",
    ]
    if participants:
        lines.extend(
            f"- {p.get('display_name', 'Unknown')} ({p.get('role', 'unknown')})"
            for p in participants
        )
    else:
        lines.append("- No participant mapping captured")

    lines.extend(["", "## Summary", recommendation.get("summary") or "No recommendation summary generated."])

    if recommendation:
        lines.extend([
            "",
            "## Recommendation",
            f"- Decision: {recommendation.get('recommendation', 'needs_more_info')}",
            f"- Confidence: {recommendation.get('confidence', 'unknown')}",
            f"- Score: {recommendation.get('interview_score', 'unknown')}",
        ])

    for section, key in [
        ("Notes", "notes"),
        ("Followups", "followups"),
        ("Flags", "flags"),
        ("Reminders", "reminders"),
        ("Suggestions", "suggestions"),
        ("Scores", "scores"),
        ("Action Items", "action_items"),
    ]:
        lines.extend(["", f"## {section}"])
        values = report.get(key) or []
        if not values:
            lines.append("- None")
        else:
            for value in values:
                lines.append(f"- {value if isinstance(value, str) else value}")

    lines.extend(["", "## Full Transcript"])
    if transcript:
        for chunk in transcript:
            speaker = chunk.get("speaker_name") or chunk.get("speaker") or "unknown"
            timestamp = chunk.get("created_at", "")
            lines.append(f"- [{timestamp}] {speaker}: {chunk.get('text', '')}")
    else:
        lines.append("- No transcript captured")

    return "\n".join(lines) + "\n"


async def generate_and_store_report(state: InterviewState) -> dict[str, Any]:
    """Generate final report from current durable and live session state."""
    agent_outputs = await db.get_agent_outputs(state.session_id)
    transcript = await db.get_transcript(state.session_id, limit=10_000)
    timeline = await db.get_timeline_events(state.session_id)
    scores = await db.get_skill_scores(state.session_id)
    recommendations = await db.get_recommendations(state.session_id)

    recommendation = _latest(agent_outputs, "recommendation")
    notes = [note for note in state.notes]
    followups = list(state.followup_probes)
    monitoring = _agent_payloads(agent_outputs, "monitoring")
    reminders = _agent_payloads(agent_outputs, "reminder")
    suggestions = _agent_payloads(agent_outputs, "question_gen")
    flags = _agent_payloads(agent_outputs, "resume_verification")

    report = {
        "session_id": state.session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meeting": {
            "meeting_id": state.meeting_id,
            "meeting_uuid": state.meeting_uuid,
            "created_at": state.created_at.isoformat(),
            "connected_at": state.connected_at.isoformat() if state.connected_at else None,
            "streaming_started_at": state.streaming_started_at.isoformat() if state.streaming_started_at else None,
            "ended_at": state.ended_at.isoformat() if state.ended_at else None,
            "metadata": state.metadata,
        },
        "participants": [p.model_dump(mode="json") for p in state.participants],
        "timeline": timeline,
        "full_transcript": transcript,
        "transcript": transcript,
        "notes": notes,
        "followups": followups,
        "flags": flags,
        "reminders": reminders,
        "suggestions": suggestions,
        "scores": scores,
        "monitoring": monitoring,
        "recommendation": recommendation or (recommendations[-1] if recommendations else {}),
        "summary": recommendation.get("summary") if recommendation else "",
        "action_items": recommendation.get("follow_up_actions", []) if recommendation else [],
        "agent_outputs": agent_outputs,
    }
    markdown = build_markdown_report(report)
    await db.store_report(state.session_id, report, markdown)
    return {"json": report, "markdown": markdown}
