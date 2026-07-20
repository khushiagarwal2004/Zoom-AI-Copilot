"""
Report generation service.

Assembles a durable InterviewReport from all agent outputs accumulated
during the session, then persists it to PostgreSQL via the repository.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from models import InterviewState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------

def _md_section(title: str, content: str) -> str:
    return f"\n## {title}\n\n{content}\n"


def _md_bullet(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "_None_"


def _safe(d: dict, *keys: str, default: Any = "") -> Any:
    """Safely traverse nested dicts."""
    val = d
    for k in keys:
        if not isinstance(val, dict):
            return default
        val = val.get(k, default)
    return val


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _speaker_stats(transcript: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-role turn counts and word counts for the report's speaker-stats
    section. `transcript` is a list of plain dicts (either straight from
    db.get_transcript, or TranscriptChunk.model_dump() as a fallback)."""
    stats: dict[str, dict[str, int]] = {}
    for chunk in transcript:
        role = chunk.get("role") or chunk.get("speaker") or "unknown"
        entry = stats.setdefault(role, {"turns": 0, "words": 0})
        entry["turns"] += 1
        entry["words"] += len((chunk.get("text") or "").split())
    return stats


def build_report_payload(
    state: InterviewState,
    agent_outputs_by_name: dict[str, list[dict]],
    full_transcript: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct the JSON payload for an interview report.

    `full_transcript` should be the entire session transcript pulled via
    db.get_transcript(session_id, limit=None) — NOT state.transcript, which
    is only the last 50 utterances (Redis rolling window / TRANSCRIPT_WINDOW).
    Falls back to state.transcript if the DB pull came back empty (e.g. DB
    unavailable), so a report can still be produced, just possibly truncated.
    """
    transcript = full_transcript if full_transcript else [c.model_dump() for c in state.transcript]

    candidate_turns = [c for c in transcript if (c.get("role") or c.get("speaker")) == "candidate"]
    recruiter_turns = [c for c in transcript if (c.get("role") or c.get("speaker")) == "recruiter"]

    # Per product scope, only question_gen and reminder actually run (see
    # graph/orchestrator.py). Pull their full history, not just skill_scoring
    # / recommendation / resume_verification / monitoring / timeline, which
    # never populate because those agents are intentionally not wired in.
    question_gen_outputs = agent_outputs_by_name.get("question_gen") or []
    reminder_outputs = agent_outputs_by_name.get("reminder") or []
    latest_reminder = reminder_outputs[-1] if reminder_outputs else {}

    return {
        "session_id": state.session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": state.status,
        "duration_exchanges": len(candidate_turns) + len(recruiter_turns),
        "candidate_response_count": len(candidate_turns),
        "recruiter_question_count": len(recruiter_turns),
        "questions_asked": state.asked_questions,
        "transcript": transcript,
        "speaker_stats": _speaker_stats(transcript),
        "participants": [p.model_dump() for p in state.participants],
        "suggested_next_question": state.suggested_next_question,
        "question_gen_history": [
            {"next_question": o.get("next_question"), "reason": o.get("reason")}
            for o in question_gen_outputs
        ],
        "followup_probes": state.followup_probes,
        "notes": state.notes,
        "reminders": {
            "final_mandatory_remaining": _safe(latest_reminder, "mandatory_remaining", default=[]),
            "final_time_status": _safe(latest_reminder, "time_status", default={}),
            "history": [
                {
                    "reminders": o.get("reminders", []),
                    "covered_mandatory_questions": o.get("covered_mandatory_questions", []),
                    "mandatory_remaining": o.get("mandatory_remaining", []),
                    "time_status": o.get("time_status", {}),
                    "timestamp": o.get("timestamp"),
                }
                for o in reminder_outputs
            ],
        },
        "context": {
            "has_job_description": bool(state.context.job_description),
            "has_resume": bool(state.context.resume_text),
            "mandatory_hr_questions": state.context.mandatory_hr_questions,
        },
    }


def build_report_markdown(payload: dict[str, Any]) -> str:
    """Render the report as human-readable Markdown."""
    lines: list[str] = []
    lines.append(f"# Interview Report — Session `{payload['session_id']}`\n")
    lines.append(f"_Generated: {payload['generated_at']}_  \n")
    lines.append(f"_Status: **{payload['status']}**_\n")

    # Statistics
    lines.append("## Statistics\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Candidate Responses | {payload['candidate_response_count']} |")
    lines.append(f"| Recruiter Questions | {payload['recruiter_question_count']} |")
    lines.append(f"| Total Exchanges | {payload['duration_exchanges']} |")
    lines.append(f"| Questions Asked | {len(payload['questions_asked'])} |")
    lines.append("")

    # Questions asked
    if payload["questions_asked"]:
        lines.append("## Questions Asked\n")
        for q in payload["questions_asked"]:
            lines.append(f"- {q}")
        lines.append("")

    # Speaker stats
    speaker_stats = payload.get("speaker_stats") or {}
    if speaker_stats:
        lines.append("## Speaker Stats\n")
        lines.append("| Speaker | Turns | Words |")
        lines.append("|---------|-------|-------|")
        for role, s in speaker_stats.items():
            lines.append(f"| {role} | {s.get('turns', 0)} | {s.get('words', 0)} |")
        lines.append("")

    # Participants
    participants = payload.get("participants") or []
    if participants:
        lines.append("## Participants\n")
        for p in participants:
            name = p.get("name") or "(unknown)"
            role = p.get("role", "unknown")
            lines.append(f"- **{name}** — {role}")
        lines.append("")

    # Mandatory questions remaining (from the reminder agent's final pass)
    reminders = payload.get("reminders") or {}
    remaining = reminders.get("final_mandatory_remaining") or []
    if remaining:
        lines.append("## Mandatory Questions Not Covered\n")
        for q in remaining:
            lines.append(f"- ⚠ {q}")
        lines.append("")

    # Suggested-question history from the question_gen agent
    qg_history = payload.get("question_gen_history") or []
    if qg_history:
        lines.append("## Suggested Questions During Interview\n")
        for entry in qg_history:
            q = entry.get("next_question")
            if q:
                lines.append(f"- {q}")
        lines.append("")

    # Follow-up probes
    probes = payload.get("followup_probes") or []
    if probes:
        lines.append("## Follow-up Probes\n")
        for probe in probes:
            lines.append(f"- {probe}")
        lines.append("")

    # Recommendation
    rec = payload.get("recommendation") or {}
    if rec:
        lines.append("## Hiring Recommendation\n")
        decision = rec.get("recommendation", "N/A").replace("_", " ").title()
        confidence = rec.get("confidence", 0)
        lines.append(f"**Decision:** {decision}  ")
        lines.append(f"**Confidence:** {confidence:.0%}  \n")
        summary = rec.get("summary", "")
        if summary:
            lines.append(f"{summary}\n")

        strengths = rec.get("strengths") or []
        if strengths:
            lines.append("### Strengths\n")
            for s in strengths:
                lines.append(f"- **{s.get('area', '')}**: {s.get('evidence', '')}")
            lines.append("")

        concerns = rec.get("concerns") or []
        if concerns:
            lines.append("### Concerns\n")
            for c in concerns:
                lines.append(
                    f"- **{c.get('area', '')}** [{c.get('severity', '')}]: "
                    f"{c.get('issue', '')}"
                )
            lines.append("")

        follow_ups = rec.get("follow_up_actions") or []
        if follow_ups:
            lines.append("### Follow-up Actions\n")
            for f in follow_ups:
                lines.append(
                    f"- [{f.get('priority', '').upper()}] {f.get('action', '')}"
                )
            lines.append("")

    # Skill Scores
    skill = payload.get("skill_assessment") or {}
    skills_assessed = skill.get("skills_assessed") or []
    if skills_assessed:
        lines.append("## Skill Assessment\n")
        lines.append("| Skill | Score | Confidence | Evidence |")
        lines.append("|-------|-------|------------|---------|")
        for s in skills_assessed:
            lines.append(
                f"| {s.get('skill_name', '')} "
                f"| {s.get('score', 0):.0%} "
                f"| {s.get('confidence', 0):.0%} "
                f"| {s.get('evidence', '')[:80]} |"
            )
        lines.append("")
        top_strength = skill.get("top_strength", "")
        top_gap = skill.get("top_gap", "")
        if top_strength:
            lines.append(f"**Top Strength:** {top_strength}  ")
        if top_gap:
            lines.append(f"**Top Gap:** {top_gap}  ")
        lines.append("")

    # Resume verification
    rv = payload.get("resume_verification") or {}
    if rv:
        lines.append("## Resume Verification\n")
        verified = rv.get("verified_claims") or []
        unverified = rv.get("unverified_claims") or []
        if verified:
            lines.append("**Verified Claims:**")
            for v in verified:
                lines.append(f"- ✓ {v}")
        if unverified:
            lines.append("\n**Unverified / Red Flags:**")
            for u in unverified:
                lines.append(f"- ⚠ {u}")
        lines.append("")

    # Monitoring flags
    mon = payload.get("monitoring_flags") or {}
    flags = mon.get("flags") or []
    if flags:
        lines.append("## Monitoring Flags\n")
        for flag in flags:
            lines.append(f"- [{flag.get('severity', 'info').upper()}] {flag.get('message', '')}")
        lines.append("")

    # Notes
    notes_list = payload.get("notes") or []
    if notes_list:
        lines.append("## Interview Notes\n")
        for note in notes_list:
            category = note.get("category", "general")
            content = note.get("content", "")
            if content:
                lines.append(f"- **[{category}]** {content}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def generate_and_store_report(session_id: str) -> dict[str, Any]:
    """
    Generate the final interview report for a session and persist it.

    This pulls all agent_outputs from the DB, builds JSON + Markdown,
    stores the report, and persists structured data (skill scores,
    timeline events, recommendations) to their respective tables.

    Returns the report JSON payload.
    """
    from db.repository import db
    from state import get_store

    logger.info(f"[{session_id}] Generating interview report…")

    # ---- 1. Load interview state from Redis / fallback -------------------
    store = await get_store()
    state = await store.get(session_id)
    if state is None:
        logger.warning(f"[{session_id}] State not found in store; building minimal state")
        from models import InterviewState
        state = InterviewState(session_id=session_id, status="ENDED")

    # ---- 2. Load the full transcript from DB (not the 50-item Redis window,
    #         which is all `state.transcript` above would give us) ---------
    try:
        full_transcript = await db.get_transcript(session_id, limit=None)
    except Exception as e:
        logger.warning(f"[{session_id}] Failed to load full transcript from DB, falling back to in-memory window: {e}")
        full_transcript = []

    # ---- 3. Load all agent outputs from DB ------------------------------
    raw_outputs = await db.get_agent_outputs(session_id)

    # Group by agent name, keeping only the payload dict
    import json
    outputs_by_name: dict[str, list[dict]] = {}
    for row in raw_outputs:
        name = row["agent_name"]
        try:
            payload = row["payload"] if isinstance(row["payload"], dict) else json.loads(row["payload"])
        except Exception:
            payload = {}
        outputs_by_name.setdefault(name, []).append(payload)

    # ---- 4. Build report -------------------------------------------------
    json_payload = build_report_payload(state, outputs_by_name, full_transcript)
    markdown = build_report_markdown(json_payload)

    # ---- 5. Persist report -----------------------------------------------
    await db.store_report(session_id, json_payload, markdown)
    logger.info(f"[{session_id}] Report stored in DB")

    # ---- 6. Persist structured data from latest agent outputs ------------

    # Skill scores
    skill_data = (outputs_by_name.get("skill_scoring") or [{}])[-1]
    for skill in skill_data.get("skills_assessed") or []:
        skill_name = skill.get("skill_name")
        score = skill.get("score")
        if skill_name and score is not None:
            try:
                await db.upsert_skill_score(
                    session_id=session_id,
                    skill_name=skill_name,
                    score=float(score),
                    evidence=skill.get("evidence"),
                    confidence=skill.get("confidence"),
                )
            except Exception as e:
                logger.warning(f"[{session_id}] Failed to persist skill score {skill_name}: {e}")

    # Timeline events
    for tl_payload in outputs_by_name.get("timeline") or []:
        for event in tl_payload.get("events") or []:
            try:
                await db.add_timeline_event(
                    session_id=session_id,
                    event_type=event.get("event_type", "general"),
                    title=event.get("title", ""),
                    description=event.get("description"),
                    severity=event.get("severity", "info"),
                )
            except Exception as e:
                logger.warning(f"[{session_id}] Failed to persist timeline event: {e}")

    # Recommendations
    rec_data = (outputs_by_name.get("recommendation") or [{}])[-1]
    rec_decision = rec_data.get("recommendation", "")
    rec_summary = rec_data.get("summary", "")
    if rec_decision:
        try:
            await db.add_recommendation(
                session_id=session_id,
                recommendation_type="hiring_decision",
                title=rec_decision.replace("_", " ").title(),
                rationale=rec_summary,
                priority=10,
            )
        except Exception as e:
            logger.warning(f"[{session_id}] Failed to persist recommendation: {e}")

    for action in rec_data.get("follow_up_actions") or []:
        try:
            priority_map = {"high": 8, "medium": 5, "low": 2}
            await db.add_recommendation(
                session_id=session_id,
                recommendation_type="follow_up_action",
                title=action.get("action", ""),
                rationale=action.get("reason"),
                priority=priority_map.get(action.get("priority", "low"), 2),
            )
        except Exception as e:
            logger.warning(f"[{session_id}] Failed to persist follow-up action: {e}")

    logger.info(f"[{session_id}] Structured data persisted; report generation complete")
    return json_payload