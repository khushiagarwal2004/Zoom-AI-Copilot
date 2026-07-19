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

def build_report_payload(state: InterviewState, agent_outputs_by_name: dict[str, list[dict]]) -> dict[str, Any]:
    """Construct the JSON payload for an interview report."""
    candidate_turns = [c for c in state.transcript if c.speaker == "candidate"]
    recruiter_turns = [c for c in state.transcript if c.speaker == "recruiter"]

    # Latest outputs from key agents
    skill_scoring = (agent_outputs_by_name.get("skill_scoring") or [{}])[-1]
    recommendation = (agent_outputs_by_name.get("recommendation") or [{}])[-1]
    resume_verification = (agent_outputs_by_name.get("resume_verification") or [{}])[-1]
    monitoring = (agent_outputs_by_name.get("monitoring") or [{}])[-1]
    timeline_events = agent_outputs_by_name.get("timeline") or []
    notes_outputs = agent_outputs_by_name.get("notes") or []

    return {
        "session_id": state.session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": state.status,
        "duration_exchanges": len(candidate_turns) + len(recruiter_turns),
        "candidate_response_count": len(candidate_turns),
        "recruiter_question_count": len(recruiter_turns),
        "questions_asked": state.asked_questions,
        "skill_assessment": _safe(skill_scoring, default={}),
        "recommendation": _safe(recommendation, default={}),
        "resume_verification": _safe(resume_verification, default={}),
        "monitoring_flags": _safe(monitoring, default={}),
        "timeline_events": timeline_events,
        "notes": notes_outputs,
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

    # ---- 2. Load all agent outputs from DB ------------------------------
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

    # ---- 3. Build report -------------------------------------------------
    json_payload = build_report_payload(state, outputs_by_name)
    markdown = build_report_markdown(json_payload)

    # ---- 4. Persist report -----------------------------------------------
    await db.store_report(session_id, json_payload, markdown)
    logger.info(f"[{session_id}] Report stored in DB")

    # ---- 5. Persist structured data from latest agent outputs ------------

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
