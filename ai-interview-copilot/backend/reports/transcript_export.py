"""
Exports a session's full transcript, suggested/asked questions, follow-up
probes, and mandatory-HR-question coverage to a JSON file and a
human-readable Markdown file on disk.

Called:
  - automatically when a session ends (see main.py `end_session`)
  - on demand via POST /sessions/{session_id}/export
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from models import InterviewState

try:
    from config import settings
    _EXPORT_DIR = getattr(settings, "export_dir", None) or os.environ.get(
        "EXPORT_DIR", "./data/exports"
    )
except Exception:
    _EXPORT_DIR = os.environ.get("EXPORT_DIR", "./data/exports")


def _mandatory_coverage(state: InterviewState) -> list[dict]:
    """Best-effort mapping of each mandatory question to whether it was
    covered. Relies on `asked_questions`, which is populated by the fast
    fuzzy-matcher in main.py's /transcript endpoint using the mandatory
    question's own canonical text, so a direct membership check is enough
    here without re-running any fuzzy matching.
    """
    asked_lower = {q.strip().lower() for q in state.asked_questions}
    coverage = []
    for q in state.context.mandatory_hr_questions:
        coverage.append({
            "question": q,
            "asked": q.strip().lower() in asked_lower,
        })
    return coverage


def _build_payload(state: InterviewState) -> dict:
    return {
        "session_id": state.session_id,
        "status": state.status,
        "meeting_id": state.meeting_id,
        "created_at": state.created_at.isoformat(),
        "updated_at": state.updated_at.isoformat(),
        "ended_at": state.ended_at.isoformat() if state.ended_at else None,
        "job_description": state.context.job_description,
        "resume_text": state.context.resume_text,
        "mandatory_questions": _mandatory_coverage(state),
        "suggested_next_question": state.suggested_next_question,
        "followup_probes": state.followup_probes,
        "asked_questions": state.asked_questions,
        "notes": state.notes,
        "transcript": [
            {
                "sequence_no": c.sequence_no,
                "speaker": c.speaker,
                "speaker_name": c.speaker_name,
                "text": c.text,
                "start_seconds": c.start_seconds,
                "end_seconds": c.end_seconds,
                "created_at": c.created_at.isoformat(),
            }
            for c in state.transcript
        ],
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }


def _build_markdown(payload: dict) -> str:
    lines: list[str] = []
    lines.append(f"# Interview Transcript — {payload['session_id']}")
    lines.append("")
    lines.append(f"- **Status:** {payload['status']}")
    lines.append(f"- **Meeting ID:** {payload['meeting_id'] or '(n/a)'}")
    lines.append(f"- **Started:** {payload['created_at']}")
    lines.append(f"- **Ended:** {payload['ended_at'] or '(ongoing)'}")
    lines.append("")

    lines.append("## Mandatory HR Questions")
    lines.append("")
    if payload["mandatory_questions"]:
        for item in payload["mandatory_questions"]:
            mark = "x" if item["asked"] else " "
            lines.append(f"- [{mark}] {item['question']}")
    else:
        lines.append("_None configured._")
    lines.append("")

    lines.append("## Suggested Next Question")
    lines.append("")
    lines.append(payload["suggested_next_question"] or "_None pending._")
    lines.append("")

    lines.append("## Follow-up Probes")
    lines.append("")
    if payload["followup_probes"]:
        for p in payload["followup_probes"]:
            lines.append(f"- {p}")
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    if payload["notes"]:
        for n in payload["notes"]:
            category = n.get("category", "general")
            text = n.get("text", "")
            lines.append(f"- **[{category}]** {text}")
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Full Transcript")
    lines.append("")
    if payload["transcript"]:
        for c in payload["transcript"]:
            speaker = c.get("speaker_name") or c.get("speaker") or "unknown"
            lines.append(f"**{speaker}:** {c['text']}")
            lines.append("")
    else:
        lines.append("_No transcript captured._")

    return "\n".join(lines)


def export_session(state: InterviewState, export_dir: str | None = None) -> tuple[str, str]:
    """Write JSON + MD exports for the given session state.

    Returns (json_path, md_path).
    """
    out_dir = export_dir or _EXPORT_DIR
    os.makedirs(out_dir, exist_ok=True)

    payload = _build_payload(state)
    markdown = _build_markdown(payload)

    json_path = os.path.join(out_dir, f"{state.session_id}.json")
    md_path = os.path.join(out_dir, f"{state.session_id}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    return json_path, md_path
