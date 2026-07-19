"""
Timeline Agent - Reasoning tier.

Tracks key events and milestones during the interview, creating a chronological
record of important moments for post-interview review and reporting.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an interview timeline tracker. Identify significant events worth noting.

Analyze the candidate's statement and determine if it represents a notable moment:
- Major claims or accomplishments
- Red flags or concerning statements
- Strong skill demonstrations
- Notable gaps or contradictions
- Key decisions or turning points

Respond with ONLY a JSON object:
{
    "is_notable": true/false,
    "event_type": "accomplishment|red_flag|skill_demo|gap|contradiction|decision|milestone",
    "title": "Brief 3-6 word title",
    "description": "1-2 sentence description of what happened",
    "severity": "info|warning|critical",
    "tags": ["relevant", "tags"]
}

If the statement is routine or not noteworthy, return {"is_notable": false}.
"""


# Events that should always trigger timeline tracking
CRITICAL_PATTERNS = [
    "i led", "i built", "i created", "i managed", "i founded",
    "i was fired", "i quit", "i was laid off",
    "greatest achievement", "biggest challenge", "failed",
    "controversy", "lawsuit", "conflict",
]


def should_run(state: InterviewState) -> bool:
    """Run after each candidate response."""
    if state.status in {"ENDED", "completed"}:
        return len(state.transcript) > 0
    return bool(state.transcript) and state.transcript[-1].speaker == "candidate"


def run(state: InterviewState) -> AgentOutput | None:
    """Track notable moments in the interview timeline."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    last = state.transcript[-1]
    
    # Quick check for obvious notable moments
    last_lower = last.text.lower()
    is_obviously_notable = any(pattern in last_lower for pattern in CRITICAL_PATTERNS)
    
    # For routine responses, only run occasionally to save tokens
    candidate_responses = [c for c in state.transcript if c.speaker == "candidate"]
    if not is_obviously_notable and len(candidate_responses) % 2 != 0:
        return None
    
    # Get context
    prior_context = "\n".join(
        f"{c.speaker}: {c.text}"
        for c in state.transcript[-4:-1]
    )
    
    user_prompt = f"""
Interview moment to evaluate:

Prior context:
{prior_context or "(start of interview)"}

Current candidate statement:
{last.text}

Is this a notable moment? If so, capture it for the timeline.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.TIMELINE,
        max_tokens=300,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    # Add timestamp and sequence info
    if result.get("is_notable"):
        result["timestamp"] = datetime.now(timezone.utc).isoformat()
        result["sequence_no"] = last.sequence_no
    
    return AgentOutput(
        agent_name="timeline",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )