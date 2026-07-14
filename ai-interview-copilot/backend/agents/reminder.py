"""
Reminder Agent - Fast tier.

Tracks and reminds recruiters about important items:
- Mandatory HR questions still to ask
- Key job requirements not yet explored
- Time-based reminders (interview running long, breaks needed)
- Follow-ups from earlier in the interview
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an interview reminder assistant. Identify important items needing attention.

Check for:
1. Mandatory questions not yet asked
2. Critical job requirements not explored
3. Significant gaps in coverage
4. Time-sensitive items

Respond with ONLY a JSON object:
{
    "has_reminders": true/false,
    "reminders": [
        {
            "type": "mandatory_question|unexplored_requirement|time_check|follow_up",
            "priority": "high|medium|low",
            "message": "Brief reminder message",
            "suggested_action": "What the recruiter should do"
        }
    ],
    "time_status": {
        "estimated_progress": "on_track|behind|ahead",
        "suggestion": "time management tip if relevant"
    }
}

Be concise - recruiters are busy and need quick, actionable reminders.
"""


def should_run(state: InterviewState) -> bool:
    """Run periodically to check for reminders."""
    total_utterances = len(state.transcript)
    # Run every 5 utterances
    return total_utterances >= 5 and total_utterances % 5 == 0


def run(state: InterviewState) -> AgentOutput | None:
    """Check for and generate reminders."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    # Identify mandatory questions not asked
    mandatory_asked = []
    mandatory_not_asked = []
    
    for q in state.context.mandatory_hr_questions:
        if any(q.lower() in asked.lower() for asked in state.asked_questions):
            mandatory_asked.append(q)
        else:
            mandatory_not_asked.append(q)
    
    # Build context
    recent_topics = []
    for c in state.transcript[-10:]:
        if len(c.text.split()) > 5:  # Skip very short utterances
            recent_topics.append(c.text[:100])
    
    user_prompt = f"""
Current Interview State:

Job Description Requirements:
{state.context.job_description or "(not provided)"}

Mandatory HR Questions:
- Already asked: {len(mandatory_asked)}/{len(state.context.mandatory_hr_questions)}
- Not yet asked: {chr(10).join(['- ' + q for q in mandatory_not_asked]) if mandatory_not_asked else "(all covered)"}

Questions Asked So Far:
{chr(10).join(['- ' + q for q in state.asked_questions[-10:]]) if state.asked_questions else "(none yet)"}

Recent Discussion Topics:
{chr(10).join(['- ' + t for t in recent_topics]) if recent_topics else "(none)"}

Identify any reminders or gaps the recruiter should address.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.REMINDER,
        max_tokens=400,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    # Add metadata
    result["mandatory_remaining"] = mandatory_not_asked
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    
    return AgentOutput(
        agent_name="reminder",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )