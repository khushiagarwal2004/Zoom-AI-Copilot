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
from mandatory_match import find_matching_mandatory_question
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an interview reminder assistant. Identify important items needing attention.

Check for:
1. Mandatory questions not yet asked
2. Critical job requirements not explored
3. Significant gaps in coverage
4. Time-sensitive items

You will also be given a list of "candidate mandatory questions" that a fast
keyword matcher was NOT confident were asked. Re-check the transcript for
each one: if the recruiter's actual words substantively cover that question
(even with very different phrasing), list it under "covered_mandatory_questions".
This is a semantic check the keyword matcher can't do reliably, so only rely
on the transcript text, not on the keyword matcher's guess.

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
    "covered_mandatory_questions": ["exact text of any candidate mandatory question that was actually covered"],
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
    
    # Identify mandatory questions not asked. Use the same fuzzy matcher as
    # the fast per-utterance check in main.py for consistency: scan every
    # recruiter/bot utterance so far against each mandatory question.
    recruiter_utterances = [
        c.text for c in state.transcript if c.speaker in ("recruiter", "bot")
    ]

    mandatory_asked = []
    mandatory_not_asked = []

    for q in state.context.mandatory_hr_questions:
        already = q.strip().lower() in {a.strip().lower() for a in state.asked_questions}
        fuzzy_hit = already or any(
            find_matching_mandatory_question(u, [q], already_asked=[]) for u in recruiter_utterances
        )
        if fuzzy_hit:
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
- Not yet asked (candidate mandatory questions — re-check these against the transcript below): {chr(10).join(['- ' + q for q in mandatory_not_asked]) if mandatory_not_asked else "(all covered)"}

Questions Asked So Far:
{chr(10).join(['- ' + q for q in state.asked_questions[-10:]]) if state.asked_questions else "(none yet)"}

Recent Discussion Topics:
{chr(10).join(['- ' + t for t in recent_topics]) if recent_topics else "(none)"}

Identify any reminders or gaps the recruiter should address, and check
whether any of the "not yet asked" mandatory questions were actually
covered by the recruiter's words even if phrased differently.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.REMINDER,
        max_tokens=400,
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    # Only trust LLM-reported coverage for questions we actually flagged as
    # uncertain — guards against the model inventing coverage for something
    # outside the candidate list.
    covered = [
        q for q in (result.get("covered_mandatory_questions") or [])
        if q in mandatory_not_asked
    ]
    mandatory_not_asked = [q for q in mandatory_not_asked if q not in covered]
    mandatory_asked = mandatory_asked + covered

    # Add metadata
    result["covered_mandatory_questions"] = covered
    result["mandatory_remaining"] = mandatory_not_asked
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    
    return AgentOutput(
        agent_name="reminder",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )