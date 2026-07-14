"""
Recommendation Agent - Reasoning tier.

Generates hiring recommendations and summary insights at the end of the interview
or periodically as requested. Synthesizes data from all other agents.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are a hiring recommendation assistant. Synthesize interview data into actionable insights.

Based on all available information, provide:
1. Overall recommendation (strong hire / hire / lean hire / no hire)
2. Key strengths demonstrated
3. Key concerns or gaps
4. Specific follow-up actions

Respond with ONLY a JSON object:
{
    "recommendation": "strong_hire|hire|lean_hire|no_hire|needs_more_info",
    "confidence": 0.0-1.0,
    "strengths": [
        {
            "area": "skill or competency",
            "evidence": "what was demonstrated",
            "significance": "why this matters"
        }
    ],
    "concerns": [
        {
            "area": "skill or competency",
            "issue": "what's concerning",
            "severity": "minor|moderate|major",
            "mitigation": "how to address"
        }
    ],
    "follow_up_actions": [
        {
            "priority": "high|medium|low",
            "action": "specific action item",
            "reason": "why this matters"
        }
    ],
    "best_fit_roles": ["role suggestions based on demonstrated strengths"],
    "summary": "2-3 sentence executive summary",
    "interview_score": 0-100
}

Be objective and evidence-based. If insufficient data, acknowledge it.
"""


def should_run(state: InterviewState) -> bool:
    """Run towards the end of the interview or when explicitly requested."""
    candidate_responses = [c for c in state.transcript if c.speaker == "candidate"]
    recruiter_responses = [c for c in state.transcript if c.speaker == "recruiter"]
    
    # Run after 8+ candidate responses (substantial interview)
    # or when interview seems to be wrapping up
    return len(candidate_responses) >= 8


def run(state: InterviewState) -> AgentOutput | None:
    """Generate hiring recommendation based on interview data."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    # Gather interview data
    candidate_responses = [
        c.text for c in state.transcript if c.speaker == "candidate"
    ]
    recruiter_responses = [
        c.text for c in state.transcript if c.speaker == "recruiter"
    ]
    
    # Calculate statistics
    total_candidate_words = sum(len(r.split()) for r in candidate_responses)
    questions_asked = len(state.asked_questions)
    
    # Check for mandatory questions coverage
    mandatory_covered = sum(
        1 for q in state.context.mandatory_hr_questions
        if any(q.lower() in a.lower() for a in state.asked_questions)
    )
    mandatory_total = len(state.context.mandatory_hr_questions)
    
    # Build comprehensive prompt
    user_prompt = f"""
INTERVIEW DATA SYNTHESIS

Job Description:
{state.context.job_description or "(not provided)"}

Resume Summary:
{state.context.resume_text[:500] + "..." if state.context.resume_text and len(state.context.resume_text) > 500 else state.context.resume_text or "(not provided)"}

Interview Statistics:
- Candidate responses: {len(candidate_responses)}
- Total candidate words: {total_candidate_words}
- Questions asked: {questions_asked}
- Mandatory questions covered: {mandatory_covered}/{mandatory_total}

Key Questions Asked:
{chr(10).join(['- ' + q for q in state.asked_questions[-10:]]) if state.asked_questions else "(none tracked)"}

Notes from Interview:
{chr(10).join(['- [' + n.get('category', 'general') + '] ' + n.get('content', '') for n in state.notes[-10:]]) if state.notes else "(no notes yet)"}

Follow-up Probes Generated:
{chr(10).join(['- ' + p for p in state.followup_probes[-5:]]) if state.followup_probes else "(none)"}

Recent Transcript Excerpt:
{chr(10).join([f"[{c.speaker}] {c.text[:150]}{'...' if len(c.text) > 150 else ''}" for c in state.transcript[-15:]])}

Based on all this data, provide a hiring recommendation.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.RECOMMENDATION,
        max_tokens=1000,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    # Add timestamp
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    result["interview_duration_estimate"] = f"{len(candidate_responses) + len(recruiter_responses)} exchanges"
    
    return AgentOutput(
        agent_name="recommendation",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )