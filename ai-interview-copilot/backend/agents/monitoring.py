"""
Monitoring Agent - Reasoning tier.

Monitors the overall interview health and quality, tracking metrics like
coverage gaps, time management, and interview balance. Alerts recruiters
to issues that need attention.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an interview quality monitor. Analyze the interview progress and health.

Evaluate the interview against these dimensions:
1. **Coverage**: Are key job requirements being explored?
2. **Balance**: Is there a healthy back-and-forth, or too much talking from either side?
3. **Depth**: Are questions probing deeply enough, or staying surface-level?
4. **Red flags**: Any concerning patterns (evasive answers, contradictions, etc.)
5. **Time**: Is time being used well?

Respond with ONLY a JSON object:
{
    "overall_health": "healthy|needs_attention|critical",
    "metrics": {
        "coverage_score": 0.0-1.0,
        "balance_score": 0.0-1.0,
        "depth_score": 0.0-1.0,
        "time_efficiency": 0.0-1.0
    },
    "alerts": [
        {
            "type": "coverage_gap|balance_issue|shallow_probing|time_warning|red_flag",
            "severity": "info|warning|critical",
            "message": "what to alert",
            "suggestion": "what to do about it"
        }
    ],
    "uncovered_requirements": ["requirement1", "requirement2"],
    "recommendation": "Brief actionable recommendation"
}
"""


def should_run(state: InterviewState) -> bool:
    """Run periodically throughout the interview."""
    if state.status in {"ENDED", "completed"}:
        return len(state.transcript) > 0
    candidate_responses = [c for c in state.transcript if c.speaker == "candidate"]
    recruiter_responses = [c for c in state.transcript if c.speaker == "recruiter"]
    
    # Run after every 4 exchanges (8 total utterances)
    total_utterances = len(candidate_responses) + len(recruiter_responses)
    return total_utterances >= 8 and total_utterances % 8 == 0


def run(state: InterviewState) -> AgentOutput | None:
    """Monitor interview health and quality."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    # Calculate some basic metrics
    candidate_responses = [c for c in state.transcript if c.speaker == "candidate"]
    recruiter_responses = [c for c in state.transcript if c.speaker == "recruiter"]
    
    total_candidate_words = sum(len(c.text.split()) for c in candidate_responses)
    total_recruiter_words = sum(len(c.text.split()) for c in recruiter_responses)
    
    # Build interview summary
    transcript_summary = "\n".join(
        f"{c.speaker}: {c.text[:100]}..." if len(c.text) > 100 else f"{c.speaker}: {c.text}"
        for c in state.transcript[-20:]
    )
    
    user_prompt = f"""
Job Description Requirements:
{state.context.job_description or "(not provided)"}

Interview Statistics:
- Candidate responses: {len(candidate_responses)}
- Recruiter questions/statements: {len(recruiter_responses)}
- Approximate candidate word count: {total_candidate_words}
- Approximate recruiter word count: {total_recruiter_words}
- Questions asked so far: {len(state.asked_questions)}
- Mandatory HR questions covered: {len([q for q in state.context.mandatory_hr_questions if any(q in a for a in state.asked_questions)])}/{len(state.context.mandatory_hr_questions)}

Recent transcript excerpt:
{transcript_summary}

Evaluate the interview health and identify any issues.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.MONITORING,
        max_tokens=600,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    # Add timestamp
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    
    return AgentOutput(
        agent_name="monitoring",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )