"""
Resume Verification Agent - Reasoning tier.

Cross-references candidate claims in the transcript against the resume,
flagging discrepancies or unsubstantiated claims for recruiter attention.
"""

from __future__ import annotations

import time
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are a meticulous resume verification assistant analyzing a live interview.

Your job is to cross-reference what the candidate says against their provided resume,
looking for:
1. **Discrepancies**: Claims that contradict or exaggerate the resume
2. **Unsubstantiated claims**: Major claims not supported by resume details
3. **Timeline gaps or inconsistencies**: Dates or durations that don't match
4. **Skill exaggerations**: Claims of expertise not reflected in experience

Respond with ONLY a JSON object:
{
    "verification_status": "clear|minor_concerns|major_concerns",
    "discrepancies": [
        {
            "claim": "what the candidate said",
            "resume_reality": "what the resume shows",
            "severity": "minor|moderate|major",
            "recommendation": "brief suggestion for recruiter"
        }
    ],
    "confidence_score": 0.0-1.0,
    "summary": "Brief overall assessment"
}

Only include actual discrepancies - don't flag minor wording differences.
If no concerns, return verification_status: "clear" and empty discrepancies array.
"""


def should_run(state: InterviewState) -> bool:
    """Run when there's enough transcript to analyze."""
    if state.status in {"ENDED", "completed"}:
        return bool(state.context.resume_text) and len(state.transcript) > 0
    candidate_responses = [
        c for c in state.transcript if c.speaker == "candidate"
    ]
    return len(candidate_responses) >= 3 and bool(state.context.resume_text)


def run(state: InterviewState) -> AgentOutput | None:
    """Analyze transcript against resume for discrepancies."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    # Build context with resume and candidate's statements
    candidate_statements = [
        f"[{c.sequence_no}] {c.text}"
        for c in state.transcript
        if c.speaker == "candidate"
    ]
    
    user_prompt = f"""
Resume:
{state.context.resume_text or "(not provided)"}

Job Description (for context):
{state.context.job_description or "(not provided)"}

Candidate's statements during interview:
{chr(10).join(candidate_statements[-15:])}

Verify the candidate's claims against their resume and identify any discrepancies.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.RESUME_VERIFICATION,
        max_tokens=800,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    return AgentOutput(
        agent_name="resume_verification",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )