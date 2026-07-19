"""
Skill Scoring Agent - Reasoning tier.

Analyzes candidate responses to assess and score specific skills mentioned
in the job description. Maintains running scores that update as the interview progresses.
"""

from __future__ import annotations

import time
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are an expert skill assessment assistant helping evaluate a job candidate.

Analyze the candidate's responses and score their demonstrated skills against the job requirements.
Be objective and base scores only on evidence from their statements.

Respond with ONLY a JSON object:
{
    "skills_assessed": [
        {
            "skill_name": "name of skill from job description",
            "score": 0.0-1.0,
            "evidence": "direct quote or paraphrase from candidate showing this skill",
            "confidence": 0.0-1.0,
            "gap": "what's missing or needs verification"
        }
    ],
    "top_strength": "skill name of their strongest demonstrated ability",
    "top_gap": "skill name where they showed the weakness or no evidence",
    "overall_assessment": "brief summary"
}

Scoring guide:
- 0.8-1.0: Strong evidence with concrete examples and depth
- 0.6-0.79: Good evidence but lacks depth or specificity
- 0.4-0.59: Some evidence but vague or incomplete
- 0.2-0.39: Limited evidence, mostly claims without backing
- 0.0-0.19: No evidence or contradicted themselves

Only assess skills relevant to the job description. Focus on what can be inferred from their responses.
"""


def extract_skills_from_jd(jd: str) -> list[str]:
    """Extract key skills from job description (simple heuristic)."""
    # Common skill keywords to look for
    skill_patterns = [
        "python", "java", "javascript", "go", "golang", "rust", "c++",
        "kafka", "kubernetes", "docker", "aws", "gcp", "azure",
        "sql", "postgresql", "mongodb", "redis",
        "leadership", "communication", "teamwork", "problem-solving",
        "agile", "scrum", "ci/cd", "testing",
        "distributed systems", "microservices", "api", "rest", "graphql",
        "machine learning", "ai", "data science", "analytics",
    ]
    
    jd_lower = jd.lower()
    found = []
    for skill in skill_patterns:
        if skill in jd_lower:
            found.append(skill)
    return found


def should_run(state: InterviewState) -> bool:
    """Run periodically when candidate has provided substantive responses."""
    if state.status in {"ENDED", "completed"}:
        return len(state.transcript) > 0
    candidate_responses = [
        c for c in state.transcript if c.speaker == "candidate"
    ]
    # Run after every 3rd candidate response
    return len(candidate_responses) >= 3 and len(candidate_responses) % 3 == 0


def run(state: InterviewState) -> AgentOutput | None:
    """Assess candidate skills based on their responses."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    # Get candidate responses
    candidate_responses = [
        f"[{c.sequence_no}] {c.text}"
        for c in state.transcript
        if c.speaker == "candidate"
    ]
    
    # Extract skills from JD for context
    skills_hint = ""
    if state.context.job_description:
        skills = extract_skills_from_jd(state.context.job_description)
        if skills:
            skills_hint = f"\nKey skills to assess based on JD: {', '.join(skills)}"
    
    user_prompt = f"""
Job Description:
{state.context.job_description or "(not provided)"}
{skills_hint}

Candidate's responses:
{chr(10).join(candidate_responses[-12:])}

Assess the candidate's demonstrated skills based on their responses.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.SKILL_SCORING,
        max_tokens=800,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    return AgentOutput(
        agent_name="skill_scoring",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )