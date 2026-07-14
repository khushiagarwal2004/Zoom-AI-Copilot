"""
Knowledge Explainer Agent - Reasoning tier.

Provides real-time explanations of technical concepts, acronyms, and domain-specific
terms that come up during the interview, helping recruiters understand complex topics.
"""

from __future__ import annotations

import re
import time
from typing import Any

from llm.router import AgentType, get_router
from models import AgentOutput, InterviewState

SYSTEM_PROMPT = """You are a technical knowledge explainer for recruiters who may not be domain experts.

When a technical term, acronym, or concept is mentioned in the interview, provide a clear,
concise explanation suitable for a non-technical recruiter.

Respond with ONLY a JSON object:
{
    "term_detected": "the technical term or acronym",
    "explanation": "2-3 sentence explanation for a non-technical recruiter",
    "relevance": "why this matters for the role",
    "follow_up_hint": "optional question the recruiter could ask to probe deeper",
    "difficulty_level": "beginner|intermediate|advanced"
}

Keep explanations accessible but accurate. Focus on business relevance when possible.
If the term is too basic (like "database"), skip it and return {"term_detected": null}.
"""


# Technical terms that should trigger explanations
TECHNICAL_PATTERNS = [
    # Distributed systems
    r'\b(kafka|event.?sourcing|cqrs|eventual.?consistency|distributed.?system|microservice|monolith)\b',
    # Cloud & Infrastructure
    r'\b(kubernetes|docker|container|k8s|terraform|ansible|ci.?cd|jenkins|github.?actions)\b',
    # Databases
    r'\b(postgresql|mongodb|redis|elasticsearch|cassandra|nosql|sql|acid|cap.?theorem)\b',
    # Architecture
    r'\b(rest|graphql|grpc|api.?gateway|service.?mesh|load.?balancer|reverse.?proxy)\b',
    # Languages & Frameworks
    r'\b(react|angular|vue|django|flask|fastapi|spring|express|next\.js)\b',
    # ML/AI
    r'\b(machine.?learning|deep.?learning|neural.?network|llm|transformer|gpt|embedding)\b',
    # Patterns
    r'\b(saga.?pattern|circuit.?breaker|retry|backoff|exactly.?once|idempoten)\b',
]


def extract_technical_terms(text: str) -> list[str]:
    """Extract technical terms from text."""
    text_lower = text.lower()
    found_terms = []
    
    for pattern in TECHNICAL_PATTERNS:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        found_terms.extend(matches)
    
    return list(set(found_terms))


def should_run(state: InterviewState) -> bool:
    """Run when a technical term is detected in recent candidate response."""
    if not state.transcript:
        return False
    
    last = state.transcript[-1]
    if last.speaker != "candidate":
        return False
    
    # Check for technical terms
    terms = extract_technical_terms(last.text)
    return len(terms) > 0


def run(state: InterviewState) -> AgentOutput | None:
    """Explain technical terms from the most recent candidate response."""
    if not should_run(state):
        return None

    start = time.monotonic()
    
    last = state.transcript[-1]
    
    # Get context
    prior_context = "\n".join(
        f"{c.speaker}: {c.text}"
        for c in state.transcript[-5:-1]
    )
    
    # Extract technical terms
    terms = extract_technical_terms(last.text)
    if not terms:
        return None
    
    # Focus on the most significant term (first detected)
    primary_term = terms[0]
    
    user_prompt = f"""
Job Description (for context):
{state.context.job_description or "(not provided)"}

Recent conversation:
{prior_context}

Current candidate statement:
{last.text}

Technical term to explain: {primary_term}

Provide a clear explanation of "{primary_term}" for a recruiter.
"""

    result = get_router().call_json(
        system=SYSTEM_PROMPT,
        user=user_prompt,
        agent_type=AgentType.KNOWLEDGE_EXPLAINER,
        max_tokens=400,
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    
    # Add all detected terms to payload
    result["all_terms_detected"] = terms
    
    return AgentOutput(
        agent_name="knowledge_explainer",
        session_id=state.session_id,
        payload=result,
        latency_ms=latency_ms,
    )