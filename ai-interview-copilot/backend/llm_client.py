"""
LLM client - dispatches to whichever provider config.LLM_PROVIDER picks.

Phase 1: one function per provider, no caching, no model routing beyond
picking a provider. Phase 2 replaces this with llm/router.py (per-agent
model tier selection) + llm/cache.py (prompt caching), per section 7 of
the architecture doc.

Supported providers (see config.py for how the choice is made):
  - anthropic: Claude via the official SDK
  - groq:      OpenAI-compatible chat completions endpoint, plain HTTP
  - ollama:    local model server, plain HTTP, no key needed
  - mock:      canned responses, no network call at all

Every agent calls call_json(system, user) and gets a dict back - the
provider is invisible to agents/*.py, so switching providers never
requires touching agent code.
"""

from __future__ import annotations

import json
import random

import requests

import config

_anthropic_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import Anthropic  # imported lazily - only needed for this provider

        _anthropic_client = Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _anthropic_client


# -- mock responses, keyed by a keyword found in the system prompt ------

_MOCK_QUESTION_GEN = [
    {"next_question": "Can you walk me through a project where you had to make a difficult trade-off?",
     "reason": "(mock) probing for decision-making depth"},
    {"next_question": "What was the biggest technical challenge in your most recent role?",
     "reason": "(mock) resume gap follow-up"},
]

_MOCK_FOLLOWUP = [
    {"probe_worthy": True, "probe": "Can you say more about your specific role in that?"},
    {"probe_worthy": False, "probe": ""},
]

_MOCK_NOTES = [
    {"note_worthy": True, "category": "strength", "note": "(mock) Gave a concrete, specific example."},
    {"note_worthy": False, "category": "general", "note": ""},
]


def _mock_response(system: str) -> dict:
    if "next question" in system.lower() or "next_question" in system:
        return random.choice(_MOCK_QUESTION_GEN)
    if "follow-up" in system.lower() or "probe" in system.lower():
        return random.choice(_MOCK_FOLLOWUP)
    if "note" in system.lower():
        return random.choice(_MOCK_NOTES)
    return {"mock": True, "note": "no mock handler matched this prompt"}


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fail soft: agents should never crash the whole request because
        # the model didn't return clean JSON. Return the raw text so the
        # caller/UI can still show *something*.
        return {"raw": text, "parse_error": True}


def _call_anthropic(system: str, user: str, max_tokens: int) -> str:
    client = _get_anthropic_client()
    response = client.messages.create(
        model=config.MODEL_NAME,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _call_groq(system: str, user: str, max_tokens: int) -> str:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
        json={
            "model": config.GROQ_MODEL,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _call_ollama(system: str, user: str, max_tokens: int) -> str:
    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": config.OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=60,  # local inference on CPU can be slow, give it room
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


_PROVIDERS = {
    "anthropic": _call_anthropic,
    "groq": _call_groq,
    "ollama": _call_ollama,
}


def call_json(system: str, user: str, max_tokens: int = 500) -> dict:
    """Call the configured provider and parse a JSON object out of the response.

    Every agent in Phase 1 asks the model to return strict JSON so agent
    outputs can be merged into InterviewState mechanically. This mirrors
    the {contradiction, severity, evidence, suggested_probe} style
    outputs shown in the architecture doc's sequence diagrams.
    """
    if config.MOCK_MODE:
        return _mock_response(system)

    call_fn = _PROVIDERS.get(config.LLM_PROVIDER)
    if call_fn is None:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}'. "
            f"Expected one of: {', '.join(_PROVIDERS)}, mock"
        )

    text = call_fn(system, user, max_tokens)
    return _extract_json(text)
