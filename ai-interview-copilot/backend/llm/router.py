"""
LLM Router for Phase 2 - Hybrid model routing with prompt caching.

Routes requests to appropriate models based on agent type:
- Fast tier (Haiku): Question Gen, Follow-up, Notes - low latency requirements
- Reasoning tier (Sonnet): Resume Verification, Skill Scoring, Knowledge Explainer - complex analysis

Implements prompt caching for system prompts to reduce costs and latency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

import requests
from cachetools import TTLCache

from config import settings

logger = logging.getLogger(__name__)


class ModelTier(str, Enum):
    """Model tier for routing decisions."""
    FAST = "fast"        # Haiku - low latency, high throughput
    REASONING = "reasoning"  # Sonnet - complex reasoning
    EMBEDDING = "embedding"  # For RAG


class AgentType(str, Enum):
    """Agent types with associated tier requirements."""
    # Fast tier agents
    QUESTION_GEN = "question_gen"
    FOLLOWUP = "followup"
    NOTES = "notes"
    REMINDER = "reminder"
    
    # Reasoning tier agents
    RESUME_VERIFICATION = "resume_verification"
    SKILL_SCORING = "skill_scoring"
    KNOWLEDGE_EXPLAINER = "knowledge_explainer"
    TIMELINE = "timeline"
    MONITORING = "monitoring"
    RECOMMENDATION = "recommendation"


# Agent to tier mapping
AGENT_TIER_MAP: dict[AgentType, ModelTier] = {
    AgentType.QUESTION_GEN: ModelTier.FAST,
    AgentType.FOLLOWUP: ModelTier.FAST,
    AgentType.NOTES: ModelTier.FAST,
    AgentType.REMINDER: ModelTier.FAST,
    AgentType.RESUME_VERIFICATION: ModelTier.REASONING,
    AgentType.SKILL_SCORING: ModelTier.REASONING,
    AgentType.KNOWLEDGE_EXPLAINER: ModelTier.REASONING,
    AgentType.TIMELINE: ModelTier.REASONING,
    AgentType.MONITORING: ModelTier.REASONING,
    AgentType.RECOMMENDATION: ModelTier.REASONING,
}


@dataclass
class LLMResponse:
    """Response from LLM call."""
    content: str
    model: str
    tier: ModelTier
    latency_ms: int
    cached: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class CacheEntry:
    """Entry in the prompt cache."""
    response: str
    model: str
    created_at: datetime
    hit_count: int = 0


class PromptCache:
    """Prompt cache for system prompts."""
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl: int = 3600,  # 1 hour
    ) -> None:
        self._cache: TTLCache[str, CacheEntry] = TTLCache(maxsize=max_size, ttl=ttl)
        self._hits = 0
        self._misses = 0
    
    def _make_key(self, system: str, user: str, model: str) -> str:
        """Generate cache key from inputs."""
        content = f"{system}|{user}|{model}"
        return hashlib.sha256(content.encode()).hexdigest()
    
    def get(self, system: str, user: str, model: str) -> CacheEntry | None:
        """Get cached response if available."""
        key = self._make_key(system, user, model)
        entry = self._cache.get(key)
        if entry:
            entry.hit_count += 1
            self._hits += 1
            logger.debug(f"Cache hit for model {model}")
        else:
            self._misses += 1
        return entry
    
    def set(
        self, system: str, user: str, model: str, response: str
    ) -> None:
        """Cache a response."""
        key = self._make_key(system, user, model)
        self._cache[key] = CacheEntry(
            response=response,
            model=model,
            created_at=datetime.now(timezone.utc),
        )
    
    def stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0,
            "size": len(self._cache),
            "max_size": self._cache.maxsize,
        }


class AnthropicClient:
    """Anthropic API client with caching support."""
    
    def __init__(self) -> None:
        self._client = None
        self._cache = PromptCache(
            max_size=settings.prompt_cache_max_size,
            ttl=settings.prompt_cache_ttl,
        )
    
    def _get_client(self):
        """Get or create Anthropic client."""
        if self._client is None:
            from anthropic import Anthropic
            self._client = Anthropic(api_key=settings.anthropic_api_key)
        return self._client
    
    def _get_model_for_tier(self, tier: ModelTier) -> str:
        """Get model name for tier."""
        if tier == ModelTier.FAST:
            return settings.anthropic_model_fast
        return settings.anthropic_model_reasoning
    
    def call(
        self,
        system: str,
        user: str,
        tier: ModelTier = ModelTier.FAST,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Make a call to Anthropic API."""
        model = self._get_model_for_tier(tier)
        start = time.monotonic()
        
        # Check cache first
        if use_cache:
            cached = self._cache.get(system, user, model)
            if cached:
                latency = int((time.monotonic() - start) * 1000)
                return LLMResponse(
                    content=cached.response,
                    model=model,
                    tier=tier,
                    latency_ms=latency,
                    cached=True,
                )
        
        client = self._get_client()
        
        # Build request with caching controls for system prompt
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"}
                }
            ],
            messages=[{"role": "user", "content": user}],
        )
        
        content = "".join(block.text for block in response.content if block.type == "text")
        latency = int((time.monotonic() - start) * 1000)
        
        # Cache the response
        if use_cache:
            self._cache.set(system, user, model, content)
        
        return LLMResponse(
            content=content,
            model=model,
            tier=tier,
            latency_ms=latency,
            cached=False,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
    
    def cache_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        return self._cache.stats()


class GroqClient:
    """Groq API client (fast inference)."""
    
    def __init__(self) -> None:
        self._cache = PromptCache()
    
    def call(
        self,
        system: str,
        user: str,
        tier: ModelTier = ModelTier.FAST,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Make a call to Groq API."""
        model = settings.groq_model
        start = time.monotonic()
        
        # Check cache
        if use_cache:
            cached = self._cache.get(system, user, model)
            if cached:
                latency = int((time.monotonic() - start) * 1000)
                return LLMResponse(
                    content=cached.response,
                    model=model,
                    tier=tier,
                    latency_ms=latency,
                    cached=True,
                )
        
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json={
                "model": model,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=30,
        )
        resp.raise_for_status()
        
        content = resp.json()["choices"][0]["message"]["content"]
        latency = int((time.monotonic() - start) * 1000)
        
        if use_cache:
            self._cache.set(system, user, model, content)
        
        return LLMResponse(
            content=content,
            model=model,
            tier=tier,
            latency_ms=latency,
            cached=False,
        )


class OllamaClient:
    """Ollama local model client."""
    
    def __init__(self) -> None:
        self._cache = PromptCache()
    
    def call(
        self,
        system: str,
        user: str,
        tier: ModelTier = ModelTier.FAST,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Make a call to Ollama API."""
        model = settings.ollama_model
        start = time.monotonic()
        
        # Check cache
        if use_cache:
            cached = self._cache.get(system, user, model)
            if cached:
                latency = int((time.monotonic() - start) * 1000)
                return LLMResponse(
                    content=cached.response,
                    model=model,
                    tier=tier,
                    latency_ms=latency,
                    cached=True,
                )
        
        resp = requests.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        
        content = resp.json()["message"]["content"]
        latency = int((time.monotonic() - start) * 1000)
        
        if use_cache:
            self._cache.set(system, user, model, content)
        
        return LLMResponse(
            content=content,
            model=model,
            tier=tier,
            latency_ms=latency,
            cached=False,
        )


class MockClient:
    """Mock client for testing."""
    
    def __init__(self) -> None:
        self._call_count = 0
    
    def call(
        self,
        system: str,
        user: str,
        tier: ModelTier = ModelTier.FAST,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Return mock response."""
        self._call_count += 1
        
        # Generate mock responses based on system prompt keywords
        if "next question" in system.lower():
            recent = user.split("Recent conversation:", 1)[-1].strip().splitlines()[-1:] or ["the latest answer"]
            topic = recent[0].split(":", 1)[-1].strip()[:80] or "the latest answer"
            content = json.dumps({
                "next_question": f"You mentioned {topic}; what measurable outcome did that produce?",
                "reason": "Derived from the latest transcript context",
            })
        elif "follow-up" in system.lower() or "probe" in system.lower():
            content = '{"probe_worthy": true, "probe": "What specific example best supports that answer?"}'
        elif "note" in system.lower():
            content = '{"note_worthy": true, "category": "strength", "note": "Mock note"}'
        elif "skill" in system.lower():
            content = '{"skill": "Leadership", "score": 0.85, "evidence": "Mock evidence"}'
        elif "incorrect or wrong" in system.lower():
            content = '{"has_incorrect_answer": false, "flags": [], "summary": "No clear wrong answer found."}'
        else:
            content = '{"mock": true}'
        
        return LLMResponse(
            content=content,
            model="mock",
            tier=tier,
            latency_ms=50,
            cached=False,
        )


class LLMRouter:
    """Routes LLM calls to appropriate models based on agent type."""
    
    def __init__(self) -> None:
        self._clients: dict[str, AnthropicClient | GroqClient | OllamaClient | MockClient] = {}
    
    def _get_client(self, provider: str) -> AnthropicClient | GroqClient | OllamaClient | MockClient:
        """Get or create client for provider."""
        if provider not in self._clients:
            if provider == "anthropic":
                self._clients[provider] = AnthropicClient()
            elif provider == "groq":
                self._clients[provider] = GroqClient()
            elif provider == "ollama":
                self._clients[provider] = OllamaClient()
            else:
                self._clients[provider] = MockClient()
        return self._clients[provider]
    
    def _get_tier(self, agent_type: AgentType | None) -> ModelTier:
        """Determine model tier based on agent type."""
        if agent_type is None:
            return ModelTier.FAST
        return AGENT_TIER_MAP.get(agent_type, ModelTier.FAST)
    
    def call(
        self,
        system: str,
        user: str,
        agent_type: AgentType | None = None,
        tier: ModelTier | None = None,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> LLMResponse:
        """Route call to appropriate model."""
        # Determine tier
        if tier is None:
            tier = self._get_tier(agent_type)
        
        # Get client
        client = self._get_client(settings.llm_provider)
        
        return client.call(
            system=system,
            user=user,
            tier=tier,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
    
    def call_json(
        self,
        system: str,
        user: str,
        agent_type: AgentType | None = None,
        tier: ModelTier | None = None,
        max_tokens: int = 500,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Call LLM and parse JSON response."""
        response = self.call(
            system=system,
            user=user,
            agent_type=agent_type,
            tier=tier,
            max_tokens=max_tokens,
            use_cache=use_cache,
        )
        
        # Parse JSON from response
        text = response.content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text, "parse_error": True}
    
    def cache_stats(self) -> dict[str, Any]:
        """Get cache statistics for all clients."""
        stats = {}
        for provider, client in self._clients.items():
            if hasattr(client, 'cache_stats'):
                stats[provider] = client.cache_stats()
        return stats


# Global router instance
_router: LLMRouter | None = None


def get_router() -> LLMRouter:
    """Get or create the LLM router."""
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router


# Convenience function for backward compatibility
def call_json(
    system: str, user: str, max_tokens: int = 500
) -> dict[str, Any]:
    """Call LLM and parse JSON response (backward compatible)."""
    return get_router().call_json(
        system=system,
        user=user,
        max_tokens=max_tokens,
    )
