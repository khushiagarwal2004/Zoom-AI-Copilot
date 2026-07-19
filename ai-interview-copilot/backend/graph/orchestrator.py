"""
LangGraph-based Orchestrator for Phase 2.

Replaces the sequential orchestrator with a stateful graph that:
- Runs agents in parallel where possible
- Manages state transitions formally
- Supports conditional edges and routing
- Provides checkpointer for session persistence
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Literal, Sequence, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from models import AgentOutput, InterviewState, TranscriptChunk

logger = logging.getLogger(__name__)


# =========================================================================
# Reducer helpers — must be defined BEFORE GraphState references them
# =========================================================================

def merge_agent_outputs(
    left: Sequence[AgentOutput],
    right: Sequence[AgentOutput],
) -> Sequence[AgentOutput]:
    """Merge agent outputs (list reducer for the graph)."""
    return list(left) + list(right)


def merge_errors(
    left: Sequence[str],
    right: Sequence[str],
) -> Sequence[str]:
    """Merge error strings (list reducer for the graph)."""
    return list(left) + list(right)


# =========================================================================
# Graph State Definition
# =========================================================================

class GraphState(TypedDict):
    """State passed between nodes in the graph."""
    # Session info
    session_id: str

    # Current transcript chunk being processed
    current_chunk: TranscriptChunk | None

    # Full interview state
    interview_state: InterviewState

    # Agent outputs from current run (uses reducer so parallel nodes can append)
    agent_outputs: Annotated[Sequence[AgentOutput], merge_agent_outputs]

    # Errors collected during graph execution
    errors: Annotated[Sequence[str], merge_errors]


# =========================================================================
# Agent Node Functions — fast tier (run every chunk)
# =========================================================================

async def question_gen_node(state: GraphState) -> dict:
    """Question Generator agent node."""
    from agents import question_gen
    try:
        output = await asyncio.to_thread(question_gen.run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"question_gen error: {e}")
        return {"errors": [f"question_gen: {e}"]}


async def followup_node(state: GraphState) -> dict:
    """Follow-up agent node."""
    from agents import followup
    try:
        output = await asyncio.to_thread(followup.run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"followup error: {e}")
        return {"errors": [f"followup: {e}"]}


async def notes_node(state: GraphState) -> dict:
    """Notes agent node."""
    from agents import notes
    try:
        output = await asyncio.to_thread(notes.run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"notes error: {e}")
        return {"errors": [f"notes: {e}"]}


async def reminder_node(state: GraphState) -> dict:
    """Reminder agent node."""
    from agents.reminder import run as reminder_run
    try:
        output = await asyncio.to_thread(reminder_run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"reminder error: {e}")
        return {"errors": [f"reminder: {e}"]}


# =========================================================================
# Agent Node Functions — slow / reasoning tier (run periodically or on ENDED)
# =========================================================================

async def resume_verification_node(state: GraphState) -> dict:
    """Resume Verification agent node."""
    from agents.resume_verification import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"resume_verification error: {e}")
        return {"errors": [f"resume_verification: {e}"]}


async def skill_scoring_node(state: GraphState) -> dict:
    """Skill Scoring agent node."""
    from agents.skill_scoring import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"skill_scoring error: {e}")
        return {"errors": [f"skill_scoring: {e}"]}


async def knowledge_explainer_node(state: GraphState) -> dict:
    """Knowledge Explainer agent node."""
    from agents.knowledge_explainer import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"knowledge_explainer error: {e}")
        return {"errors": [f"knowledge_explainer: {e}"]}


async def timeline_node(state: GraphState) -> dict:
    """Timeline agent node."""
    from agents.timeline import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"timeline error: {e}")
        return {"errors": [f"timeline: {e}"]}


async def monitoring_node(state: GraphState) -> dict:
    """Monitoring agent node."""
    from agents.monitoring import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"monitoring error: {e}")
        return {"errors": [f"monitoring: {e}"]}


async def recommendation_node(state: GraphState) -> dict:
    """Recommendation agent node."""
    from agents.recommendation import run
    try:
        output = await asyncio.to_thread(run, state["interview_state"])
        return {"agent_outputs": [output]} if output else {}
    except Exception as e:
        logger.error(f"recommendation error: {e}")
        return {"errors": [f"recommendation: {e}"]}


# =========================================================================
# Routing Functions
# =========================================================================

def should_run_reasoning_agents(state: GraphState) -> Literal["run", "skip"]:
    """Run reasoning/slow agents periodically or when interview has ended."""
    interview_state = state["interview_state"]

    # Always run a full reasoning pass when the interview is over
    if interview_state.status in {"ENDED", "FAILED", "completed"}:
        return "run"

    # Run every 3rd candidate response during the interview
    candidate_responses = [
        c for c in interview_state.transcript if c.speaker == "candidate"
    ]
    if (
        len(candidate_responses) > 0
        and len(candidate_responses) % 3 == 0
        and interview_state.transcript
        and interview_state.transcript[-1].speaker == "candidate"
    ):
        return "run"

    return "skip"


# =========================================================================
# Graph Builder
# =========================================================================

class InterviewGraph:
    """LangGraph-based interview orchestrator."""

    def __init__(self) -> None:
        self._builder: StateGraph | None = None
        self._compiled: Any = None
        self._checkpointer: Any = None

    def _build(self) -> StateGraph:
        """Build and return the agent StateGraph."""
        builder = StateGraph(GraphState)

        # --- fast-tier nodes (run on every transcript chunk) ---
        builder.add_node("question_gen", question_gen_node)
        builder.add_node("followup", followup_node)
        builder.add_node("notes", notes_node)
        builder.add_node("reminder", reminder_node)

        # --- slow/reasoning-tier nodes ---
        builder.add_node("resume_verification", resume_verification_node)
        builder.add_node("skill_scoring", skill_scoring_node)
        builder.add_node("knowledge_explainer", knowledge_explainer_node)
        builder.add_node("timeline", timeline_node)
        builder.add_node("monitoring", monitoring_node)
        builder.add_node("recommendation", recommendation_node)

        # Fast-tier: question_gen, followup, notes, and reminder are all
        # independent of each other (each only reads interview_state, none
        # depends on another's output), so fan them out from a no-op entry
        # node and run them concurrently. Previously they were chained
        # question_gen -> followup -> notes -> reminder, which meant the
        # user-visible suggestion latency was the SUM of all four LLM calls
        # instead of the slowest single one.
        builder.add_node("fast_tier_start", lambda state: {})
        builder.set_entry_point("fast_tier_start")

        for node in ("question_gen", "followup", "notes", "reminder"):
            builder.add_edge("fast_tier_start", node)

        # Conditional branch: once all four fast agents have joined back up,
        # decide whether to also run the slow/reasoning tier.
        for node in ("question_gen", "followup", "notes", "reminder"):
            builder.add_conditional_edges(
                node,
                should_run_reasoning_agents,
                {
                    "run": "resume_verification",
                    "skip": END,
                },
            )

        # Slow-tier sequence
        builder.add_edge("resume_verification", "skill_scoring")
        builder.add_edge("skill_scoring", "knowledge_explainer")
        builder.add_edge("knowledge_explainer", "timeline")
        builder.add_edge("timeline", "monitoring")
        builder.add_edge("monitoring", "recommendation")
        builder.add_edge("recommendation", END)

        self._builder = builder
        return builder

    def compile(self, checkpointer_type: str = "memory") -> Any:
        """Compile the graph with the appropriate checkpointer.

        Supported types: 'memory' (default), 'postgres'.
        Falls back to MemorySaver for unsupported / unavailable backends.
        """
        if self._builder is None:
            self._build()

        if checkpointer_type == "postgres":
            try:
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from config import settings
                # AsyncPostgresSaver is created lazily; pass the DSN
                self._checkpointer = AsyncPostgresSaver.from_conn_string(
                    settings.database_url
                )
                logger.info("LangGraph using AsyncPostgresSaver checkpointer")
            except Exception as e:
                logger.warning(
                    f"PostgresSaver unavailable ({e}), falling back to MemorySaver"
                )
                self._checkpointer = MemorySaver()
        else:
            # 'memory' or 'redis' (redis checkpointer not yet integrated — use memory)
            self._checkpointer = MemorySaver()
            if checkpointer_type not in ("memory",):
                logger.warning(
                    f"Checkpointer type '{checkpointer_type}' not supported; "
                    "using MemorySaver"
                )

        self._compiled = self._builder.compile(checkpointer=self._checkpointer)
        logger.info("LangGraph compiled successfully")
        return self._compiled

    async def process_chunk(
        self,
        session_id: str,
        chunk: TranscriptChunk,
        interview_state: InterviewState,
    ) -> tuple[InterviewState, list[AgentOutput]]:
        """Process a single transcript chunk through the agent graph.

        Returns:
            (updated interview_state, list[AgentOutput])
        """
        if self._compiled is None:
            from config import settings
            self.compile(checkpointer_type=settings.langgraph_checkpointer)

        initial_state: GraphState = {
            "session_id": session_id,
            "current_chunk": chunk,
            "interview_state": interview_state,
            "agent_outputs": [],
            "errors": [],
        }

        config = {"configurable": {"thread_id": session_id}}

        try:
            result = await self._compiled.ainvoke(initial_state, config)
            outputs = [o for o in result.get("agent_outputs", []) if o is not None]
            errors = result.get("errors", [])

            if errors:
                logger.warning(
                    f"[{session_id}] Graph completed with {len(errors)} error(s): "
                    + "; ".join(errors)
                )

            return interview_state, outputs

        except Exception as e:
            logger.error(f"[{session_id}] Graph execution error: {e}", exc_info=True)
            raise


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_graph: InterviewGraph | None = None


def get_graph() -> InterviewGraph:
    """Get or create the global InterviewGraph instance."""
    global _graph
    if _graph is None:
        _graph = InterviewGraph()
    return _graph
