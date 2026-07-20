"""
LangGraph-based Orchestrator for Phase 2.

Per product scope: only two agents run.
- question_gen  -> "Real-Time Interview Suggestions" (Agent 1)
- reminder      -> "Mandatory Questions Tracker" (Agent 2). The fast,
  non-LLM tick already happens synchronously in main.py via
  mandatory_match.find_matching_mandatory_question(); this agent is the
  periodic, LLM-judged semantic re-check for paraphrased/missed questions
  (see its `covered_mandatory_questions` payload, applied in main.py).

All other previously-planned agents (followup, notes, resume_verification,
skill_scoring, knowledge_explainer, timeline, monitoring, recommendation)
are intentionally not wired into the graph — out of scope for now.

Both agents are independent of each other and read only from
interview_state, so they run in parallel every chunk instead of chained.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Sequence, TypedDict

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
# Graph Builder
# =========================================================================

class InterviewGraph:
    """LangGraph-based interview orchestrator."""

    def __init__(self) -> None:
        self._builder: StateGraph | None = None
        self._compiled: Any = None
        self._checkpointer: Any = None

    def _build(self) -> StateGraph:
        """Build and return the agent StateGraph.

        Only two nodes: question_gen (Agent 1 - Real-Time Interview
        Suggestions) and reminder (Agent 2 - Mandatory Questions Tracker).
        Both are independent of each other (each only reads
        interview_state), so they fan out from a no-op entry node and run
        concurrently — suggestion latency is the slower of the two calls,
        not their sum. Every other previously-planned agent is out of
        scope per current product requirements.
        """
        builder = StateGraph(GraphState)

        builder.add_node("question_gen", question_gen_node)
        builder.add_node("reminder", reminder_node)

        builder.add_node("fast_tier_start", lambda state: {})
        builder.set_entry_point("fast_tier_start")

        for node in ("question_gen", "reminder"):
            builder.add_edge("fast_tier_start", node)
            builder.add_edge(node, END)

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