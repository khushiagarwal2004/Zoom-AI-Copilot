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
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Sequence, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.managed.is_last_step import IsLastStep

try:
    from langgraph.checkpoint.postgres import PostgresSaver
except ImportError:  # Optional dependency: langgraph-checkpoint-postgres
    PostgresSaver = None

from models import AgentOutput, InterviewState, TranscriptChunk

logger = logging.getLogger(__name__)


# =========================================================================
# Graph State Definition
# =========================================================================

def merge_agent_outputs(
    left: Sequence[AgentOutput],
    right: Sequence[AgentOutput],
) -> Sequence[AgentOutput]:
    """Merge agent outputs (reducer for the graph)."""
    return list(left) + list(right)


def merge_errors(
    left: Sequence[str],
    right: Sequence[str],
) -> Sequence[str]:
    """Merge errors (reducer for the graph)."""
    return list(left) + list(right)


class GraphState(TypedDict):
    """State passed between nodes in the graph."""
    # Session info
    session_id: str
    
    # Current transcript chunk being processed
    current_chunk: TranscriptChunk | None
    
    # Full interview state
    interview_state: InterviewState
    
    # Agent outputs from current run
    agent_outputs: Annotated[Sequence[AgentOutput], merge_agent_outputs]
    
    # Control flow
    is_last_step: IsLastStep
    
    # Errors
    errors: Annotated[Sequence[str], merge_errors]

# =========================================================================
# Agent Node Functions
# =========================================================================

async def question_gen_node(state: GraphState) -> dict:
    """Question Generator agent node."""
    from agents import question_gen
    
    interview_state = state["interview_state"]
    
    try:
        output = question_gen.run(interview_state)
        return {"agent_outputs": [output] if output else []}
    except Exception as e:
        logger.error(f"question_gen error: {e}")
        return {"errors": [f"question_gen: {str(e)}"]}


async def followup_node(state: GraphState) -> dict:
    """Follow-up agent node."""
    from agents import followup
    
    interview_state = state["interview_state"]
    
    try:
        output = followup.run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"followup error: {e}")
        return {"errors": [f"followup: {str(e)}"]}


async def notes_node(state: GraphState) -> dict:
    """Notes agent node."""
    from agents import notes
    
    interview_state = state["interview_state"]
    
    try:
        output = notes.run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"notes error: {e}")
        return {"errors": [f"notes: {str(e)}"]}


async def resume_verification_node(state: GraphState) -> dict:
    """Resume Verification agent node."""
    from agents.resume_verification import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"resume_verification error: {e}")
        return {"errors": [f"resume_verification: {str(e)}"]}


async def skill_scoring_node(state: GraphState) -> dict:
    """Skill Scoring agent node."""
    from agents.skill_scoring import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"skill_scoring error: {e}")
        return {"errors": [f"skill_scoring: {str(e)}"]}


async def knowledge_explainer_node(state: GraphState) -> dict:
    """Knowledge Explainer agent node."""
    from agents.knowledge_explainer import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"knowledge_explainer error: {e}")
        return {"errors": [f"knowledge_explainer: {str(e)}"]}


async def timeline_node(state: GraphState) -> dict:
    """Timeline agent node."""
    from agents.timeline import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"timeline error: {e}")
        return {"errors": [f"timeline: {str(e)}"]}


async def monitoring_node(state: GraphState) -> dict:
    """Monitoring agent node."""
    from agents.monitoring import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"monitoring error: {e}")
        return {"errors": [f"monitoring: {str(e)}"]}


async def reminder_node(state: GraphState) -> dict:
    """Reminder agent node."""
    from agents.reminder import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"reminder error: {e}")
        return {"errors": [f"reminder: {str(e)}"]}


async def recommendation_node(state: GraphState) -> dict:
    """Recommendation agent node."""
    from agents.recommendation import run
    
    interview_state = state["interview_state"]
    
    try:
        output = run(interview_state)
        if output:
            return {"agent_outputs": [output]}
        return {}
    except Exception as e:
        logger.error(f"recommendation error: {e}")
        return {"errors": [f"recommendation: {str(e)}"]}


# =========================================================================
# Routing Functions
# =========================================================================

def should_run_fast_agents(state: GraphState) -> Literal["run", "skip"]:
    """Always run fast agents on every transcript chunk."""
    return "run"


def should_run_reasoning_agents(state: GraphState) -> Literal["run", "skip"]:
    """Run reasoning agents after meaningful finalized candidate answers."""
    interview_state = state["interview_state"]
    latest = interview_state.transcript[-1] if interview_state.transcript else None
    if (
        latest
        and latest.speaker == "candidate"
        and latest.is_final
        and len(latest.text.split()) >= 8
    ):
        return "run"
    return "skip"


def should_run_recommendation(state: GraphState) -> Literal["run", "skip"]:
    """Run recommendation agent at the end."""
    interview_state = state["interview_state"]
    candidate_responses = [
        c for c in interview_state.transcript if c.speaker == "candidate"
    ]
    
    # Run after 8+ candidate responses
    if len(candidate_responses) >= 8:
        return "run"
    return "skip"


# =========================================================================
# Graph Builder
# =========================================================================

class InterviewGraph:
    """LangGraph-based interview orchestrator."""
    
    def __init__(self) -> None:
        self._graph = None
        self._checkpointer = None
        self._compiled = None
    
    def build(self) -> StateGraph:
        """Build the agent graph."""
        # Create the graph
        builder = StateGraph(GraphState)
        
        # Add nodes
        builder.add_node("question_gen", question_gen_node)
        builder.add_node("followup", followup_node)
        builder.add_node("notes", notes_node)
        builder.add_node("resume_verification", resume_verification_node)
        builder.add_node("skill_scoring", skill_scoring_node)
        builder.add_node("knowledge_explainer", knowledge_explainer_node)
        builder.add_node("timeline", timeline_node)
        builder.add_node("monitoring", monitoring_node)
        builder.add_node("reminder", reminder_node)
        builder.add_node("recommendation", recommendation_node)
        
        # Define entry point
        builder.set_entry_point("question_gen")
        
        # Fast tier agents (considered on every finalized transcript)
        builder.add_edge("question_gen", "followup")
        builder.add_edge("followup", "notes")
        builder.add_edge("notes", "reminder")
        
        # Conditional edges for reasoning agents
        builder.add_conditional_edges(
            "reminder",
            should_run_reasoning_agents,
            {
                "run": "resume_verification",
                "skip": END,
            }
        )
        
        # Reasoning tier agents (periodic)
        builder.add_edge("resume_verification", "skill_scoring")
        builder.add_edge("skill_scoring", "timeline")
        builder.add_edge("timeline", "monitoring")
        builder.add_edge("monitoring", "knowledge_explainer")
        
        # Recommendation at the end
        builder.add_conditional_edges(
            "knowledge_explainer",
            should_run_recommendation,
            {
                "run": "recommendation",
                "skip": END,
            }
        )
        
        builder.add_edge("recommendation", END)
        
        self._graph = builder
        return builder
    
    def compile(self, checkpointer_type: str = "memory") -> Any:
        """Compile the graph with a checkpointer."""
        if self._graph is None:
            self.build()
        
        # Set up checkpointer
        if checkpointer_type == "postgres":
            if PostgresSaver is None:
                logger.warning("PostgresSaver is unavailable; using memory checkpointer")
                self._checkpointer = MemorySaver()
                self._compiled = self._graph.compile(checkpointer=self._checkpointer)
                return self._compiled
            from config import settings
            from psycopg import connect
            
            conn = connect(settings.database_url)
            self._checkpointer = PostgresSaver(conn)
        else:
            self._checkpointer = MemorySaver()
        
        self._compiled = self._graph.compile(checkpointer=self._checkpointer)
        return self._compiled
    
    async def process_chunk(
        self,
        session_id: str,
        chunk: TranscriptChunk,
        interview_state: InterviewState,
    ) -> tuple[InterviewState, list[AgentOutput]]:
        """Process a transcript chunk through the graph."""
        if self._compiled is None:
            self.compile()
        
        # Initialize state
        initial_state: GraphState = {
            "session_id": session_id,
            "current_chunk": chunk,
            "interview_state": interview_state,
            "agent_outputs": [],
            "is_last_step": IsLastStep(False),
            "errors": [],
        }
        
        # Run the graph
        config = {"configurable": {"thread_id": session_id}}
        
        try:
            result = await self._compiled.ainvoke(initial_state, config)
            
            # Extract outputs
            outputs = list(result.get("agent_outputs", []))
            errors = result.get("errors", [])
            
            if errors:
                logger.warning(f"Graph completed with errors: {errors}")
            
            return interview_state, outputs
            
        except Exception as e:
            logger.error(f"Graph execution error: {e}")
            raise


# Global graph instance
_graph: InterviewGraph | None = None


def get_graph() -> InterviewGraph:
    """Get or create the interview graph."""
    global _graph
    if _graph is None:
        _graph = InterviewGraph()
    return _graph
