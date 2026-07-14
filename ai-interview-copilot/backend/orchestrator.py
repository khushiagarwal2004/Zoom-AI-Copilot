"""
Orchestrator.

This is the Phase 1 stand-in for the LangGraph "Supervisor / Router" +
parallel agent fan-out + "State Merger" described in §2/§3.1 of the
architecture doc. For Phase 1 it's deliberately dumb:

  1. run agents one at a time (not fanned out in parallel over Kafka)
  2. merge each result into state as it completes
  3. return the list of outputs so the caller can broadcast them

Phase 2 replaces the body of `process_chunk` with a real LangGraph graph
(graph/build_graph.py) where these same three functions become graph
nodes fanned out in parallel via asyncio.gather / LangGraph's native
parallel edges, consuming from Kafka instead of being called directly.
The agent function signatures (state in, AgentOutput out) are written
so that migration doesn't require touching agents/*.py.
"""

from __future__ import annotations

from agents import followup, notes, question_gen
from models import AgentOutput, InterviewState, TranscriptChunk
from state import store


def process_chunk(chunk: TranscriptChunk) -> tuple[InterviewState, list[AgentOutput]]:
    state = store.append_transcript(chunk)

    outputs: list[AgentOutput] = []

    # Question gen runs on every chunk - a recruiter always wants a
    # "what should I ask next" suggestion available.
    qg_output = question_gen.run(state)
    state = store.apply_agent_output(qg_output)
    outputs.append(qg_output)

    # Follow-up and notes only fire after a candidate answer (see
    # should_run() in each module) - mirrors the "only trigger if
    # relevant" pattern used for Knowledge Explainer in the full spec.
    fu_output = followup.run(state)
    if fu_output is not None:
        state = store.apply_agent_output(fu_output)
        outputs.append(fu_output)

    notes_output = notes.run(state)
    if notes_output is not None:
        state = store.apply_agent_output(notes_output)
        outputs.append(notes_output)

    return state, outputs
