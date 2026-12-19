"""LangGraph StateGraph assembly for the triage pipeline.

START -> validate_intake --(invalid)--> END
                         --(valid)----> structure_complaint -> build_features -> score_risk
   -> retrieve_evidence -> explain -> guardrail_check -> publish_score -> END
"""
from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .context import AppContext
from .nodes.explanation import explain
from .nodes.features import build_features
from .nodes.guardrail import guardrail_check
from .nodes.publish import publish_score
from .nodes.retrieval import retrieve_evidence
from .nodes.scoring import score_risk
from .nodes.structure import structure_complaint
from .nodes.validate import validate_intake
from .state import PipelineState

# Single source of truth for the pipeline node order (also reported by /api/health).
PIPELINE_NODES = [
    "validate_intake", "structure_complaint", "build_features", "score_risk",
    "retrieve_evidence", "explain", "guardrail_check", "publish_score",
]


class TriagePipeline:
    """Compiled LangGraph graph with an in-memory checkpointer (thread_id=patient_id)."""

    def __init__(self, runtime: AppContext):
        self.runtime = runtime
        self.checkpointer = InMemorySaver()
        self.graph = self._build()

    def _build(self):
        runtime = self.runtime
        g: StateGraph = StateGraph(PipelineState)

        def wrap(fn):
            async def _node(state: PipelineState) -> dict[str, Any]:
                return await fn(state, runtime)
            return _node

        g.add_node("validate_intake", wrap(validate_intake))
        g.add_node("structure_complaint", wrap(structure_complaint))
        g.add_node("build_features", wrap(build_features))
        g.add_node("score_risk", wrap(score_risk))
        g.add_node("retrieve_evidence", wrap(retrieve_evidence))
        g.add_node("explain", wrap(explain))
        g.add_node("guardrail_check", wrap(guardrail_check))
        g.add_node("publish_score", wrap(publish_score))

        g.add_edge(START, "validate_intake")
        g.add_conditional_edges(
            "validate_intake",
            lambda s: "halt" if s.get("halt") else "continue",
            {"halt": END, "continue": "structure_complaint"},
        )
        g.add_edge("structure_complaint", "build_features")
        g.add_edge("build_features", "score_risk")
        g.add_edge("score_risk", "retrieve_evidence")
        g.add_edge("retrieve_evidence", "explain")
        g.add_edge("explain", "guardrail_check")
        g.add_edge("guardrail_check", "publish_score")
        g.add_edge("publish_score", END)
        return g.compile(checkpointer=self.checkpointer)

    async def run(self, initial_state: PipelineState, *, thread_id: str) -> PipelineState:
        config = {"configurable": {"thread_id": str(thread_id)}, "recursion_limit": 25}
        return await self.graph.ainvoke(initial_state, config=config)
