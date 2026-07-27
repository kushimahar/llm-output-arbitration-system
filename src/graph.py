"""LangGraph orchestration: input parsing -> parallel critic dispatch ->
critique collection -> disagreement detection -> adjudication -> verdict.

The three critics are independent nodes with no edge between them, so
LangGraph's Pregel executor runs them in the same superstep -- true
concurrent dispatch, not three sequential calls with different labels.
`Annotated[List[Critique], operator.add]` is the reducer that lets three
parallel branches each contribute one critique to the same list field
without clobbering each other.
"""
from __future__ import annotations

import asyncio
import operator
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from src.adjudicator import is_unanimous_clean_pass, run_adjudicator
from src.critics import run_critic
from src.disagreement import detect_disagreements
from src.llm_providers import get_provider_for_dimension
from src.mock_heuristics import mock_clean_pass_verdict
from src.models import ArbitrationRequest, ArbitrationResult, Critique, Dimension, Disagreement, Verdict


class ArbitrationState(TypedDict, total=False):
    output_text: str
    original_prompt: Optional[str]
    context: Optional[str]
    provider_overrides: Dict[str, str]  # e.g. {"accuracy": "mock"} -- mainly for tests/demos
    critiques: Annotated[List[Critique], operator.add]
    disagreements: List[Disagreement]
    verdict: Optional[Verdict]
    short_circuited: bool


def _make_critic_node(dimension: Dimension):
    async def node(state: ArbitrationState) -> dict:
        override = (state.get("provider_overrides") or {}).get(dimension.value)
        provider = get_provider_for_dimension(dimension, override)
        critique = await asyncio.to_thread(
            run_critic, dimension, state["output_text"], state.get("original_prompt"), state.get("context"), provider
        )
        return {"critiques": [critique]}

    return node


async def _parse_input_node(state: ArbitrationState) -> dict:
    # Explicit node per the build guide's graph design, even though today
    # it's just a pass-through -- the natural place to add input validation,
    # PII scrubbing, or length capping later without touching the rest of
    # the graph's wiring.
    return {"output_text": state["output_text"].strip()}


async def _collect_and_detect_disagreements_node(state: ArbitrationState) -> dict:
    disagreements = detect_disagreements(state["critiques"])
    return {"disagreements": disagreements}


async def _adjudicate_node(state: ArbitrationState) -> dict:
    critiques = state["critiques"]

    if is_unanimous_clean_pass(critiques):
        return {"verdict": mock_clean_pass_verdict(critiques), "short_circuited": True}

    override = (state.get("provider_overrides") or {}).get("adjudicator")
    provider = get_provider_for_dimension(Dimension.ACCURACY, override) if override else _default_adjudicator_provider()

    verdict = await asyncio.to_thread(
        run_adjudicator,
        state["output_text"],
        state.get("original_prompt"),
        state.get("context"),
        critiques,
        state["disagreements"],
        provider,
    )
    return {"verdict": verdict, "short_circuited": False}


def _default_adjudicator_provider():
    import os

    from src.llm_providers import AnthropicProvider, MockLLMProvider, OpenAIProvider

    choice = os.environ.get("ADJUDICATOR_PROVIDER", "auto")
    if choice == "openai":
        return OpenAIProvider()
    if choice == "anthropic":
        return AnthropicProvider()
    if choice == "mock":
        return MockLLMProvider()
    # auto: prefer OpenAI, then Anthropic, else mock -- the adjudicator
    # benefits most from a strong general-purpose model, so it doesn't
    # follow the same per-dimension routing as the critics.
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIProvider()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicProvider()
    return MockLLMProvider()


_compiled_graph = None


def build_graph():
    graph = StateGraph(ArbitrationState)
    graph.add_node("parse_input", _parse_input_node)
    graph.add_node("critic_accuracy", _make_critic_node(Dimension.ACCURACY))
    graph.add_node("critic_logic", _make_critic_node(Dimension.LOGIC))
    graph.add_node("critic_completeness", _make_critic_node(Dimension.COMPLETENESS))
    graph.add_node("collect", _collect_and_detect_disagreements_node)
    graph.add_node("adjudicate", _adjudicate_node)

    graph.set_entry_point("parse_input")
    # fan-out: three independent edges from the same node run concurrently
    graph.add_edge("parse_input", "critic_accuracy")
    graph.add_edge("parse_input", "critic_logic")
    graph.add_edge("parse_input", "critic_completeness")
    # fan-in: "collect" only runs once all three critic branches complete
    graph.add_edge("critic_accuracy", "collect")
    graph.add_edge("critic_logic", "collect")
    graph.add_edge("critic_completeness", "collect")
    graph.add_edge("collect", "adjudicate")
    graph.add_edge("adjudicate", END)

    return graph.compile()


def get_compiled_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


async def arbitrate_async(
    request: ArbitrationRequest, provider_overrides: Optional[Dict[str, str]] = None
) -> ArbitrationResult:
    graph = get_compiled_graph()
    start = time.perf_counter()

    final_state = await graph.ainvoke(
        {
            "output_text": request.output_text,
            "original_prompt": request.original_prompt,
            "context": request.context,
            "provider_overrides": provider_overrides or {},
            "critiques": [],
        }
    )

    total_latency_ms = (time.perf_counter() - start) * 1000

    return ArbitrationResult(
        arbitration_id=f"arb-{uuid.uuid4().hex[:12]}",
        timestamp=datetime.now(timezone.utc),
        request=request,
        critiques=final_state["critiques"],
        disagreements=final_state["disagreements"],
        verdict=final_state["verdict"],
        total_latency_ms=total_latency_ms,
        short_circuited=final_state.get("short_circuited", False),
    )


def arbitrate(
    request: ArbitrationRequest, provider_overrides: Optional[Dict[str, str]] = None
) -> ArbitrationResult:
    """Sync convenience wrapper around arbitrate_async."""
    return asyncio.run(arbitrate_async(request, provider_overrides))
