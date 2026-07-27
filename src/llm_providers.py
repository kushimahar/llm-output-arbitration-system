"""Pluggable LLM providers, one per critic.

`MockLLMProvider` (default) runs the offline heuristics in
`mock_heuristics.py` -- deterministic, zero-cost, no API key required.
`OpenAIProvider` / `AnthropicProvider` / `OllamaProvider` call real models
via the `instructor` library, which patches each client to return validated
Pydantic objects directly instead of raw JSON to parse by hand.

Per the build guide, critics are deliberately assigned to *different*
model families (accuracy -> OpenAI, logic -> Anthropic, completeness ->
local Ollama) so their blind spots don't overlap. `get_provider_for_dimension`
resolves that assignment per-dimension and falls back to the mock
heuristic for any dimension whose credentials/service aren't configured --
so the system runs fully offline with zero keys, and upgrades one critic
at a time as you add credentials.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import List, Optional

import requests

from src.mock_heuristics import MOCK_CRITICS, mock_adjudicate
from src.models import Critique, Dimension, Disagreement, Verdict
from src.prompts import ADJUDICATOR_SYSTEM_PROMPT, CRITIC_SYSTEM_PROMPTS


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def critique(
        self, dimension: Dimension, output_text: str, original_prompt: Optional[str], context: Optional[str]
    ) -> Critique:
        ...

    @abstractmethod
    def adjudicate(
        self,
        output_text: str,
        original_prompt: Optional[str],
        context: Optional[str],
        critiques: List[Critique],
        disagreements: List[Disagreement],
    ) -> Verdict:
        ...


# --------------------------------------------------------------------------
# Mock provider (default, offline, zero-cost)
# --------------------------------------------------------------------------

class MockLLMProvider(LLMProvider):
    name = "mock"

    def critique(self, dimension, output_text, original_prompt, context) -> Critique:
        return MOCK_CRITICS[dimension](output_text, original_prompt, context)

    def adjudicate(self, output_text, original_prompt, context, critiques, disagreements) -> Verdict:
        return mock_adjudicate(output_text, original_prompt, context, critiques, disagreements)


# --------------------------------------------------------------------------
# Shared prompt-building for real providers
# --------------------------------------------------------------------------

def _build_critique_user_content(output_text: str, original_prompt: Optional[str], context: Optional[str]) -> str:
    parts = [f"OUTPUT TO EVALUATE:\n{output_text}"]
    if original_prompt:
        parts.append(f"\nORIGINAL PROMPT/QUESTION:\n{original_prompt}")
    else:
        parts.append("\nORIGINAL PROMPT/QUESTION: (not provided)")
    if context:
        parts.append(f"\nREFERENCE CONTEXT:\n{context}")
    else:
        parts.append("\nREFERENCE CONTEXT: (not provided)")
    return "\n".join(parts)


def _build_adjudicate_user_content(
    output_text: str,
    original_prompt: Optional[str],
    context: Optional[str],
    critiques: List[Critique],
    disagreements: List[Disagreement],
) -> str:
    parts = [_build_critique_user_content(output_text, original_prompt, context)]
    parts.append("\nCRITIC REPORTS:")
    for c in critiques:
        issues_txt = "\n".join(f"    - [{i.severity.value}] {i.problem} (quote: {i.quote!r})" for i in c.issues) or "    (no issues raised)"
        parts.append(
            f"  {c.dimension.value} (model: {c.critic_model}, score {c.score}/5, "
            f"confidence {c.confidence}/5):\n    reasoning: {c.reasoning}\n{issues_txt}"
        )
    if disagreements:
        parts.append("\nDETECTED DISAGREEMENTS:")
        for d in disagreements:
            parts.append(f"  - [{d.type.value}] {d.description}")
    else:
        parts.append("\nDETECTED DISAGREEMENTS: none")
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Real providers (via instructor)
# --------------------------------------------------------------------------

class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str = None, model: str = None):
        import instructor
        from openai import OpenAI

        self._client = instructor.from_openai(OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"]))
        self._model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def critique(self, dimension, output_text, original_prompt, context) -> Critique:
        start = time.perf_counter()
        result = self._client.chat.completions.create(
            model=self._model,
            response_model=Critique,
            messages=[
                {"role": "system", "content": CRITIC_SYSTEM_PROMPTS[dimension]},
                {"role": "user", "content": _build_critique_user_content(output_text, original_prompt, context)},
            ],
        )
        result.dimension = dimension
        result.critic_model = f"openai:{self._model}"
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def adjudicate(self, output_text, original_prompt, context, critiques, disagreements) -> Verdict:
        result = self._client.chat.completions.create(
            model=self._model,
            response_model=Verdict,
            messages=[
                {"role": "system", "content": ADJUDICATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_adjudicate_user_content(
                        output_text, original_prompt, context, critiques, disagreements
                    ),
                },
            ],
        )
        result.adjudicator_model = f"openai:{self._model}"
        return result


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str = None, model: str = None):
        import instructor
        from anthropic import Anthropic

        self._client = instructor.from_anthropic(Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"]))
        self._model = model or os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")

    def critique(self, dimension, output_text, original_prompt, context) -> Critique:
        start = time.perf_counter()
        result = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=CRITIC_SYSTEM_PROMPTS[dimension],
            messages=[
                {"role": "user", "content": _build_critique_user_content(output_text, original_prompt, context)},
            ],
            response_model=Critique,
        )
        result.dimension = dimension
        result.critic_model = f"anthropic:{self._model}"
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def adjudicate(self, output_text, original_prompt, context, critiques, disagreements) -> Verdict:
        result = self._client.messages.create(
            model=self._model,
            max_tokens=1536,
            system=ADJUDICATOR_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": _build_adjudicate_user_content(
                        output_text, original_prompt, context, critiques, disagreements
                    ),
                },
            ],
            response_model=Verdict,
        )
        result.adjudicator_model = f"anthropic:{self._model}"
        return result


class OllamaProvider(LLMProvider):
    """Local model via Ollama's OpenAI-compatible endpoint. JSON mode
    (rather than tool-calling mode) since many local models don't support
    function calling reliably."""

    name = "ollama"

    def __init__(self, host: str = None, model: str = None):
        import instructor
        from openai import OpenAI

        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._model = model or os.environ.get("OLLAMA_MODEL", "llama3")
        self._client = instructor.from_openai(
            OpenAI(base_url=f"{host.rstrip('/')}/v1", api_key="ollama"),
            mode=instructor.Mode.JSON,
        )

    def critique(self, dimension, output_text, original_prompt, context) -> Critique:
        start = time.perf_counter()
        result = self._client.chat.completions.create(
            model=self._model,
            response_model=Critique,
            messages=[
                {"role": "system", "content": CRITIC_SYSTEM_PROMPTS[dimension]},
                {"role": "user", "content": _build_critique_user_content(output_text, original_prompt, context)},
            ],
        )
        result.dimension = dimension
        result.critic_model = f"ollama:{self._model}"
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def adjudicate(self, output_text, original_prompt, context, critiques, disagreements) -> Verdict:
        result = self._client.chat.completions.create(
            model=self._model,
            response_model=Verdict,
            messages=[
                {"role": "system", "content": ADJUDICATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _build_adjudicate_user_content(
                        output_text, original_prompt, context, critiques, disagreements
                    ),
                },
            ],
        )
        result.adjudicator_model = f"ollama:{self._model}"
        return result


# --------------------------------------------------------------------------
# Per-dimension provider resolution
# --------------------------------------------------------------------------

DEFAULT_DIMENSION_PROVIDER = {
    Dimension.ACCURACY: "openai",
    Dimension.LOGIC: "anthropic",
    Dimension.COMPLETENESS: "ollama",
}

_provider_cache = {}


def _ollama_reachable(host: str = None) -> bool:
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        requests.get(f"{host.rstrip('/')}/api/tags", timeout=0.5)
        return True
    except requests.RequestException:
        return False


def _build_provider(name: str) -> LLMProvider:
    if name == "openai":
        return OpenAIProvider()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "ollama":
        return OllamaProvider()
    return MockLLMProvider()


def get_provider_for_dimension(dimension: Dimension, override: Optional[str] = None) -> LLMProvider:
    """Resolves which provider handles a given critic dimension.

    `override` (or the env var `<DIMENSION>_PROVIDER`, e.g. ACCURACY_PROVIDER)
    forces a specific choice ('mock' | 'openai' | 'anthropic' | 'ollama').
    Otherwise: use the guide's default per-dimension assignment if that
    provider's credentials/service are available, else fall back to mock.
    """
    env_key = f"{dimension.value.upper()}_PROVIDER"
    choice = override or os.environ.get(env_key) or "auto"

    cache_key = (dimension, choice)
    if cache_key in _provider_cache:
        return _provider_cache[cache_key]

    if choice == "auto":
        preferred = DEFAULT_DIMENSION_PROVIDER[dimension]
        available = {
            "openai": bool(os.environ.get("OPENAI_API_KEY")),
            "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "ollama": _ollama_reachable(),
        }
        choice = preferred if available.get(preferred) else "mock"

    try:
        provider = _build_provider(choice)
    except Exception:
        # credentials present but invalid, package missing, etc. -- degrade
        # to mock rather than crash the whole pipeline over one critic.
        provider = MockLLMProvider()

    _provider_cache[cache_key] = provider
    return provider
