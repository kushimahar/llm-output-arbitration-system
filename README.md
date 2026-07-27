# LLM Output Arbitration System

[![tests](https://github.com/kushimahar/llm-output-arbitration-system/actions/workflows/tests.yml/badge.svg)](https://github.com/kushimahar/llm-output-arbitration-system/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A multi-agent pipeline that takes any LLM-generated output and puts it on
trial: three independent critics -- Factual Accuracy, Logical Consistency,
Completeness -- evaluate it in parallel, a disagreement detector flags
where they conflict, and an adjudicator weighs the evidence into a single
confidence-scored verdict with specific confirmed issues and specific
dismissed false alarms.

**[See all four demo scenarios →](#what-run_demopy-actually-shows)**

### Skills demonstrated

Multi-agent orchestration (LangGraph, real parallel dispatch) · structured
LLM output (Pydantic + instructor) · multi-provider integration (OpenAI,
Anthropic, Ollama) · disagreement/consensus detection · evidence-based
adjudication · FastAPI · Streamlit · SQLite · Docker Compose · pytest

Instead of building another system that generates answers, this one
catches bad ones -- including answers *from other LLMs*.

It ships fully offline: no API key required to run it, arbitrate an
output, or see a verdict. Point individual critics at real OpenAI/Anthropic/
Ollama credentials and they upgrade one at a time; everything downstream
(orchestration, disagreement detection, adjudication, storage, the API, the
UI) is identical either way.

## Why this exists

Every team shipping LLM features eventually asks "is this output actually
good?" and the honest answer is usually a shrug, or worse, the same model
grading its own homework. This project is the alternative: independent
critics with genuinely different failure modes, deliberately assigned to
different model families so they don't share blind spots, arbitrated by a
fourth model whose only job is judgment, not generation.

## Architecture at a glance

```
                    ┌─────────────┐
                    │ parse_input │
                    └──────┬──────┘
              ┌────────────┼────────────┐          parallel fan-out
              ▼            ▼            ▼          (LangGraph superstep,
      ┌───────────┐ ┌───────────┐ ┌─────────────┐   real concurrency)
      │ accuracy  │ │  logic    │ │ completeness│
      │  critic   │ │  critic   │ │   critic    │
      │ (OpenAI)  │ │(Anthropic)│ │  (Ollama)   │
      └─────┬─────┘ └─────┬─────┘ └──────┬──────┘
            └─────────────┼──────────────┘          fan-in
                           ▼
                  ┌─────────────────┐
                  │ collect +       │
                  │ detect          │
                  │ disagreements   │
                  └────────┬────────┘
                           ▼
                  ┌─────────────────┐   all clean, no issues?
                  │   adjudicate    │──▶ short-circuit, skip straight
                  │  (evidence-     │    to a high-confidence pass
                  │   based)        │
                  └────────┬────────┘
                           ▼
                  Verdict (1-10, confirmed
                  issues, dismissed flags)
```

- **`src/llm_providers.py`** -- the `LLMProvider` interface every critic and
  the adjudicator run against. `MockLLMProvider` (default) runs the
  deterministic heuristics in `mock_heuristics.py`; `OpenAIProvider` /
  `AnthropicProvider` / `OllamaProvider` call real models via `instructor`,
  which returns validated Pydantic objects directly instead of raw JSON to
  parse by hand. `get_provider_for_dimension()` resolves accuracy→OpenAI,
  logic→Anthropic, completeness→Ollama by default, falling back to mock per
  dimension independently based on what's actually configured.
- **`src/mock_heuristics.py`** -- the offline critics. Not a stub: real,
  documented, deterministic text analysis (claim extraction + context
  cross-checking for accuracy, contradiction/non-sequitur detection for
  logic, sub-question coverage for completeness) so arbitrating an
  arbitrary piece of text offline still produces genuine, explainable
  signal. See "Design decisions" below for why this matters.
- **`src/graph.py`** -- the real LangGraph `StateGraph`: three critic nodes
  with no edge between them run in the same superstep (true parallel
  dispatch, not three sequential calls), fan in to a collection node, then
  adjudicate. Handles a failed critic with retry + graceful degradation
  (`src/critics.py`) and short-circuits the adjudicator entirely when every
  critic agrees the output is clean.
- **`src/disagreement.py`** -- flags score spreads ≥2 points, one critic
  raising a real issue that another found nothing of, and critics who both
  found problems but disagree sharply on how serious the worst one is.
- **`src/adjudicator.py`** -- runs the real adjudicator LLM (or the mock
  evidence-based heuristic), with its own safety-net fallback: if the
  adjudicator's API call fails, the run still produces a verdict instead of
  losing the whole arbitration.
- **`src/storage.py`** / **`src/analytics.py`** -- SQLite audit trail of
  every arbitration, plus meta-analysis (which critic finds the most
  issues, which gets overruled most, how often critics agree vs. disagree).
- **`src/api.py`** -- FastAPI service. **`streamlit_app.py`** -- the
  Verdict Explorer UI (annotated output, critic comparison panel, batch
  mode, history, analytics).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# See the whole story in one command (fully offline, no API key needed)
python scripts/run_demo.py

# Run the tests
pytest tests/ -v

# Launch the API
uvicorn src.api:app --reload
# -> http://localhost:8000/docs for interactive OpenAPI docs

# Launch the Verdict Explorer UI (separate terminal)
streamlit run streamlit_app.py
```

### What `run_demo.py` actually shows

Four scripted scenarios, each isolating a different failure mode:

| Scenario | What's wrong | Which critic catches it | Verdict |
|---|---|---|---|
| Factually incorrect | Planted wrong date, wrong number, unsupported "guarantees" | **Accuracy** (1.0/5) | 4.7/10 |
| Logically flawed | Direct contradiction ("increases" ... "decreases" about the same claim) | **Logic** (3.8/5) | 7.7/10 |
| Misses the point | Answers pricing, silently ignores the priority-support question | **Completeness** (4.0/5) | 7.8/10 |
| Genuinely good | Accurate, consistent, complete | *(none)* | **10/10, short-circuited** |

Every one of these is asserted in `tests/test_graph_integration.py` against
the real pipeline, not hand-waved -- the table above is the test suite's
claim, verifiably reproduced by running the script yourself.

## Switching critics to real LLMs

Each critic resolves its provider independently. Set the credentials for
whichever ones you have (see `.env.example`) and re-run the same commands:

```bash
export OPENAI_API_KEY=sk-...        # upgrades the accuracy critic
export ANTHROPIC_API_KEY=sk-ant-... # upgrades the logic critic
# ollama serve && ollama pull llama3  # upgrades the completeness critic

python scripts/run_demo.py
```

Nothing else changes. You can also force a specific provider per role
regardless of auto-detection:

```bash
ACCURACY_PROVIDER=openai LOGIC_PROVIDER=mock python scripts/run_demo.py
```

This is deliberate, not just a fallback convenience: the guide's whole
point in assigning different critics to different model families is that
disagreements between genuinely different models are the valuable signal.
Running all three offline still preserves that property, because the three
mock heuristics are structurally different analyses (context cross-checking
vs. contradiction detection vs. sub-question coverage) -- not the same
check relabeled three times.

## API

```
POST /v1/arbitrate          {"output_text": "...", "original_prompt": "...", "context": "..."}
POST /v1/arbitrate/batch    {"requests": [...]}
GET  /v1/arbitrations/{id}
GET  /v1/arbitrations?limit=50
GET  /v1/analytics
GET  /v1/demo-cases
```

`original_prompt` and `context` are both optional -- the accuracy critic
degrades to "unverifiable, scored conservatively" without `context`, and
the completeness critic degrades to "can't assess, neutral default" without
`original_prompt`. Both critics say so explicitly in their reasoning rather
than pretending to a confidence they don't have. Full interactive docs at
`/docs` once the API is running.

## Running with Docker

```bash
docker compose up --build
```

Brings up three services: the API (`:8000`), the Streamlit UI (`:8501`),
and a local Ollama instance (`:11434`) for the completeness critic --
reviewers can run the full three-critic system without paying for any API
key. Pull a model once with:

```bash
docker compose exec ollama ollama pull llama3
```

Set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` in a `.env` file before `up` to
also enable the accuracy and logic critics against real models.

## Design decisions worth knowing about

**Why the mock critics run real heuristics instead of canned responses.**
A stub that always says "looks fine" can't demonstrate an arbitration
system -- there's nothing for a bad output to trip. Each mock critic does
a genuinely different kind of analysis on arbitrary text: the accuracy
critic extracts numbers and proper nouns and cross-checks them against
supplied context (and openly says when it can't verify anything, rather
than pretending it did); the logic critic looks for antonym pairs applied
to the same subject across sentences and for conclusions that don't share
vocabulary with their premises; the completeness critic decomposes a
multi-part prompt and checks lexical coverage per sub-question. None of
this is linguistically rigorous -- it's documented as approximate
throughout the code -- but it's real enough that changing the input
changes the verdict, which is what makes `run_demo.py`'s four scenarios an
honest demo instead of a scripted one.

**Why accuracy is capped when no context is provided.** It would be easy
to have the accuracy critic default to a neutral or high score when it has
nothing to check claims against. That's dishonest -- "I didn't check" and
"I checked and it's fine" are different states and should produce visibly
different scores and, especially, different *confidence*. The critic caps
its own score at 3.5/5 and its confidence at 2.0/5 whenever no reference
context is supplied, and says exactly why in its reasoning field.

**Why the adjudicator has its own fallback, separate from per-critic
degradation.** A critic failing is recoverable -- the system still has two
other opinions. The adjudicator failing is not, by default: no verdict, no
arbitration. `run_adjudicator()` catches that case specifically and falls
back to the same deterministic heuristic used in mock mode, with a note in
the summary explaining the LLM call failed. An arbitration system that
can't produce a verdict when its own judge has a bad day isn't one you'd
trust in production.

**Why short-circuiting requires *no* issues above LOW severity, not just a
high average score.** A critic could score something 4.6/5 while still
flagging one HIGH-severity issue it's fairly confident about. Averaging
that away and calling it a clean pass would bury a real finding. The
short-circuit condition checks every individual issue's severity, not just
the aggregate score.

## Project layout

```
src/
  models.py             Pydantic contracts shared by every component
  prompts.py             critic + adjudicator system prompts (real LLMs)
  text_utils.py            tokenize/stem/overlap helpers for the mock heuristics
  mock_heuristics.py         the three offline critics + offline adjudicator
  llm_providers.py             Mock/OpenAI/Anthropic/Ollama behind one interface
  critics.py                     runs a critic with retry + graceful degradation
  disagreement.py                  compares critiques, flags where they conflict
  adjudicator.py                     runs the adjudicator with a mock fallback
  graph.py                             the LangGraph orchestration
  storage.py                            SQLite audit trail
  analytics.py                           critic behavior meta-analysis
  api.py                                  FastAPI service
  demo_cases.py                           the four scripted scenarios
streamlit_app.py          Verdict Explorer UI
scripts/run_demo.py        CLI walkthrough of all four demo cases
tests/                        pytest suite (unit + graph integration + API)
docker-compose.yml            api + ui + local Ollama
Dockerfile
```

## Recording the walkthrough demo

`python scripts/run_demo.py` is written to be screen-recorded as-is: it
prints all four scenarios, which critic catches each one, the disagreement
count, and the final verdict, ending on the clean 10/10 short-circuit. For
a UI-driven recording instead: open the Streamlit app, load each demo case
from the dropdown in the Arbitrate tab, run it, and show the annotated
output + critic comparison panel + adjudicator verdict for each. Close on
the Analytics tab after running all four, showing the per-critic breakdown
across the whole batch.
