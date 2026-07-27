"""FastAPI service exposing the arbitration pipeline.

    POST /v1/arbitrate         one output in, one verdict out
    POST /v1/arbitrate/batch   many outputs in, arbitrated concurrently
    GET  /v1/arbitrations/{id} retrieve a past verdict
    GET  /v1/arbitrations      list recent arbitrations
    GET  /v1/analytics         critic behavior meta-analysis
    GET  /v1/demo-cases        the four scripted demo scenarios
    GET  /health               liveness check
"""
from __future__ import annotations

import asyncio
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.analytics import compute_analytics
from src.demo_cases import DEMO_CASES
from src.graph import arbitrate_async
from src.models import AnalyticsSummary, ArbitrationRequest, ArbitrationResult
from src.storage import count_arbitrations, get_arbitration, list_recent, save_arbitration

app = FastAPI(
    title="LLM Output Arbitration System",
    description=(
        "Three independent critics (accuracy, logic, completeness) evaluate any LLM output; "
        "an adjudicator resolves their disagreements into a single confidence-scored verdict."
    ),
    version="1.0.0",
)


class BatchArbitrationRequest(BaseModel):
    requests: List[ArbitrationRequest]


@app.get("/health")
async def health():
    return {"status": "ok", "arbitrations_recorded": count_arbitrations()}


@app.post("/v1/arbitrate", response_model=ArbitrationResult)
async def arbitrate_endpoint(request: ArbitrationRequest):
    if not request.output_text.strip():
        raise HTTPException(status_code=422, detail="output_text must be non-empty")
    result = await arbitrate_async(request)
    save_arbitration(result)
    return result


@app.post("/v1/arbitrate/batch", response_model=List[ArbitrationResult])
async def arbitrate_batch_endpoint(batch: BatchArbitrationRequest):
    if not batch.requests:
        raise HTTPException(status_code=422, detail="requests must be non-empty")
    results = await asyncio.gather(*(arbitrate_async(r) for r in batch.requests))
    for result in results:
        save_arbitration(result)
    return list(results)


@app.get("/v1/arbitrations/{arbitration_id}", response_model=ArbitrationResult)
async def get_arbitration_endpoint(arbitration_id: str):
    result = get_arbitration(arbitration_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No arbitration found with id {arbitration_id}")
    return result


@app.get("/v1/arbitrations", response_model=List[ArbitrationResult])
async def list_arbitrations_endpoint(limit: int = Query(default=50, ge=1, le=500)):
    return list_recent(limit)


@app.get("/v1/analytics", response_model=AnalyticsSummary)
async def analytics_endpoint(limit: int = Query(default=500, ge=1, le=5000)):
    return compute_analytics(list_recent(limit))


@app.get("/v1/demo-cases")
async def demo_cases_endpoint():
    return {key: req.model_dump() for key, req in DEMO_CASES.items()}
