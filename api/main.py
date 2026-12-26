"""Thin FastAPI wrapper with free local auth, limits, and metrics."""

import logging
import time
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from .observability import Metrics, configure_logging
from .security import RateLimitExceeded, SlidingWindowRateLimiter, is_authorized
from hallucination_detector.schemas import VerificationReport
from hallucination_detector.verifier import verify_text


class VerifyRequest(BaseModel):
    source: str = Field(min_length=1, max_length=1_000_000)
    answer: str = Field(min_length=1, max_length=200_000)
    mode: Literal["mock", "openai"] = "mock"
    db_path: str | None = None
    retrieval: Literal["full", "semantic"] = "full"
    top_k: int = Field(default=3, ge=1, le=20)
    embedding_db_path: str | None = None


configure_logging()
logger = logging.getLogger("hallucination_detector.api")
metrics = Metrics()
rate_limiter = SlidingWindowRateLimiter()
app = FastAPI(title="Hallucination Detector", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", response_class=Response)
def metrics_endpoint() -> Response:
    return Response(content=metrics.prometheus(), media_type="text/plain; version=0.0.4")


@app.post("/verify", response_model=VerificationReport)
def verify(request: VerifyRequest, http_request: Request, x_api_key: str | None = Header(default=None)) -> VerificationReport:
    if not is_authorized(x_api_key):
        raise HTTPException(status_code=401, detail="invalid API key")
    client_id = x_api_key or (http_request.client.host if http_request.client else "anonymous")
    started = time.perf_counter()
    try:
        rate_limiter.check(client_id)
        report = verify_text(
            request.source,
            request.answer,
            mode=request.mode,
            db_path=request.db_path,
            retrieval_mode=request.retrieval,
            top_k=request.top_k,
            embedding_db_path=request.embedding_db_path,
        )
        metrics.observe("success", time.perf_counter() - started)
        logger.info("verify_success provider=%s retrieval=%s claims=%d", report.provider, request.retrieval, len(report.verdicts))
        return report
    except RateLimitExceeded as error:
        metrics.observe("rate_limited", time.perf_counter() - started)
        raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": str(error.retry_after_seconds)}) from error
    except RuntimeError as error:
        metrics.observe("unavailable", time.perf_counter() - started)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        metrics.observe("invalid", time.perf_counter() - started)
        raise HTTPException(status_code=400, detail=str(error)) from error
