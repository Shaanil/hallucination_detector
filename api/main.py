"""Thin optional FastAPI wrapper around the core verifier."""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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


app = FastAPI(title="Hallucination Detector", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/verify", response_model=VerificationReport)
def verify(request: VerifyRequest) -> VerificationReport:
    try:
        return verify_text(
            request.source,
            request.answer,
            mode=request.mode,
            db_path=request.db_path,
            retrieval_mode=request.retrieval,
            top_k=request.top_k,
            embedding_db_path=request.embedding_db_path,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
