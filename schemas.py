"""Pydantic request/response models for the API.""" 

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class SummarizeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Dialogue or article text to summarise.",
        examples=[
            "Amanda: I baked cookies. Do you want some?\n"
            "Jerry: Sure!\n"
            "Amanda: I'll bring you tomorrow :-)"
        ],
    )
    length: str = Field(
        default="medium",
        pattern="^(short|medium|detailed)$",
        description="Summary length preset.",
    )


class SummarizeResponse(BaseModel):
    summary: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    device: str
    num_chunks: int
    reduce_rounds: int
    truncated: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    cuda_available: bool
    model_source: str


class ModelInfoResponse(BaseModel):
    loaded: bool
    device: str
    cuda_available: bool
    model_source: str
    configured_model_dir: str
    chunk_tokens: int
    chunk_overlap: int
    max_new_tokens: int
    min_new_tokens: int
    num_beams: int


class Sample(BaseModel):
    title: str
    text: str


class SamplesResponse(BaseModel):
    samples: List[Sample]
    count: int


class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
