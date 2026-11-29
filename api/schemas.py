from typing import Literal
from pydantic import BaseModel, Field


class ModerationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Comment text to moderate.")


class BatchModerationRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64, description="Batch of comments (max 64).")


class CategoryResult(BaseModel):
    probability: float
    flag_threshold: float
    block_threshold: float
    status: Literal["ALLOW", "FLAG", "BLOCK"]


class ModerationResponse(BaseModel):
    decision: Literal["ALLOW", "FLAG_FOR_REVIEW", "BLOCK"]
    blocked_labels: list[str]
    flagged_labels: list[str]
    categories: dict[str, CategoryResult]
    latency_ms: float