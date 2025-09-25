"""Pydantic response models for the API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    uptime_seconds: int


class PredictResponse(BaseModel):
    prediction_id: str
    filename: Optional[str] = None
    labels: List[str] = Field(default_factory=list)
    confidences: List[float] = Field(default_factory=list)
    model: Optional[str] = None
    inference_time_seconds: float
    timestamp: str


class StatsResponse(BaseModel):
    uptime_seconds: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_inference_ms: Optional[float] = None
