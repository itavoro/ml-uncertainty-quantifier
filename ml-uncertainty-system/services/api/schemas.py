from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime


class PredictionRequest(BaseModel):
    features: List[float] = Field(..., min_length=1)
    return_uncertainty: bool = True
    model_type: str = "ensemble"


class BatchPredictionRequest(BaseModel):
    features_batch: List[List[float]] = Field(..., min_length=1)
    return_uncertainty: bool = True
    model_type: str = "ensemble"


class UncertaintyResponse(BaseModel):
    prediction: List[float]
    uncertainty: float
    confidence: float
    method: str
    timestamp: datetime


class PredictionResponse(BaseModel):
    prediction: List[float]
    uncertainties: Optional[Dict[str, UncertaintyResponse]] = None
    meta_reliability: Optional[float] = None
    meta_confidence: Optional[float] = None
    latency_ms: float
    timestamp: datetime


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_latency_ms: float
    avg_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    uptime_seconds: float
    total_requests: int
