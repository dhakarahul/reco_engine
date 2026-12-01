from typing import List, Optional
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    item_id: int
    title: str
    score: float
    rank: int


class RecommendationResponse(BaseModel):
    user_id: int
    request_id: str
    model_version: str
    is_fallback: bool
    recommendations: List[RecommendationItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class ItemMetadataResponse(BaseModel):
    item_id: int
    title: str
    release_date: Optional[str] = None


class FeedbackEvent(BaseModel):
    user_id: int
    item_id: int
    rating: float = Field(ge=1.0, le=5.0)
    event_type: str = "rating"