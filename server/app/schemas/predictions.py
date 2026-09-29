from typing import Optional
from pydantic import BaseModel, ConfigDict
from datetime import datetime
from uuid import UUID


class PredictionResponse(BaseModel):
    id: UUID
    image_id: UUID
    model_version_id: UUID
    predicted_class: str
    confidence: float
    created_at: datetime
    is_tumor: Optional[bool] = None
    heatmap_base64: Optional[str] = None
    thumbnail_url: Optional[str] = None
    message: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class PredictionHistoryItem(BaseModel):
    id: UUID
    image_id: UUID
    predicted_class: str
    confidence: float
    created_at: datetime
    image_url: Optional[str] = None
    filename: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)
