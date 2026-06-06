"""backend/app/models/schemas.py"""
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


class CaptionResponse(BaseModel):
    caption:    str
    sentiment:  str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class HistoryItem(BaseModel):
    caption:    str
    sentiment:  str
    created_at: str


class HealthResponse(BaseModel):
    status:  str
    model:   str
