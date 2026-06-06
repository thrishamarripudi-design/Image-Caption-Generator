"""backend/app/api/routes/health.py"""
from fastapi import APIRouter
from app.models.schemas import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", model="ResNet50 + LSTM (PyTorch)")
