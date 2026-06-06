"""backend/app/api/routes/caption.py"""
from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from app.models.schemas import CaptionResponse
from app.services.caption_service import generate_caption, get_history
from app.core.config import settings

router = APIRouter()
ALLOWED = {"image/jpeg", "image/png", "image/webp"}


@router.post("/caption", response_model=CaptionResponse)
async def caption_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Unsupported type: {file.content_type}")

    data = await file.read()
    if len(data) > settings.MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, "File too large")

    try:
        result = await generate_caption(data)
        return CaptionResponse(**result)
    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")


@router.get("/history")
async def history(limit: int = 20):
    return JSONResponse(content=await get_history(limit))
