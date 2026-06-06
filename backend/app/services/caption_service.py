import sys
import os
import functools
from datetime import datetime

from app.core.config import settings
from app.core.database import get_db


@functools.lru_cache(maxsize=1)
def _get_predictor():
    ml_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..", "..", "..", "..",
            "ml"
        )
    )

    if ml_path not in sys.path:
        sys.path.insert(0, ml_path)

    from src.inference.predictor import CaptionPredictor

    return CaptionPredictor(
        model_path=os.path.abspath(settings.MODEL_PATH),
        vocab_path=os.path.abspath(settings.VOCAB_PATH),
    )


@functools.lru_cache(maxsize=1)
def _get_predictor():
    # This file is at: captionai_v2/backend/app/services/caption_service.py
    # We need:         captionai_v2/ml/
    here    = os.path.dirname(os.path.abspath(__file__))              # .../backend/app/services
    backend = os.path.abspath(os.path.join(here, "..", ".."))         # .../backend
    root    = os.path.abspath(os.path.join(backend, ".."))            # .../captionai_v2
    ml_path = os.path.join(root, "ml")                                # .../captionai_v2/ml

    if not os.path.isdir(ml_path):
        raise RuntimeError(f"ml/ folder not found at: {ml_path}")

    if ml_path not in sys.path:
        sys.path.insert(0, ml_path)

    from src.inference.predictor import CaptionPredictor

    model_path = os.path.join(ml_path, "models", "checkpoints", "model_final.pt")
    vocab_path = os.path.join(ml_path, "models", "exports", "vocab.pkl")

    if not os.path.exists(model_path):
        raise RuntimeError(
            f"model_final.pt not found.\nExpected: {model_path}\n"
            "Run: cd ml && python src/training/train.py --epochs 20"
        )
    if not os.path.exists(vocab_path):
        raise RuntimeError(
            f"vocab.pkl not found.\nExpected: {vocab_path}\n"
            "Run: cd ml && python src/training/train.py --epochs 20"
        )

    return CaptionPredictor(model_path=model_path, vocab_path=vocab_path)


async def generate_caption(image_bytes: bytes) -> dict:
    predictor = _get_predictor()
    result    = predictor.predict_from_bytes(image_bytes)

    db = get_db()
    if db is not None:
        await db.captions.insert_one({
            "caption":    result["caption"],
            "sentiment":  result["sentiment"],
            "created_at": datetime.utcnow().isoformat(),
        })

    return result


async def get_history(limit: int = 20) -> list:
    db = get_db()
    if db is None:
        return []
    cursor = db.captions.find().sort("created_at", -1).limit(limit)
    records = []
    async for doc in cursor:
        doc.pop("_id", None)
        records.append(doc)
    return records