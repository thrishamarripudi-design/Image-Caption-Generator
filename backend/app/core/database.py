"""backend/app/core/database.py"""
from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings


class _DB:
    client = None
    db     = None

_state = _DB()


async def connect_db():
    _state.client = AsyncIOMotorClient(settings.MONGODB_URL)
    _state.db     = _state.client[settings.MONGODB_DB]
    print(f"MongoDB connected: {settings.MONGODB_DB}")


async def close_db():
    if _state.client:
        _state.client.close()


def get_db():
    return _state.db
