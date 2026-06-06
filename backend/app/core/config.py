"""backend/app/core/config.py"""
from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    MONGODB_URL:     str       = "mongodb://localhost:27017"
    MONGODB_DB:      str       = "captionai"
    MODEL_PATH:      str       = "../ml/models/checkpoints/model_final.pt"
    VOCAB_PATH:      str       = "../ml/models/exports/vocab.pkl"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:5173"]
    MAX_FILE_MB:     int       = 10

    class Config:
        env_file = ".env"


settings = Settings()
