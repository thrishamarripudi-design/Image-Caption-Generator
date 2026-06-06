# cat > /home/claude/captionai_v2/ml/src/inference/predictor.py << 'PYEOF'
"""
ml/src/inference/predictor.py
Load trained model and generate captions for new images.
"""

import os, sys
import torch
from torchvision import models
import torch.nn as nn
# Make sure src/ is importable no matter where this file is called from
_ML_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

from src.preprocessing.caption_processor import Vocabulary
from src.preprocessing.image_processor import load_image, load_image_from_bytes
from src.training.model import CaptionModel
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

POSITIVE = {"happy","joyful","smile","laughing","playing","beautiful","sunny",
            "colorful","celebrating","fun","wonderful","cheerful","bright",
            "running","jumping","excited","together","love","cute"}
NEGATIVE = {"sad","crying","rain","dark","alone","empty","broken","abandoned",
            "stormy","gloomy","injured","fallen","angry","scared","fire"}


def sentiment(caption: str) -> str:
    words = set(caption.lower().split())
    p = len(words & POSITIVE)
    n = len(words & NEGATIVE)
    return "positive" if p > n else ("negative" if n > p else "neutral")


class CaptionPredictor:
    def __init__(self, model_path: str, vocab_path: str,
                 embed_dim: int = 256, hidden_dim: int = 512):
        self.vocab = Vocabulary.load(vocab_path)
        self.model = CaptionModel(len(self.vocab), embed_dim, hidden_dim).to(DEVICE)
        self.model.load_state_dict(
            torch.load(model_path, map_location=DEVICE))
        self.model.eval()
        print(f"Model loaded  → {model_path}")
        print(f"Vocab loaded  → {vocab_path} ({len(self.vocab)} words)")
        self.encoder = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
        self.encoder.eval().to(DEVICE)
    # @torch.no_grad()
    # def predict_from_path(self, image_path: str) -> dict:
    #     feat = load_image(image_path).unsqueeze(0).to(DEVICE)
    #     return self._run(feat)

    # @torch.no_grad()
    # def predict_from_bytes(self, data: bytes) -> dict:
    #     feat = load_image_from_bytes(data).unsqueeze(0).to(DEVICE)
    #     return self._run(feat)
    @torch.no_grad()
    def predict_from_path(self, image_path: str) -> dict:
        img = load_image(image_path).unsqueeze(0).to(DEVICE)

        feat = self.encoder(img)
        feat = feat.squeeze(-1).squeeze(-1)

        return self._run(feat)

    @torch.no_grad()
    def predict_from_bytes(self, data: bytes) -> dict:
        img = load_image_from_bytes(data).unsqueeze(0).to(DEVICE)

        feat = self.encoder(img)
        feat = feat.squeeze(-1).squeeze(-1)

        return self._run(feat)
    def _run(self, feat_tensor) -> dict:
        caption = self.model.generate(feat_tensor, self.vocab)
        return {
            "caption":   caption,
            "sentiment": sentiment(caption),
        }
