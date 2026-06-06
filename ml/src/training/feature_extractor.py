"""
ml/src/training/feature_extractor.py
Extracts ResNet50 features and caches them to disk.
"""

import os
import pickle
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
from tqdm import tqdm
from src.preprocessing.image_processor import TRANSFORM
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_encoder() -> nn.Module:
    """ResNet50 with the final FC removed. Output: (batch, 2048)"""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model = nn.Sequential(*list(model.children())[:-1])  # remove FC
    model.eval().to(DEVICE)
    return model

# print("Image directory:", image_dir)
# print("Number of image IDs:", len(image_ids))
@torch.no_grad()
def extract_and_cache(image_dir: str, image_ids: list,
                      cache_path: str, batch_size: int = 32) -> dict:
    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    encoder = build_encoder()
    features = {}
    batches  = [image_ids[i:i+batch_size] for i in range(0, len(image_ids), batch_size)]

    for batch_ids in tqdm(batches, desc="Extracting CNN features"):
        imgs, valid = [], []
        for img_id in batch_ids:
            path = os.path.join(image_dir, img_id)
            if not os.path.exists(path):
                continue
            try:
                imgs.append(TRANSFORM(Image.open(path).convert("RGB")))
                valid.append(img_id)
            except Exception:
                continue
        if not imgs:
            continue

        tensor = torch.stack(imgs).to(DEVICE)
        out    = encoder(tensor).squeeze(-1).squeeze(-1)   # (B, 2048)
        for img_id, feat in zip(valid, out.cpu().numpy()):
            features[img_id] = feat

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(features, f)
    print(f"Saved features → {cache_path}")
    return features
