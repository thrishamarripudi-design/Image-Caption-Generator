"""
ml/src/training/train.py
Run: python src/training/train.py --data_dir data/raw --epochs 20
"""

import os, sys, argparse, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Make src/ importable when run from ml/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# from src.training import dataset
from src.preprocessing.caption_processor import load_flickr8k_captions, Vocabulary
from src.training.feature_extractor import extract_and_cache
from src.training.dataset import CaptionDataset, collate_fn
from src.training.model import CaptionModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMBED_DIM  = 256
HIDDEN_DIM = 512
BATCH_SIZE = 64
LR         = 3e-4


def train(args):
    print(f"Device: {DEVICE}")

    # ── 1. Load captions ──────────────────────────────────────────────────────
    token_file = os.path.join(
    args.data_dir,
    "Flickr_Data",
    "Flickr_Data",
    "Flickr_TextData",
    "Flickr8k.token.txt"
    )

    captions_map = load_flickr8k_captions(token_file)
    print(f"Images loaded: {len(captions_map)}")

    # ── 2. Build vocabulary ───────────────────────────────────────────────────
    all_caps = [c for caps in captions_map.values() for c in caps]
    vocab    = Vocabulary(min_freq=5)
    vocab.build(all_caps)

    os.makedirs("models/exports", exist_ok=True)
    vocab.save("models/exports/vocab.pkl")

    # ── 3. Extract CNN features ───────────────────────────────────────────────
    image_dir = os.path.join(
    args.data_dir,
    "Flickr_Data",
    "Flickr_Data",
    "Images"
    )
    image_ids  = list(captions_map.keys())
    features   = extract_and_cache(
        image_dir, image_ids,
        cache_path="data/processed/features.pkl",
    )
    print("Feature key sample:", list(features.keys())[:5])
    print("Caption key sample:", list(captions_map.keys())[:5])
    # ── 4. Dataset & DataLoader ───────────────────────────────────────────────
    dataset = CaptionDataset(features, captions_map, vocab)
    print("Features:", len(features))
    print("Captions:", len(captions_map))
    print("Dataset samples:", len(dataset))
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=True, collate_fn=collate_fn, num_workers=0)
    print(f"Training samples: {len(dataset)}")

    # ── 5. Model, optimizer, loss ─────────────────────────────────────────────
    model     = CaptionModel(len(vocab), EMBED_DIM, HIDDEN_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    os.makedirs("models/checkpoints", exist_ok=True)

    # ── 6. Training loop ──────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0

        for feats, caps in tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}"):
            feats = feats.to(DEVICE)
            caps  = caps.to(DEVICE)

            logits = model(feats, caps)            # (B, T-1, vocab_size)
            # targets = caps shifted by 1 (exclude <start>)
            targets = caps[:, 1:].contiguous()

            # Align lengths
            min_len = min(logits.size(1), targets.size(1))
            loss = criterion(
                logits[:, :min_len, :].reshape(-1, len(vocab)),
                targets[:, :min_len].reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            steps += 1

        avg = total_loss / steps
        print(f"Epoch {epoch}  |  Loss: {avg:.4f}")

        if epoch % 5 == 0 or epoch == args.epochs:
            path = f"models/checkpoints/model_ep{epoch}.pt"
            torch.save(model.state_dict(), path)
            print(f"Saved → {path}")

    # Final save
    torch.save(model.state_dict(), "models/checkpoints/model_final.pt")
    print("\nTraining complete! Model saved to models/checkpoints/model_final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--epochs",   type=int, default=20)
    train(parser.parse_args())
