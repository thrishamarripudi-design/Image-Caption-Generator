"""
ml/src/training/dataset.py
PyTorch Dataset for image-caption pairs using pre-extracted features.
"""

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class CaptionDataset(Dataset):
    def __init__(self, features: dict, captions_map: dict, vocab, max_len: int = 50):
        self.vocab    = vocab
        self.max_len  = max_len
        self.samples  = []

        for img_id, caps in captions_map.items():
            if img_id not in features:
                continue
            feat = torch.tensor(features[img_id], dtype=torch.float32)
            for cap in caps:
                encoded = vocab.encode(cap)[:max_len]
                self.samples.append((feat, torch.tensor(encoded, dtype=torch.long)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    feats, caps = zip(*batch)
    feats = torch.stack(feats)
    caps  = pad_sequence(caps, batch_first=True, padding_value=0)
    return feats, caps
