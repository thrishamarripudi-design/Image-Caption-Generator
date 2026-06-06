"""
ml/src/preprocessing/caption_processor.py
"""

import re
import pickle
from collections import Counter


class Vocabulary:
    PAD, START, END, UNK = 0, 1, 2, 3

    def __init__(self, min_freq: int = 5):
        self.min_freq = min_freq
        self.word2idx = {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}

    def build(self, captions: list):
        counter = Counter()
        for cap in captions:
            counter.update(self._clean(cap).split())
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        print(f"Vocabulary size: {len(self.word2idx)}")

    def encode(self, caption: str) -> list:
        tokens = self._clean(caption).split()
        return ([self.START] +
                [self.word2idx.get(t, self.UNK) for t in tokens] +
                [self.END])

    def decode(self, indices: list) -> str:
        words = []
        for i in indices:
            if i == self.END:
                break
            if i not in (self.START, self.PAD):
                words.append(self.idx2word.get(i, "<unk>"))
        return " ".join(words)

    def _clean(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^a-z\s]", "", text)
        return re.sub(r"\s+", " ", text)

    def __len__(self):
        return len(self.word2idx)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Vocabulary":
        with open(path, "rb") as f:
            return pickle.load(f)


def load_flickr8k_captions(token_file: str) -> dict:
    """
    Returns {image_filename: [caption1, caption2, ...]}
    Works with Flickr8k.token.txt format.
    """
    data = {}
    with open(token_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            img_id = parts[0].split("#")[0]
            data.setdefault(img_id, []).append(parts[1])
    return data
