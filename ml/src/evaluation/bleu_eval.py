"""
ml/src/evaluation/bleu_eval.py
Run: python src/evaluation/bleu_eval.py --test_ids data/raw/Flickr_8k.testImages.txt
"""

import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
nltk.download("punkt", quiet=True)
from src.preprocessing.caption_processor import load_flickr8k_captions
from src.inference.predictor import CaptionPredictor

def run(args):
    with open(args.test_ids) as f:
        test_ids = {l.strip() for l in f if l.strip()}

    captions_map = load_flickr8k_captions(args.captions_file)
    predictor    = CaptionPredictor(args.model, args.vocab)

    refs, hyps = [], []
    for img_id in test_ids:
        if img_id not in captions_map:
            continue
        path = os.path.join(args.image_dir, img_id)
        if not os.path.exists(path):
            continue
        result = predictor.predict_from_path(path)
        hyps.append(result["caption"].split())
        refs.append([c.split() for c in captions_map[img_id]])

    smooth = SmoothingFunction().method1
    for n in range(1, 5):
        w = tuple([1/n]*n + [0]*(4-n))
        score = corpus_bleu(refs, hyps, weights=w, smoothing_function=smooth)
        print(f"BLEU-{n}: {score:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test_ids",     required=True)
    p.add_argument("--captions_file",default="data/raw/Flickr8k.token.txt")
    p.add_argument("--image_dir",    default="data/raw/Flicker8k_Dataset")
    p.add_argument("--model",        default="models/checkpoints/model_final.pt")
    p.add_argument("--vocab",        default="models/exports/vocab.pkl")
    run(p.parse_args())
