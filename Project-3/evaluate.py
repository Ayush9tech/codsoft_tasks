"""
evaluate.py
-----------
Computes BLEU-1..BLEU-4 scores comparing generated captions against
ground-truth references, for a held-out split of your captions file.

Usage:
    python evaluate.py --captions data/val_captions.txt
"""

import argparse
from collections import defaultdict

import pandas as pd
import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

import config
from dataset import default_transform
from predict import load_model_and_vocab, caption_image


def load_references(captions_file):
    """Group all ground-truth captions by image filename."""
    df = pd.read_csv(captions_file)
    df.columns = [c.lower() for c in df.columns]
    image_col = "image" if "image" in df.columns else df.columns[0]
    caption_col = "caption" if "caption" in df.columns else df.columns[1]

    refs = defaultdict(list)
    for _, row in df.iterrows():
        tokens = row[caption_col].lower().split()
        refs[row[image_col]].append(tokens)
    return refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", required=True, help="Path to a captions file for evaluation.")
    parser.add_argument("--images_dir", default=config.IMAGES_DIR)
    parser.add_argument("--checkpoint", default=config.BEST_MODEL_PATH)
    parser.add_argument("--vocab", default=config.VOCAB_PATH)
    parser.add_argument("--method", choices=["beam", "greedy"], default="beam")
    args = parser.parse_args()

    device = config.DEVICE
    model, vocab = load_model_and_vocab(args.checkpoint, args.vocab, device)

    references_by_image = load_references(args.captions)

    references = []
    hypotheses = []

    for image_name, refs in references_by_image.items():
        image_path = f"{args.images_dir}/{image_name}"
        try:
            generated = caption_image(image_path, model, vocab, method=args.method, device=device)
        except FileNotFoundError:
            continue
        hypotheses.append(generated.split())
        references.append(refs)

    smoothing = SmoothingFunction().method4
    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=smoothing)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)

    print(f"Evaluated on {len(hypotheses)} images")
    print(f"BLEU-1: {bleu1:.4f}")
    print(f"BLEU-2: {bleu2:.4f}")
    print(f"BLEU-3: {bleu3:.4f}")
    print(f"BLEU-4: {bleu4:.4f}")


if __name__ == "__main__":
    main()
