"""
predict.py
----------
Generate a caption for one or more images using a trained checkpoint.

Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --image path/to/image.jpg --method greedy
    python predict.py --image img1.jpg img2.jpg img3.jpg
"""

import argparse

import torch
from PIL import Image

import config
from dataset import default_transform
from model import ImageCaptioningModel
from vocabulary import Vocabulary


def load_model_and_vocab(checkpoint_path=config.BEST_MODEL_PATH, vocab_path=config.VOCAB_PATH,
                          device=config.DEVICE):
    vocab = Vocabulary.load(vocab_path)
    model = ImageCaptioningModel(vocab_size=len(vocab)).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"Loaded model from {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    return model, vocab


def caption_image(image_path, model, vocab, method="beam", beam_size=config.BEAM_SIZE,
                   device=config.DEVICE):
    transform = default_transform(train=False)
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    caption = model.caption_image(image_tensor, vocab, method=method, beam_size=beam_size)
    return caption


def main():
    parser = argparse.ArgumentParser(description="Generate captions for images.")
    parser.add_argument("--image", nargs="+", required=True, help="Path(s) to image file(s).")
    parser.add_argument("--checkpoint", default=config.BEST_MODEL_PATH, help="Path to model checkpoint.")
    parser.add_argument("--vocab", default=config.VOCAB_PATH, help="Path to saved vocabulary.")
    parser.add_argument("--method", choices=["beam", "greedy"], default="beam",
                         help="Decoding strategy.")
    parser.add_argument("--beam_size", type=int, default=config.BEAM_SIZE)
    args = parser.parse_args()

    device = config.DEVICE
    model, vocab = load_model_and_vocab(args.checkpoint, args.vocab, device)

    for image_path in args.image:
        caption = caption_image(
            image_path, model, vocab, method=args.method, beam_size=args.beam_size, device=device
        )
        print(f"\nImage: {image_path}")
        print(f"Caption: {caption}")


if __name__ == "__main__":
    main()
