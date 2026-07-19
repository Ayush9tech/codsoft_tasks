"""
train.py
--------
Trains the CNN encoder + attention-LSTM decoder end to end.

Usage:
    python train.py

Make sure config.py points at your dataset (images dir + captions.txt)
before running. Progress, loss, and checkpoints are saved to CHECKPOINT_DIR.
"""

import time

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from tqdm import tqdm

import config
from dataset import get_loader
from model import ImageCaptioningModel
from utils import AverageMeter, save_checkpoint


def train_one_epoch(model, loader, criterion, encoder_optimizer, decoder_optimizer, epoch, device):
    model.train()
    losses = AverageMeter()

    loop = tqdm(loader, desc=f"Epoch {epoch}")
    for i, (images, captions, lengths) in enumerate(loop):
        images = images.to(device)
        captions = captions.to(device)
        lengths = lengths.to(device)

        predictions, alphas, decode_lengths = model(images, captions, lengths)

        # targets are the captions shifted by one (predict word t+1 from word t)
        targets = captions[:, 1:]

        # pack to remove <PAD> positions from the loss computation
        predictions_packed = pack_padded_sequence(
            predictions, decode_lengths, batch_first=True
        ).data
        targets_packed = pack_padded_sequence(
            targets, decode_lengths, batch_first=True
        ).data

        loss = criterion(predictions_packed, targets_packed)

        # "doubly stochastic attention" regularization from the Show, Attend & Tell paper
        # encourages the model to pay roughly equal attention to every image region
        # over the course of generating the whole caption
        loss += config.ALPHA_C * ((1. - alphas.sum(dim=1)) ** 2).mean()

        decoder_optimizer.zero_grad()
        if encoder_optimizer is not None:
            encoder_optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(model.decoder.parameters(), config.GRAD_CLIP)
        if encoder_optimizer is not None:
            nn.utils.clip_grad_norm_(model.encoder.parameters(), config.GRAD_CLIP)

        decoder_optimizer.step()
        if encoder_optimizer is not None:
            encoder_optimizer.step()

        losses.update(loss.item(), sum(decode_lengths))
        loop.set_postfix(loss=losses.avg)

    return losses.avg


def main():
    device = config.DEVICE
    print(f"Using device: {device}")

    train_loader, train_dataset = get_loader(
        images_dir=config.IMAGES_DIR,
        captions_file=config.CAPTIONS_FILE,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        train=True,
    )
    vocab = train_dataset.vocab
    vocab.save(config.VOCAB_PATH)

    model = ImageCaptioningModel(vocab_size=len(vocab)).to(device)

    pad_idx = vocab.stoi[config.PAD_TOKEN]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    decoder_optimizer = torch.optim.Adam(
        model.decoder.parameters(), lr=config.LEARNING_RATE_DECODER
    )
    encoder_optimizer = None
    if config.FINE_TUNE_ENCODER:
        encoder_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.encoder.parameters()),
            lr=config.LEARNING_RATE_ENCODER,
        )

    best_loss = float("inf")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        start = time.time()
        avg_loss = train_one_epoch(
            model, train_loader, criterion, encoder_optimizer, decoder_optimizer, epoch, device
        )
        elapsed = time.time() - start
        print(f"Epoch {epoch}/{config.NUM_EPOCHS} - avg loss: {avg_loss:.4f} - time: {elapsed:.1f}s")

        is_best = avg_loss < best_loss
        best_loss = min(avg_loss, best_loss)

        if config.SAVE_EVERY_EPOCH or is_best:
            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": decoder_optimizer.state_dict(),
                "loss": avg_loss,
                "vocab_size": len(vocab),
            }, is_best)

    print("Training complete.")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")
    print(f"Last epoch model saved to: {config.LAST_MODEL_PATH}")


if __name__ == "__main__":
    main()
