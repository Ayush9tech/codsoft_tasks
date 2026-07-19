"""
utils.py
--------
Small helper functions: checkpoint saving/loading and an AverageMeter
for tracking running loss during training.
"""

import torch
import config


def save_checkpoint(state, is_best, filename=config.LAST_MODEL_PATH):
    torch.save(state, filename)
    if is_best:
        torch.save(state, config.BEST_MODEL_PATH)


def load_checkpoint(filepath, model, optimizer=None, device=config.DEVICE):
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    epoch = checkpoint.get("epoch", 0)
    print(f"Loaded checkpoint '{filepath}' (epoch {epoch})")
    return epoch


class AverageMeter:
    """Tracks a running average of a value (e.g. loss) across a training run."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
