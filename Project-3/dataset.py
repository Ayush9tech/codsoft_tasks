"""
dataset.py
----------
PyTorch Dataset + DataLoader for image-caption pairs, plus a collate
function that pads captions of different lengths into a single batch tensor.
"""

import os
import pandas as pd
from PIL import Image

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import config
from vocabulary import Vocabulary


class CaptionDataset(Dataset):
    """
    Expects a captions file with lines of the form:
        image_filename,caption text
    and all images present in `images_dir`.
    Multiple rows may share the same image filename (multiple captions/image).
    """

    def __init__(self, images_dir, captions_file, vocab=None, transform=None,
                 freq_threshold=config.FREQ_THRESHOLD):
        self.images_dir = images_dir
        self.df = pd.read_csv(captions_file)

        # Be tolerant of either "image,caption" or "image_name,caption" headers
        cols = [c.lower() for c in self.df.columns]
        self.df.columns = cols
        image_col = "image" if "image" in cols else cols[0]
        caption_col = "caption" if "caption" in cols else cols[1]

        self.images = self.df[image_col].tolist()
        self.captions = self.df[caption_col].tolist()

        self.transform = transform or default_transform()

        if vocab is None:
            self.vocab = Vocabulary(freq_threshold)
            self.vocab.build_vocabulary(self.captions)
        else:
            self.vocab = vocab

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_name = self.images[index]
        img_path = os.path.join(self.images_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        numericalized = [self.vocab.stoi[config.START_TOKEN]]
        numericalized += self.vocab.numericalize(caption)
        numericalized.append(self.vocab.stoi[config.END_TOKEN])

        return image, torch.tensor(numericalized), len(numericalized)


def default_transform(train=True):
    """Standard ImageNet preprocessing expected by pretrained ResNet/VGG."""
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


class CapsCollate:
    """Pads a batch of variable-length caption tensors to the same length."""

    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images = [item[0].unsqueeze(0) for item in batch]
        images = torch.cat(images, dim=0)

        captions = [item[1] for item in batch]
        lengths = torch.tensor([item[2] for item in batch])
        captions = pad_sequence(captions, batch_first=True, padding_value=self.pad_idx)

        # sort by length descending -- convenient for pack_padded_sequence downstream
        lengths, sort_idx = lengths.sort(descending=True)
        images = images[sort_idx]
        captions = captions[sort_idx]

        return images, captions, lengths


def get_loader(images_dir, captions_file, vocab=None, transform=None,
               batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS,
               shuffle=True, train=True):
    dataset = CaptionDataset(
        images_dir=images_dir,
        captions_file=captions_file,
        vocab=vocab,
        transform=transform or default_transform(train=train),
    )

    pad_idx = dataset.vocab.stoi[config.PAD_TOKEN]

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        collate_fn=CapsCollate(pad_idx=pad_idx),
        pin_memory=True,
    )
    return loader, dataset
