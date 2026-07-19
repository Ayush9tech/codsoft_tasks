"""
config.py
---------
Central place for every path and hyperparameter used across the project.
Edit these values to point at your dataset and to tune training.
"""

import torch
import os

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# Expected dataset layout (Flickr8k / Flickr30k style):
#   DATA_DIR/
#       images/                 <- all .jpg images
#       captions.txt            <- lines formatted as: image_filename,caption text
#
# Example captions.txt line:
#   1000268201_693b08cb0e.jpg,A child in a pink dress is climbing up a stairway.
DATA_DIR = "data"
IMAGES_DIR = os.path.join(DATA_DIR, "images")
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")

CHECKPOINT_DIR = "checkpoints"
VOCAB_PATH = os.path.join(CHECKPOINT_DIR, "vocab.pkl")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth.tar")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth.tar")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# Device
# ------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else
                       "cpu")

# ------------------------------------------------------------------
# Vocabulary
# ------------------------------------------------------------------
FREQ_THRESHOLD = 5          # a word must appear at least this many times to enter the vocab
PAD_TOKEN = "<PAD>"
START_TOKEN = "<SOS>"
END_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

# ------------------------------------------------------------------
# Model architecture
# ------------------------------------------------------------------
ENCODER_TYPE = "resnet50"    # options: "resnet50", "resnet101", "vgg16"
EMBED_SIZE = 256             # dimension of word/image embeddings
ATTENTION_DIM = 256          # dimension of the attention layer
DECODER_DIM = 512            # hidden size of the LSTM decoder
DROPOUT = 0.5
FINE_TUNE_ENCODER = False    # set True to unfreeze the last CNN block during training

# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 2
NUM_EPOCHS = 2
LEARNING_RATE_ENCODER = 1e-4
LEARNING_RATE_DECODER = 4e-4
GRAD_CLIP = 5.0
ALPHA_C = 1.0                # regularization strength for attention "doubly stochastic" penalty
PRINT_EVERY = 100            # print training loss every N batches
SAVE_EVERY_EPOCH = True

# ------------------------------------------------------------------
# Inference
# ------------------------------------------------------------------
MAX_CAPTION_LENGTH = 50
BEAM_SIZE = 3
