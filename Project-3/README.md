# Image Captioning AI (CNN + Attention LSTM)

Combines a pretrained CNN (ResNet-50 / ResNet-101 / VGG16) for visual feature
extraction with an attention-based LSTM decoder that generates natural
language captions, following the "Show, Attend and Tell" architecture.

## How it works

1. **Encoder (CNN)** — A pretrained ResNet or VGG (ImageNet weights) has its
   final classification layers removed. Instead of a single feature vector,
   it outputs a **7x7 grid of feature vectors**, one per spatial region of
   the image. The CNN is frozen by default (fast, avoids overfitting on
   small datasets); you can unfreeze it later for fine-tuning.
2. **Attention** — At every decoding step, an attention module looks at all
   49 spatial regions and the decoder's current hidden state, and computes
   a weighted combination of image regions to focus on — e.g. it can "look
   at" the dog while generating the word "dog".
3. **Decoder (LSTM)** — An LSTM takes the previous word + the attended image
   context at each step and predicts the next word, until it emits `<EOS>`
   or hits the max length. Captions can be decoded greedily or with beam
   search (beam search generally gives better results).

## Files

| File | Purpose |
|---|---|
| `config.py` | All paths and hyperparameters — edit this first |
| `vocabulary.py` | Builds the word <-> index mapping from your captions |
| `dataset.py` | PyTorch `Dataset`/`DataLoader`, image preprocessing, padding |
| `model.py` | `EncoderCNN`, `Attention`, `DecoderRNN`, `ImageCaptioningModel` |
| `train.py` | Training loop, checkpointing |
| `predict.py` | Generate a caption for new image(s) |
| `evaluate.py` | Compute BLEU-1..4 on a held-out set |
| `utils.py` | Checkpoint save/load, running-average loss tracker |
| `requirements.txt` | Python dependencies |

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Prepare your dataset

Download a captioning dataset — **Flickr8k** is the easiest to start with
(~1GB, 8,000 images, 5 captions each). Flickr30k or MS-COCO work too, just
larger.

Arrange it like this:

```
data/
  images/
    1000268201_693b08cb0e.jpg
    1001773457_577c3a7d70.jpg
    ...
  captions.txt
```

`captions.txt` must be a CSV with a header row and two columns,
`image,caption` (Flickr8k's official `captions.txt` is already in this
format):

```
image,caption
1000268201_693b08cb0e.jpg,A child in a pink dress is climbing up a stairway.
1000268201_693b08cb0e.jpg,A girl going into a wooden building.
1001773457_577c3a7d70.jpg,A black dog and a spotted dog are fighting.
```

Multiple rows may (and should) reuse the same image filename for its
different reference captions.

Then in `config.py`, double check:
```python
DATA_DIR = "data"
IMAGES_DIR = "data/images"
CAPTIONS_FILE = "data/captions.txt"
```

## 3. Train

```bash
python train.py
```

- The vocabulary is built automatically from your captions on first run and
  saved to `checkpoints/vocab.pkl`.
- Checkpoints save to `checkpoints/last_model.pth.tar` every epoch and
  `checkpoints/best_model.pth.tar` whenever loss improves.
- Training on a GPU is strongly recommended (CPU works but is slow).
  A GPU with 8GB+ VRAM comfortably handles the default batch size of 32.
- Adjust `NUM_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE_DECODER`, `ENCODER_TYPE`
  etc. in `config.py` to taste.

To switch the backbone CNN, just change one line in `config.py`:
```python
ENCODER_TYPE = "resnet50"   # or "resnet101", "vgg16"
```

## 4. Generate captions

```bash
python predict.py --image path/to/photo.jpg
python predict.py --image photo1.jpg photo2.jpg --method greedy
python predict.py --image photo.jpg --method beam --beam_size 5
```

## 5. Evaluate (optional)

If you held out a validation split as its own captions CSV:

```bash
python evaluate.py --captions data/val_captions.txt
```

This reports BLEU-1 through BLEU-4 against the ground-truth captions.

## Tips for better results

- **More data helps a lot.** Flickr8k is fine for learning the pipeline;
  Flickr30k or MS-COCO produce noticeably more fluent captions.
- **Beam search > greedy decoding** for caption quality, at the cost of a
  bit more compute at inference time.
- **Fine-tune the encoder** after a few epochs of decoder-only training:
  set `FINE_TUNE_ENCODER = True` in `config.py` and lower
  `LEARNING_RATE_ENCODER` — this unfreezes the last ~30% of CNN layers.
- **Train longer + reduce learning rate on plateau** for a real production
  model; this repo keeps the loop simple, but you can drop in a
  `torch.optim.lr_scheduler.ReduceLROnPlateau` around the decoder optimizer
  in `train.py` if you want.
- **Try a Transformer decoder** as a follow-up: swap `DecoderRNN`'s LSTM
  cell + attention loop for a standard `nn.TransformerDecoder` stack fed
  the same encoder spatial features as its `memory` — the encoder,
  dataset, and training loop here need no changes to support that swap.

## Architecture reference

This implementation follows *Xu et al., 2015 — "Show, Attend and Tell:
Neural Image Caption Generation with Visual Attention"*.
