"""
model.py
--------
- EncoderCNN: wraps a pretrained ResNet or VGG, strips the classification
  head, and outputs a spatial grid of feature vectors (for attention).
- Attention: additive (Bahdanau-style) attention over the spatial features.
- DecoderRNN: an LSTM that attends over the image features at every step
  and generates the caption one word at a time.
- ImageCaptioningModel: thin wrapper tying encoder + decoder together.

This follows the "Show, Attend and Tell" architecture, which tends to give
noticeably better and more interpretable captions than a plain CNN->LSTM
model with no attention.
"""

import torch
import torch.nn as nn
import torchvision

import config


class EncoderCNN(nn.Module):
    def __init__(self, encoder_type=config.ENCODER_TYPE, fine_tune=config.FINE_TUNE_ENCODER):
        super().__init__()
        self.encoder_type = encoder_type

        if encoder_type == "resnet50":
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
            backbone = torchvision.models.resnet50(weights=weights)
            modules = list(backbone.children())[:-2]  # drop avgpool + fc -> keep spatial map
            self.feature_dim = 2048
        elif encoder_type == "resnet101":
            weights = torchvision.models.ResNet101_Weights.IMAGENET1K_V2
            backbone = torchvision.models.resnet101(weights=weights)
            modules = list(backbone.children())[:-2]
            self.feature_dim = 2048
        elif encoder_type == "vgg16":
            weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
            backbone = torchvision.models.vgg16(weights=weights)
            modules = list(backbone.features.children())  # conv layers only
            self.feature_dim = 512
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

        self.backbone = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))  # fixed 7x7 spatial grid

        self.fine_tune(fine_tune)

    def forward(self, images):
        """
        images: (batch, 3, H, W)
        returns: (batch, num_pixels=49, feature_dim) spatial feature vectors
        """
        features = self.backbone(images)          # (batch, feature_dim, h, w)
        features = self.adaptive_pool(features)    # (batch, feature_dim, 7, 7)
        features = features.permute(0, 2, 3, 1)    # (batch, 7, 7, feature_dim)
        features = features.reshape(features.size(0), -1, features.size(-1))  # (batch, 49, feature_dim)
        return features

    def fine_tune(self, fine_tune=True):
        """By default the CNN is frozen (faster training, less overfitting on
        small datasets). Set fine_tune=True in config to unfreeze the last
        couple of blocks for a final round of fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        if fine_tune:
            # only unfreeze the last ~30% of layers
            children = list(self.backbone.children())
            for layer in children[int(len(children) * 0.7):]:
                for param in layer.parameters():
                    param.requires_grad = True


class Attention(nn.Module):
    """Additive attention: scores each spatial location given the decoder's
    previous hidden state, then produces a weighted sum of image features."""

    def __init__(self, encoder_dim, decoder_dim, attention_dim=config.ATTENTION_DIM):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        """
        encoder_out: (batch, num_pixels, encoder_dim)
        decoder_hidden: (batch, decoder_dim)
        returns: attention_weighted_encoding (batch, encoder_dim), alpha (batch, num_pixels)
        """
        att1 = self.encoder_att(encoder_out)                 # (batch, num_pixels, attn_dim)
        att2 = self.decoder_att(decoder_hidden)               # (batch, attn_dim)
        att = self.full_att(self.relu(att1 + att2.unsqueeze(1))).squeeze(2)  # (batch, num_pixels)
        alpha = self.softmax(att)                             # (batch, num_pixels)
        attention_weighted_encoding = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (batch, encoder_dim)
        return attention_weighted_encoding, alpha


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, encoder_dim, embed_size=config.EMBED_SIZE,
                 decoder_dim=config.DECODER_DIM, attention_dim=config.ATTENTION_DIM,
                 dropout=config.DROPOUT):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim

        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.dropout = nn.Dropout(dropout)

        # LSTMCell so we can run the attention + recurrence manually, step by step
        self.lstm_cell = nn.LSTMCell(embed_size + encoder_dim, decoder_dim, bias=True)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)   # initial hidden state from mean image features
        self.init_c = nn.Linear(encoder_dim, decoder_dim)   # initial cell state
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)   # gating scalar for attention (as in the paper)
        self.sigmoid = nn.Sigmoid()

        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, encoder_out):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, encoder_out, captions, lengths):
        """
        encoder_out: (batch, num_pixels, encoder_dim)
        captions: (batch, max_len)  -- includes <SOS> ... <EOS>
        lengths: (batch,) actual lengths including <SOS>/<EOS>

        Teacher forcing: at each step we feed the ground-truth previous word.
        We predict word t+1 from words[0..t], so we decode for length-1 steps.
        """
        batch_size = encoder_out.size(0)
        decode_lengths = (lengths - 1).tolist()
        max_len = max(decode_lengths)

        embeddings = self.embedding(captions)  # (batch, max_len, embed_size)
        h, c = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(batch_size, max_len, self.vocab_size, device=encoder_out.device)
        alphas = torch.zeros(batch_size, max_len, encoder_out.size(1), device=encoder_out.device)

        for t in range(max_len):
            batch_size_t = sum([l > t for l in decode_lengths])
            attention_weighted_encoding, alpha = self.attention(
                encoder_out[:batch_size_t], h[:batch_size_t]
            )
            gate = self.sigmoid(self.f_beta(h[:batch_size_t]))
            attention_weighted_encoding = gate * attention_weighted_encoding

            lstm_input = torch.cat(
                [embeddings[:batch_size_t, t, :], attention_weighted_encoding], dim=1
            )
            h_t, c_t = self.lstm_cell(lstm_input, (h[:batch_size_t], c[:batch_size_t]))
            h = torch.cat([h_t, h[batch_size_t:]], dim=0) if batch_size_t < batch_size else h_t
            c = torch.cat([c_t, c[batch_size_t:]], dim=0) if batch_size_t < batch_size else c_t

            preds = self.fc(self.dropout(h_t))
            predictions[:batch_size_t, t, :] = preds
            alphas[:batch_size_t, t, :] = alpha

        return predictions, alphas, decode_lengths

    @torch.no_grad()
    def sample_greedy(self, encoder_out, vocab, max_len=config.MAX_CAPTION_LENGTH):
        """Greedy decoding for a single image (batch size 1)."""
        h, c = self.init_hidden_state(encoder_out)
        word = torch.tensor([vocab.stoi[config.START_TOKEN]], device=encoder_out.device)

        sampled_ids = []
        for _ in range(max_len):
            embed = self.embedding(word)  # (1, embed_size)
            attention_weighted_encoding, _ = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding

            lstm_input = torch.cat([embed, attention_weighted_encoding], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))
            preds = self.fc(h)
            predicted = preds.argmax(dim=1)
            sampled_ids.append(predicted.item())

            if predicted.item() == vocab.stoi[config.END_TOKEN]:
                break
            word = predicted

        return sampled_ids

    @torch.no_grad()
    def sample_beam_search(self, encoder_out, vocab, beam_size=config.BEAM_SIZE,
                            max_len=config.MAX_CAPTION_LENGTH):
        """Beam search decoding for a single image (batch size 1). Usually
        produces noticeably better captions than greedy decoding."""
        device = encoder_out.device
        k = beam_size
        vocab_size = self.vocab_size

        encoder_dim = encoder_out.size(-1)
        encoder_out = encoder_out.expand(k, encoder_out.size(1), encoder_dim)  # (k, num_pixels, encoder_dim)

        seqs = torch.full((k, 1), vocab.stoi[config.START_TOKEN], dtype=torch.long, device=device)
        top_k_scores = torch.zeros(k, 1, device=device)

        h, c = self.init_hidden_state(encoder_out)

        complete_seqs = []
        complete_seqs_scores = []

        step = 1
        k_prev_words = seqs[:, -1]

        while True:
            embed = self.embedding(k_prev_words)  # (k, embed_size)
            attention_weighted_encoding, _ = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding

            lstm_input = torch.cat([embed, attention_weighted_encoding], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))
            scores = torch.log_softmax(self.fc(h), dim=1)  # (k, vocab_size)
            scores = top_k_scores.expand_as(scores) + scores

            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)

            prev_word_inds = top_k_words // vocab_size
            next_word_inds = top_k_words % vocab_size

            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)

            incomplete_inds = [
                i for i, w in enumerate(next_word_inds)
                if w.item() != vocab.stoi[config.END_TOKEN]
            ]
            complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))

            if complete_inds:
                complete_seqs.extend(seqs[complete_inds].tolist())
                complete_seqs_scores.extend(top_k_scores[complete_inds])

            k -= len(complete_inds)
            if k == 0:
                break

            seqs = seqs[incomplete_inds]
            h = h[prev_word_inds[incomplete_inds]]
            c = c[prev_word_inds[incomplete_inds]]
            encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
            top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete_inds]

            step += 1
            if step > max_len:
                complete_seqs.extend(seqs.tolist())
                complete_seqs_scores.extend(top_k_scores.squeeze(1))
                break

        best_idx = complete_seqs_scores.index(max(complete_seqs_scores))
        return complete_seqs[best_idx]


class ImageCaptioningModel(nn.Module):
    """Convenience wrapper bundling encoder + decoder together."""

    def __init__(self, vocab_size):
        super().__init__()
        self.encoder = EncoderCNN()
        self.decoder = DecoderRNN(vocab_size=vocab_size, encoder_dim=self.encoder.feature_dim)

    def forward(self, images, captions, lengths):
        encoder_out = self.encoder(images)
        predictions, alphas, decode_lengths = self.decoder(encoder_out, captions, lengths)
        return predictions, alphas, decode_lengths

    @torch.no_grad()
    def caption_image(self, image, vocab, method="beam", beam_size=config.BEAM_SIZE):
        """image: a single preprocessed image tensor of shape (1, 3, H, W)."""
        self.eval()
        encoder_out = self.encoder(image)
        if method == "beam":
            ids = self.decoder.sample_beam_search(encoder_out, vocab, beam_size=beam_size)
        else:
            ids = self.decoder.sample_greedy(encoder_out, vocab)
        return vocab.denumericalize(ids)
