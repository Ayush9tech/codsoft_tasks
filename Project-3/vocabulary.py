"""
vocabulary.py
-------------
Builds and stores the word <-> index mapping used to turn captions into
tensors of token ids, and back again.
"""

import re
import pickle
from collections import Counter

import config


class Vocabulary:
    def __init__(self, freq_threshold=config.FREQ_THRESHOLD):
        self.freq_threshold = freq_threshold

        self.itos = {
            0: config.PAD_TOKEN,
            1: config.START_TOKEN,
            2: config.END_TOKEN,
            3: config.UNK_TOKEN,
        }
        self.stoi = {v: k for k, v in self.itos.items()}

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenize(text):
        """Lowercase + simple word tokenizer (no external downloads needed)."""
        text = text.lower().strip()
        tokens = re.findall(r"[a-z0-9']+", text)
        return tokens

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = len(self.itos)  # start after the 4 special tokens

        for sentence in sentence_list:
            frequencies.update(self.tokenize(sentence))

        for word, freq in frequencies.items():
            if freq >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

        print(f"Vocabulary built: {len(self.itos)} tokens "
              f"(threshold={self.freq_threshold}).")

    def numericalize(self, text):
        tokenized = self.tokenize(text)
        return [
            self.stoi.get(token, self.stoi[config.UNK_TOKEN])
            for token in tokenized
        ]

    def denumericalize(self, indices):
        """Convert a list of token ids back into a readable sentence."""
        words = []
        for idx in indices:
            token = self.itos.get(int(idx), config.UNK_TOKEN)
            if token == config.END_TOKEN:
                break
            if token in (config.PAD_TOKEN, config.START_TOKEN):
                continue
            words.append(token)
        return " ".join(words)

    def save(self, path=config.VOCAB_PATH):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Vocabulary saved to {path}")

    @staticmethod
    def load(path=config.VOCAB_PATH):
        with open(path, "rb") as f:
            vocab = pickle.load(f)
        print(f"Vocabulary loaded from {path} ({len(vocab)} tokens)")
        return vocab
