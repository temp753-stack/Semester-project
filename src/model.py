"""Модель: cointegrated/rubert-tiny2 с классификационной головой."""
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "cointegrated/rubert-tiny2"
MAX_LEN = 128
LABELS = {0: "benign", 1: "injection"}


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def tokenize(texts, tokenizer, max_len=MAX_LEN):
    """Полная токенизация в памяти (для небольших val/test выборок)."""
    return tokenizer(list(texts), truncation=True, padding="max_length",
                     max_length=max_len, return_tensors="pt")


class LazyTextDataset(torch.utils.data.IterableDataset):
    """Ленивая токенизация батчами — экономит RAM на большом train-сплите."""

    def __init__(self, texts, label_arr, tokenizer, max_len=MAX_LEN, batch_size=2048):
        self.texts = list(texts)
        self.labels = label_arr
        self.tok = tokenizer
        self.max_len = max_len
        self.bs = batch_size

    def __len__(self):
        return len(self.texts)

    def __iter__(self):
        order = np.random.permutation(len(self.texts)) if self._shuffle else np.arange(len(self.texts))
        for i in range(0, len(order), self.bs):
            idxs = order[i:i + self.bs]
            chunk = [self.texts[j] for j in idxs]
            enc = self.tok(chunk, truncation=True, padding="max_length",
                           max_length=self.max_len, return_tensors="pt")
            for j, gi in enumerate(idxs):
                item = {k: v[j] for k, v in enc.items()}
                item["labels"] = torch.tensor(int(self.labels[gi]), dtype=torch.long)
                yield item

    _shuffle = True


def load_model_and_tokenizer(model_name=MODEL_NAME, num_labels=2):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels)
    return model, tokenizer
