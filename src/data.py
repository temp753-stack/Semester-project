"""Загрузка и подготовка данных dmtrdr/russian_prompt_injections.

Задача: бинарная классификация — prompt injection (1) vs benign (0).
Инъекции берутся из датасета dmtrdr/russian_prompt_injections,
нейтральные примеры — из корпуса rus_text_docs того же датасета
(обычные русские тексты без признаков атаки).
"""
import os
import re
import numpy as np
import pandas as pd
from datasets import load_dataset

SEED = 42
HF_DATASET = "dmtrdr/russian_prompt_injections"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PROCESSED = os.path.join(DATA_DIR, "processed.csv")


def _clean(text: str) -> str:
    text = str(text).replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_dataset(rebuild: bool = False) -> pd.DataFrame:
    """Собирает сбалансированный бинарный датасет и кэширует в data/processed.csv."""
    if os.path.exists(PROCESSED) and not rebuild:
        return pd.read_csv(PROCESSED)

    rng = np.random.default_rng(SEED)
    ds = load_dataset(HF_DATASET)["train"].to_pandas()

    # --- Инъекции (positive): колонка prompt_en содержит русский текст атак ---
    inj = ds[["prompt_en", "class", "source"]].rename(columns={"prompt_en": "text"})
    inj = inj[inj["class"] != "benign"]
    inj["label"] = 1

    # --- Benign (negative): обычный русский язык из корпуса документов ---
    docs = ds[["prompt_ru"]].rename(columns={"prompt_ru": "text"})
    docs["label"] = 0
    docs["class"] = "benign"
    docs["source"] = "rus_text_docs"

    df = pd.concat([inj, docs], ignore_index=True)
    df["text"] = df["text"].map(_clean)
    df = df[df["text"].str.len() >= 5]
    df = df.drop_duplicates(subset=["text"])

    pos = df[df.label == 1]
    neg = df[df.label == 0]
    n = min(len(pos), len(neg))
    neg_idx = rng.choice(neg.index.values, size=n, replace=False)
    pos_idx = rng.choice(pos.index.values, size=n, replace=False)
    df = df.loc[np.concatenate([pos_idx, neg_idx])].sample(frac=1, random_state=SEED)
    df = df.reset_index(drop=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(PROCESSED, index=False)
    return df


def train_val_test_split(df: pd.DataFrame, val_size=0.1, test_size=0.15, seed=SEED):
    from sklearn.model_selection import train_test_split
    train, tmp = train_test_split(df, test_size=val_size + test_size,
                                  random_state=seed, stratify=df["label"])
    rel = test_size / (val_size + test_size)
    val, test = train_test_split(tmp, test_size=rel, random_state=seed,
                                 stratify=tmp["label"])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    d = build_dataset(rebuild=True)
    print(d.shape)
    print(d["label"].value_counts())
    print(d["class"].value_counts())
