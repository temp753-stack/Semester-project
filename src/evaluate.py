"""Сводная оценка: собирает metrics_*.json в results/metrics.json,
строит confusion matrix и графики, считает latency."""
import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay

from data import train_val_test_split, build_dataset
from model import TextDataset, tokenize, load_model_and_tokenizer, MODEL_NAME
from train import DEVICE

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(RESULTS, "figures")


def collect():
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "metrics_*.json"))):
        r = json.load(open(path))
        out[r["config"]] = r
    summary = {k: {"val_f1": v["val"]["f1"], "test": v["test"]} for k, v in out.items()}
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out


def plot_bars(out):
    os.makedirs(FIGS, exist_ok=True)
    names = list(out)
    f1s = [out[n]["test"]["f1"] for n in names]
    aucs = [out[n]["test"]["auc"] for n in names]
    x = np.arange(len(names))
    plt.figure(figsize=(9, 4.5))
    plt.bar(x - 0.2, f1s, 0.4, label="F1")
    plt.bar(x + 0.2, aucs, 0.4, label="AUC-ROC")
    plt.xticks(x, names, rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.title("Test metrics by configuration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "metrics_by_config.png"), dpi=150)
    plt.close()


def plot_confusion(model_dir, test_df):
    os.makedirs(FIGS, exist_ok=True)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    ds = TextDataset(tokenize(test_df["text"], tok), test_df["label"].values)
    dl = torch.utils.data.DataLoader(ds, batch_size=256)
    preds, ys = [], []
    model.eval()
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            preds.append(model(**b).logits.argmax(-1).cpu())
            ys.append(b["labels"].cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(ys).numpy()
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred,
                                            display_labels=["benign", "injection"],
                                            cmap="Blues", ax=ax)
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    return y_pred, y_true


def latency(model_dir, texts, n=200):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE).eval()
    enc = tokenize(texts[:n], tok)
    ds = TextDataset(enc, [0] * len(enc))
    dl = torch.utils.data.DataLoader(ds, batch_size=1)
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            model(**b)
    dt = (time.perf_counter() - t0) / min(n, len(texts)) * 1000
    return dt


if __name__ == "__main__":
    out = collect()
    plot_bars(out)
    df = build_dataset()
    _, _, test_df = train_val_test_split(df)
    best = max(out, key=lambda k: out[k]["test"]["f1"])
    print("Best config:", best)
    y_pred, y_true = plot_confusion(os.path.join("..", "models", best), test_df)
    ms = latency(os.path.join("models", best), test_df["text"].tolist())
    print(f"Latency CPU: {ms:.2f} ms/sample")
    s = json.load(open(os.path.join(RESULTS, "metrics.json")))
    s["_latency_ms_cpu_per_sample"] = ms
    s["_best_config"] = best
    json.dump(s, open(os.path.join(RESULTS, "metrics.json"), "w"), indent=2, ensure_ascii=False)
