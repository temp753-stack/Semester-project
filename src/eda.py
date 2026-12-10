"""EDA: графики распределений по data/processed.csv -> results/figures/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import build_dataset, train_val_test_split

FIGS = os.path.join(os.path.dirname(__file__), "..", "results", "figures")


def main():
    os.makedirs(FIGS, exist_ok=True)
    df = build_dataset()
    tr, va, te = train_val_test_split(df)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df[df.label == 1]["class"].value_counts().plot.barh(ax=ax[0], color="crimson")
    ax[0].set_title("Типы инъекций (positive)")
    df["source"].value_counts().head(8).plot.barh(ax=ax[1], color="steelblue")
    ax[1].set_title("Источник текста")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "eda_classes.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for lab, c in [(0, "tab:green"), (1, "tab:red")]:
        L = np.log10(df[df.label == lab]["text"].str.len() + 1)
        ax.hist(L, bins=50, alpha=0.55, label="benign" if lab == 0 else "injection", color=c)
    ax.set_xlabel("log10(длина символа)"); ax.legend(); ax.set_title("Длины текстов")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "eda_lengths.png"), dpi=150); plt.close(fig)

    stats = dict(
        total=len(df), n_pos=int((df.label == 1).sum()), n_neg=int((df.label == 0).sum()),
        train=len(tr), val=len(va), test=len(te),
        dupes_removed=None,
        median_len_pos=float(df[df.label == 1]["text"].str.len().median()),
        median_len_neg=float(df[df.label == 0]["text"].str.len().median()),
        class_counts=df["class"].value_counts().to_dict(),
    )
    with open(os.path.join(FIGS, "..", "eda_stats.json"), "w") as f:
        import json; json.dump(stats, f, indent=2, ensure_ascii=False)
    print(stats)


if __name__ == "__main__":
    main()
