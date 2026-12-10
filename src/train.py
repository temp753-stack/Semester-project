"""Fine-tuning rubert-tiny2 для детекции prompt injection.

Запуск конфигураций (Эксперименты):
  python src/train.py --config baseline_tiny       # A: head-only (заморозить body)
  python src/train.py --config full_ft             # B: полный fine-tune
  python src/train.py --config full_ft_lr3e5       # C: полный fine-tune, lr=3e-5
  python src/train.py --config full_ft_len256      # D: полный fine-tune, maxlen=256
"""
import argparse
import json
import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from data import build_dataset, train_val_test_split
from model import TextDataset, tokenize, load_model_and_tokenizer, MAX_LEN

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIGS = {
    "baseline_zero": dict(kind="zero_shot"),
    "baseline_tiny":    dict(kind="ft", lr=1e-4, epochs=2, bs=64, maxlen=128, freeze_body=True,  frac=1.0),
    "full_ft":          dict(kind="ft", lr=5e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=1.0),
    "full_ft_lr3e5":    dict(kind="ft", lr=3e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=1.0),
    "full_ft_len256":   dict(kind="ft", lr=5e-5, epochs=3, bs=128, maxlen=256, freeze_body=False, frac=1.0),
    "full_ft_small":    dict(kind="ft", lr=5e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=0.2),
}


def metrics_from_probs(y_true, probs, thr=0.5):
    y_pred = (probs >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else None
    fpr = fp / max(1, fp + tn)
    return dict(acc=acc, precision=prec, recall=rec, f1=f1, auc=auc,
                fpr=fpr, confusion=[[tn, fp], [fn, tp]])


def zero_shot_baseline(val_df, test_df):
    """Baseline без fine-tuning: TF-IDF (слова+символы) + логистическая регрессия."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    import scipy.sparse as sp

    class ConcatTfidf(Pipeline):
        pass

    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=80000,
                            sublinear_tf=True)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=80000,
                            sublinear_tf=True)

    class TwoVec:
        def fit(self, X, y=None):
            self.a = vec_w.fit(X)
            self.b = vec_c.fit(X)
            return self

        def transform(self, X):
            return sp.hstack([self.a.transform(X), self.b.transform(X)])

        def fit_transform(self, X, y=None):
            return self.fit(X).transform(X)

    pipe = Pipeline([("tfidf", TwoVec()), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(val_df["text"].tolist(), val_df["label"].values)
    probs = pipe.predict_proba(test_df["text"].tolist())[:, 1]
    return metrics_from_probs(test_df["label"].values, probs)


def evaluate(model, loader):
    model.eval()
    all_probs, all_y = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            all_probs.append(probs.cpu().numpy())
            all_y.append(batch["labels"].cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_y)


def finetune(cfg, name, df=None, max_train=8000):
    torch.manual_seed(42)
    np.random.seed(42)
    if df is None:
        df = build_dataset()
    train_df, val_df, test_df = train_val_test_split(df)
    # Для воспроизводимости и экономии RAM фиксируем подвыборку train (стратифицированно)
    if len(train_df) > max_train:
        train_df = train_df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max_train // 2), random_state=42)).reset_index(drop=True)
    if cfg.get("frac", 1.0) < 1.0:
        train_df = train_df.sample(frac=cfg["frac"], random_state=42)

    model, tok = load_model_and_tokenizer()
    if cfg["freeze_body"]:
        for p in model.bert.parameters():
            p.requires_grad = False

    from model import LazyTextDataset
    maxlen = cfg["maxlen"]
    tr_ds = TextDataset(tokenize(train_df["text"], tok, maxlen), train_df["label"].values)
    # val/test тоже ограничиваем по размеру (стратифицированно) — экономия RAM на CPU
    max_eval = 2000
    def _sub(d):
        if len(d) <= max_eval:
            return d
        return d.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max_eval // 2), random_state=42)).reset_index(drop=True)
    val_df, test_df = _sub(val_df), _sub(test_df)
    va_ds = TextDataset(tokenize(val_df["text"], tok, maxlen), val_df["label"].values)
    te_ds = TextDataset(tokenize(test_df["text"], tok, maxlen), test_df["label"].values)
    tr_dl = DataLoader(tr_ds, batch_size=cfg["bs"])
    va_dl = DataLoader(va_ds, batch_size=256)
    te_dl = DataLoader(te_ds, batch_size=256)

    model.to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=cfg["lr"], weight_decay=0.01)
    total_steps = len(tr_dl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    best_val_f1, best_state = -1, None
    history = []
    for ep in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(tr_dl):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            epoch_loss += loss.item()
            if step % 200 == 0:
                print(f"[{name}] ep{ep} step{step}/{len(tr_dl)} loss={loss.item():.4f}", flush=True)
        vp, vy = evaluate(model, va_dl)
        vm = metrics_from_probs(vy, vp)
        history.append(dict(epoch=ep, loss=epoch_loss / len(tr_dl), **{k: vm[k] for k in ("acc", "f1", "auc")}))
        print(f"[{name}] val F1={vm['f1']:.4f} AUC={vm['auc']:.4f}", flush=True)
        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(DEVICE)
    tp_, ty = evaluate(model, te_dl)
    test_metrics = metrics_from_probs(ty, tp_)
    val_metrics = metrics_from_probs(*evaluate(model, va_dl))

    out_dir = os.path.join(MODELS, name)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    res = dict(config=name, params=cfg, val=val_metrics, test=test_metrics, history=history)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"metrics_{name}.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[{name}] TEST: {json.dumps(test_metrics, ensure_ascii=False)}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS) + ["zero_shot"])
    args = ap.parse_args()
    df = build_dataset()
    _, val_df, test_df = train_val_test_split(df)
    if args.config == "zero_shot":
        m = zero_shot_baseline(val_df, test_df)
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, "metrics_zero_shot.json"), "w") as f:
            json.dump(dict(config="zero_shot", test=m), f, indent=2, ensure_ascii=False)
        print("ZERO-SHOT TEST:", m)
    else:
        finetune(CONFIGS[args.config], args.config, df)
