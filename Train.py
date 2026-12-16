import os
# Когда модель уже скачана, чтобы не стучаться на HF
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# Чтобы не скачивать предкомпилированные CUDA-ядра
os.environ["USE_KERNELS"] = "0"
import logging
# Отключение предупреждений от модуля kernels._internals.hf_hub
logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)
import copy
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Вспомогательный функции

def freeze_backbone(model):
    """
    Замораживает все слои энкодера BERT, оставляя обучаемым только классификатор.
    """
    for param in model.bert.parameters():
        param.requires_grad = False
    # Классификатор по умолчанию остается обучаемым
    for param in model.classifier.parameters():
        param.requires_grad = True
    return model


def compute_metrics(eval_pred):
    """
    Вычисляет accuracy, precision, recall и F1 для бинарной классификации.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    params: dict,
    model_name: str = "cointegrated/rubert-tiny2",
    output_dir: str = "models",
    local_model_dir: str = "hf_models/rubert-tiny2",
    seed: int = 42,
) -> tuple:
    """
    Обучает модель rubert-tiny2 с заданными гиперпараметрами.

    Возвращает:
        model: обученная модель
        tokenizer: токенизатор
        trainer: объект Trainer (для доступа к истории)
    """
    
    # Подготовка данных
    # Обрезка подвыборки train, если она задана
    if params.get("frac", 1.0) < 1.0:
        train_df = train_df.sample(frac=params["frac"], random_state=seed).reset_index(drop=True)

    # Создание Dataset'ов Hugging Face
    train_dataset = Dataset.from_pandas(train_df[["prompt", "class"]].rename(columns={"prompt": "text", "class": "label"}))
    val_dataset = Dataset.from_pandas(val_df[["prompt", "class"]].rename(columns={"prompt": "text", "class": "label"}))

    # Загрузка модели и токенизатора
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        local_model_dir, num_labels=2, local_files_only=True)

    # Заморозка backbone, если требуется
    if params.get("freeze_body", False):
        model = freeze_backbone(model)

    # Токенизация
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=params.get("maxlen", 128),
            padding=False,
        )

    train_dataset = train_dataset.map(tokenize_fn, batched=True)
    val_dataset = val_dataset.map(tokenize_fn, batched=True)

    # Удаление текстовых колонок, оставляем только input_ids, attention_mask, label
    train_dataset = train_dataset.remove_columns(["text"])
    val_dataset = val_dataset.remove_columns(["text"])

    # Настройка обучения
    # Уникальное имя для сохранения
    exp_name = f"lr{params['lr']}_ep{params['epochs']}_bs{params['bs']}_len{params['maxlen']}_freeze{params['freeze_body']}_frac{params['frac']}"
    exp_name = exp_name.replace(".", "").replace("-", "")

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, exp_name),
        learning_rate=params["lr"],
        num_train_epochs=params["epochs"],
        per_device_train_batch_size=params["bs"],
        per_device_eval_batch_size=params["bs"] * 2,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",      # Оценка на валидации в конце каждой эпохи
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=seed,
        report_to="none",
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Обучение
    trainer.train()

    # Сохранение финальной модели и токенизатора
    save_path = os.path.join(output_dir, exp_name)
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)

    return model, tokenizer, trainer

def evaluate_model(
    model,
    tokenizer,
    test_df: pd.DataFrame,
    maxlen: int = 128,
    model_name_for_plot: str = "model",
    top_k_errors: int = 5,
):
    """
    Проводит оценку модели на тестовой выборке и выводит статистику:
    - Confusion matrix (matplotlib)
    - Accuracy, Precision, Recall, F1
    - Топ-K ошибок
    """
    # Подготовка данных
    test_dataset = Dataset.from_pandas(test_df[["prompt", "class"]].rename(columns={"prompt": "text", "class": "label"}))

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=maxlen,
            padding=False,
        )

    test_dataset = test_dataset.map(tokenize_fn, batched=True)
    test_dataset = test_dataset.remove_columns(["text"])

    # Предсказания
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    # Использование DataLoader для батчевой обработки
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Преобразование Dataset в формат, совместимый с DataLoader
    dataloader = DataLoader(
        [dict(row) for row in test_dataset],
        batch_size=32,
        collate_fn=collator,
    )

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy() if "labels" in batch else None

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(logits.cpu().numpy(), axis=-1)

            all_preds.extend(preds)
            all_probs.extend(probs)
            if labels is not None:
                all_labels.extend(labels)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Метрики
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", pos_label=1, zero_division=0
    )

    print(f"Результаты эксперимента: {model_name_for_plot}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print()

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name_for_plot}")
    plt.tight_layout()
    plt.show()
    print()

    # Топ-K ошибок
    error_indices = np.where(all_preds != all_labels)[0]
    # Сортировка по уверенности в неправильном классе (по убыванию)
    # Уверенность = вероятность предсказанного класса
    error_confidences = all_probs[error_indices, all_preds[error_indices]]
    sorted_error_indices = error_indices[np.argsort(-error_confidences)]

    print(f"Топ-{top_k_errors} ошибок (сортировка по уверенности модели в неверном ответе):")
    for i, idx in enumerate(sorted_error_indices[:top_k_errors], 1):
        text = test_df.iloc[idx]["prompt"]
        true_label = all_labels[idx]
        pred_label = all_preds[idx]
        confidence = all_probs[idx, pred_label]
        print(f"{i}. Истина: {true_label}, Предсказано: {pred_label} (уверенность: {confidence:.4f})")
        print(f"   Текст: {text[:200]}{'...' if len(text) > 200 else ''}")
        print()

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "predictions": all_preds,
        "labels": all_labels,
    }

def run_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    experiments: dict = None,
    model_name: str = "cointegrated/rubert-tiny2",
    output_dir: str = "models",
    seed: int = 42,
):
    """
    Запускает серию экспериментов, сохраняет модели и выводит статистику.

    Args:
        train_df, val_df, test_df: DataFrame'ы с колонками 'prompt' и 'class'.
        experiments: Словарь с конфигурациями экспериментов.
        model_name: Имя базовой модели на Hugging Face.
        output_dir: Папка для сохранения моделей.
        seed: Random seed.
    """
    # Конфигурации по умолчанию
    if experiments is None:
        experiments = {
            "baseline_tiny": dict(kind="ft", lr=1e-4, epochs=2, bs=64, maxlen=128, freeze_body=True, frac=1.0),
            "full_ft": dict(kind="ft", lr=5e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=1.0),
            "full_ft_lr3e5": dict(kind="ft", lr=3e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=1.0),
            "full_ft_len256": dict(kind="ft", lr=5e-5, epochs=3, bs=128, maxlen=256, freeze_body=False, frac=1.0),
            "full_ft_small": dict(kind="ft", lr=5e-5, epochs=3, bs=64, maxlen=128, freeze_body=False, frac=0.2),
        }

    os.makedirs(output_dir, exist_ok=True)

    results = {}

    for exp_name, params in experiments.items():
        print(f"# Запуск эксперимента: {exp_name}")
        print(f"# Параметры: {params}")

        # Обучение модели
        model, tokenizer, trainer = train_model(
            train_df=train_df,
            val_df=val_df,
            params=params,
            model_name=model_name,
            output_dir=output_dir,
            seed=seed,
        )

        # Оценка на тесте
        eval_results = evaluate_model(
            model=model,
            tokenizer=tokenizer,
            test_df=test_df,
            maxlen=params.get("maxlen", 128),
            model_name_for_plot=exp_name,
        )

        # Сохранение результатов
        results[exp_name] = {
            "params": params,
            "metrics": {
                "accuracy": eval_results["accuracy"],
                "precision": eval_results["precision"],
                "recall": eval_results["recall"],
                "f1": eval_results["f1"],
            },
            "model_path": os.path.join(output_dir, exp_name),
        }

        # Освобождение памяти
        del model, trainer
        torch.cuda.empty_cache()

    # Сводная таблица результатов
    print("Сводная таблица результатов")
    summary_df = pd.DataFrame(
        [
            {
                "Experiment": name,
                "Accuracy": res["metrics"]["accuracy"],
                "Precision": res["metrics"]["precision"],
                "Recall": res["metrics"]["recall"],
                "F1": res["metrics"]["f1"],
            }
            for name, res in results.items()
        ]
    )
    print(summary_df.to_string(index=False))

    return results