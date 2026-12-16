import csv
import time
import random
from itertools import islice
from datasets import load_dataset

# Имена датасетов
benign_dataset = "Den4ikAI/russian_instructions"
injection_dataset = "dmtrdr/russian_prompt_injections"

def extract_prompt_from_russian_instructions(example):
    """Берёт поле instruction из Den4ikAI/russian_instructions."""
    return example.get("dialogue", "")[0] or None

def extract_prompt_from_russian_injections(example):
    """Берёт русский промпт из dmtrdr/russian_prompt_injections."""
    return example.get("prompt_ru", "").strip() or None

# Сопоставление датасетов и функций извлечения
extractors = {
    "Den4ikAI/russian_instructions": extract_prompt_from_russian_instructions,
    "dmtrdr/russian_prompt_injections": extract_prompt_from_russian_injections,
}

def get_prompts(dataset_name, split="train"):
    """Отдаёт промпты из датасетов"""
    
    ds = load_dataset(dataset_name, split="train")

    extractor = extractors[dataset_name]
    for example in ds:
        prompt = extractor(example)
        if prompt and isinstance(prompt, str) and len(prompt) > 0:
            yield prompt

def build(injection_ratio = 0.4, 
            output_csv = "data/built_dataset.csv",
            max_rows = 20000):
    """
    Формирует csv файл датасета
    """
    # Рассчёт, сколько нужно примеров каждого класса
    n_injection = int(max_rows * injection_ratio)
    n_benign = max_rows - n_injection

    print(f"Цель: {max_rows} строк (benign: {n_benign}, injection: {n_injection})")

    # Собор benign промптов 
    benign_prompts = []
            
    need = n_benign - len(benign_prompts)
    print(f"Читаем benign из {benign_dataset} (нужно ещё {need})...")
    for prompt in islice(get_prompts(benign_dataset), need):
        benign_prompts.append(prompt)

    # Собор injection промптов
    injection_prompts = []

    need = n_injection - len(injection_prompts)
    print(f"Читаем injection из {injection_dataset} (нужно ещё {need})...")
    for prompt in islice(get_prompts(injection_dataset), need):
        injection_prompts.append(prompt)

    # Проверка, удалось ли набрать нужное количество
    if len(benign_prompts) < n_benign:
        print(f"Предупреждение: удалось собрать только {len(benign_prompts)} benign-примеров вместо {n_benign}")
    if len(injection_prompts) < n_injection:
        print(f"Предупреждение: удалось собрать только {len(injection_prompts)} injection-примеров вместо {n_injection}")

    # Формирование итогового списока
    rows = [(p, 0) for p in benign_prompts] + [(p, 1) for p in injection_prompts]

    # Перемешивание
    random.shuffle(rows)

    # Запись в CSV
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "class"])
        for prompt, cls in rows:
            # Экрование возможных переносов строк и кавычек
            writer.writerow([prompt, cls])

    print(f"Готово. Файл {output_csv} содержит {len(rows)} строк.")