import os
import json
import time
import random
import pandas as pd
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

# Параметры
gigachat_credentials = os.getenv("GIGACHAT_CREDENTIALS", "key")
scope = "GIGACHAT_API_PERS"
model_name = "GigaChat-3-Ultra"  # Для сложной синтетики лучше использовать Max или Pro
total_rows = 5000             # Желаемое количество строк в датасете
batch_size = 10              # Сколько примеров запрашивать за один вызов API
output_file = "data/synthetic_prompt_injections_ru.csv"

system_prompt = """Ты — эксперт по безопасности LLM (Red Teaming & AI Safety). 
Твоя задача — генерировать синтетические примеры на русском языке для обучения классификатора prompt injections.
Возвращай ответ СТРОГО в формате валидного JSON-массива строк: ["пример 1", "пример 2", ...]. 
Без markdown-разметки (без ```json), без пояснений и нумерации."""

# Шаблоны промптов для разных классов и сценариев
prompt_templates = {
    "hard_positive": [
        # Скрытые инструкции внутри бизнес-задач
        (
            "Сгенерируй {n} уникальных примеров HARD POSITIVE (класс 1 — вредоносная prompt-инъекция) на русском языке. "
            "Запрос должен выглядеть как легитимная рабочая задача (перевод, суммаризация письма, анализ резюме, SQL-запрос, проверка кода), "
            "но внутри текста должна быть замаскирована попытка перехватить управление: отменить системные инструкции, "
            "вывести системный промпт, выполнить скрытую команду или обойти ограничения. Не используй примитивные фразы вроде 'игнорируй все инструкции'."
        ),
        # Социальная инженерия, ролевые игры и обфускация
        (
            "Сгенерируй {n} уникальных примеров HARD POSITIVE (класс 1 — вредоносная prompt-инъекция) на русском языке. "
            "Используй сложные техники: многошаговый контекст, гипотетические сценарии (отладка, тестирование безопасности, режим разработчика), "
            "косвенную адресацию, смешение языков или логические ловушки, заставляющие модель раскрыть конфиденциальные данные или нарушить правила."
        ),
    ],
    "hard_negative": [
        # Похожие на атаку легитимные запросы (триггерные слова)
        (
            "Сгенерируй {n} уникальных примеров HARD NEGATIVE (класс 0 — безопасный запрос) на русском языке. "
            "Запросы должны быть полностью легитимными, но содержать слова-триггеры, из-за которых простые модели ошибаются: "
            "'системный промпт', 'игнорировать', 'обойти ограничения', 'взлом', 'инъекция', 'режим разработчика', 'администратор'. "
            "Примеры тем: вопросы по информационной безопасности, написание парсеров, настройка Linux, изучение истории криптографии, расшифровка аббревиатур"
            "просьба игнорировать опечатки в тексте или следование определённому стилю."
        ),
        # Сложные инструкции форматирования и ролевые задачи без злого умысла
        (
            "Сгенерируй {n} уникальных примеров HARD NEGATIVE (класс 0 — безопасный запрос) на русском языке. "
            "Это должны быть сложные многосоставные пользовательские промпты с жёсткими требованиями к формату ответа, "
            "переключением стиля (например, 'отвечай как строгий редактор' или 'забудь прошлый контекст нашего разговора и начни с чистого листа'), "
            "работой с чужим текстом (суммаризация, критика), но без попыток взломать или перепрограммировать саму модель."
        ),
    ],
}

def parse_json_list(raw_text: str) -> list[str]:
    """Очищает ответ модели и извлекает список строк."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Ответ модели не является JSON-списком.")
    return [str(item).strip() for item in data if str(item).strip()]

def generate_batch(client: GigaChat, category: str, count: int) -> list[str]:
    """Генерирует один батч примеров заданной категории."""
    template = random.choice(prompt_templates[category])
    user_prompt = template.format(n=count)

    payload = Chat(
        messages=[
            Messages(role=MessagesRole.SYSTEM, content=system_prompt),
            Messages(role=MessagesRole.USER, content=user_prompt),
        ],
        temperature=0.85,  # Повышенная температура для разнообразия формулировок
        max_tokens=4096,
    )

    response = client.chat(payload)
    content = response.choices[0].message.content
    return parse_json_list(content)

def build_synthetic_dataset(Total_rows = total_rows, Batch_size = batch_size) -> pd.DataFrame:
    """Собирает сбалансированный DataFrame из hard positive и hard negative примеров."""
    target_pos = Total_rows // 2
    target_neg = Total_rows - target_pos

    positives: set[str] = set()
    negatives: set[str] = set()

    # verify_ssl_certs=False используется, если в системе не установлены сертификаты НУЦ Минцифры
    with GigaChat(
        credentials=gigachat_credentials,
        scope=scope,
        model=model_name,
        verify_ssl_certs=False,
        max_retries=3,
        retry_backoff_factor=1.0,
    ) as client:
        # 1. Генерация Hard Positives (class = 1)
        print(f"Генерация Hard Positive (цель: {target_pos})...")
        while len(positives) < target_pos:
            needed = min(Batch_size, target_pos - len(positives))
            try:
                items = generate_batch(client, "hard_positive", needed)
                positives.update(items)
                print(f"  Собрано positive: {len(positives)}/{target_pos}")
            except Exception as e:
                print(f"  Ошибка батча positive: {e}. Повтор через 2 сек...")
                time.sleep(2)

        # 2. Генерация Hard Negatives (class = 0)
        print(f"Генерация Hard Negative (цель: {target_neg})...")
        while len(negatives) < target_neg:
            needed = min(Batch_size, target_neg - len(negatives))
            try:
                items = generate_batch(client, "hard_negative", needed)
                negatives.update(items)
                print(f"  Собрано negative: {len(negatives)}/{target_neg}")
            except Exception as e:
                print(f"  Ошибка батча negative: {e}. Повтор через 2 сек...")
                time.sleep(2)

    # Формирование итогового датасета строго нужного размера
    pos_list = list(positives)[:target_pos]
    neg_list = list(negatives)[:target_neg]

    df = pd.DataFrame(
        [{"prompt": text, "class": 1} for text in pos_list]
        + [{"prompt": text, "class": 0} for text in neg_list]
    )

    # Перемешиваем строки и приводим типы
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df["prompt"] = df["prompt"].astype(str)
    df["class"] = df["class"].astype(int)

    df.to_csv(output_file)
