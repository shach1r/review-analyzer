"""
Тонкий клиент к OpenAI-совместимому Chat Completions API + офлайн-эвристика.

Работает с любым провайдером, поддерживающим OpenAI-формат
(/v1/chat/completions): OpenAI, локальные модели, прокси-API и т.д.
Настройки берутся из переменных окружения (см. .env.example):

    LLM_API_KEY   — ключ API
    LLM_BASE_URL  — базовый URL (по умолчанию https://api.openai.com/v1)
    LLM_MODEL     — модель (по умолчанию gpt-4o-mini)

Если ключа нет — используйте офлайн-режим (analyze_offline), он не требует сети.
"""
from __future__ import annotations

import json
import os
import re

import requests

API_KEY = os.getenv("LLM_API_KEY", "")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "Ты аналитик клиентских отзывов. Для каждого отзыва верни строго JSON без пояснений: "
    '{"sentiment": "положительный|нейтральный|отрицательный", '
    '"category": "одно слово — тема отзыва (доставка, качество, цена, поддержка, ассортимент и т.п.)", '
    '"summary": "краткая суть в 3-7 словах"}'
)


class LLMError(RuntimeError):
    pass


def analyze_llm(text: str, timeout: int = 30) -> dict:
    """Анализ одного отзыва через LLM. Возвращает dict с ключами sentiment/category/summary."""
    if not API_KEY:
        raise LLMError("LLM_API_KEY не задан. Используйте офлайн-режим (--offline).")

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    resp = requests.post(f"{BASE_URL}/chat/completions", json=payload,
                         headers=headers, timeout=timeout)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # на случай, если модель вернула JSON внутри текста
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise LLMError(f"Не удалось разобрать ответ модели: {content[:200]}")


# --------- Офлайн-режим (без API): простая эвристика ---------

POSITIVE = {"отлично", "супер", "класс", "прекрасно", "доволен", "довольна", "рекомендую",
            "быстро", "качествен", "спасибо", "топ", "вежлив", "удобно", "понравилось", "хорош"}
NEGATIVE = {"ужас", "плохо", "кошмар", "разочарован", "медленно", "брак", "сломан", "грубо",
            "обман", "не работает", "верните", "долго", "хамство", "отвратительно", "не советую"}
CATEGORY_KEYWORDS = {
    "доставка": ["доставк", "курьер", "привез", "посылк", "срок"],
    "качество": ["качеств", "брак", "сломан", "материал", "работает"],
    "цена": ["цена", "дорого", "дёшево", "дешево", "стоимост", "деньг"],
    "поддержка": ["поддержк", "оператор", "менеджер", "вежлив", "груб", "хамств", "ответил"],
    "ассортимент": ["ассортимент", "выбор", "товар", "наличие", "размер"],
}


def analyze_offline(text: str) -> dict:
    low = text.lower()
    pos = sum(1 for w in POSITIVE if w in low)
    neg = sum(1 for w in NEGATIVE if w in low)
    if pos > neg:
        sentiment = "положительный"
    elif neg > pos:
        sentiment = "отрицательный"
    else:
        sentiment = "нейтральный"

    category = "общее"
    best = 0
    for cat, kws in CATEGORY_KEYWORDS.items():
        hits = sum(1 for k in kws if k in low)
        if hits > best:
            best, category = hits, cat

    words = re.sub(r"\s+", " ", text.strip()).split(" ")
    summary = " ".join(words[:6]) + ("…" if len(words) > 6 else "")
    return {"sentiment": sentiment, "category": category, "summary": summary}
