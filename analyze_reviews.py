"""
ИИ-анализ клиентских отзывов: тональность + категория + краткая суть -> Excel со сводкой.

Берёт CSV с отзывами, прогоняет каждый через LLM (OpenAI-совместимый API)
или офлайн-эвристику, и сохраняет результат в Excel с двумя листами:
«Отзывы» (детально по каждому) и «Сводка» (распределение по тональности и категориям).

Типовая фриланс-задача: «проанализируйте отзывы / тональность / сгруппируйте обращения».

Запуск:
    python analyze_reviews.py --offline                 # без API (эвристика)
    python analyze_reviews.py                            # через LLM (нужен LLM_API_KEY)
    python analyze_reviews.py --input reviews.csv --col text --out result.xlsx

Перед запуском с LLM задайте переменные окружения (см. .env.example):
    export LLM_API_KEY=sk-...   (Windows: set LLM_API_KEY=sk-...)
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

import llm


def analyze(df: pd.DataFrame, text_col: str, offline: bool) -> pd.DataFrame:
    results = []
    n = len(df)
    for i, text in enumerate(df[text_col].astype(str), start=1):
        text = text.strip()
        if not text:
            results.append({"sentiment": "", "category": "", "summary": ""})
            continue
        try:
            res = llm.analyze_offline(text) if offline else llm.analyze_llm(text)
        except Exception as e:  # сеть/лимиты/парсинг — не валим весь прогон
            print(f"  ! строка {i}: ошибка анализа ({e}); помечаю как 'ошибка'")
            res = {"sentiment": "ошибка", "category": "", "summary": ""}
        results.append(res)
        print(f"  [{i}/{n}] {res.get('sentiment','?'):<14} | {res.get('category','')}")
        if not offline:
            time.sleep(0.3)  # бережём лимиты API

    out = df.copy()
    out["Тональность"] = [r.get("sentiment", "") for r in results]
    out["Категория"] = [r.get("category", "") for r in results]
    out["Суть"] = [r.get("summary", "") for r in results]
    return out


def build_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    by_sent = (df["Тональность"].value_counts()
               .rename_axis("Тональность").reset_index(name="Количество"))
    by_cat = (df["Категория"].replace("", pd.NA).dropna().value_counts()
              .rename_axis("Категория").reset_index(name="Количество"))
    return {"по тональности": by_sent, "по категориям": by_cat}


def export_excel(df: pd.DataFrame, summary: dict[str, pd.DataFrame], path: str) -> None:
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Отзывы")

        row = 0
        for title, table in summary.items():
            sheet = "Сводка"
            header = pd.DataFrame({f"Сводка {title}": []})
            header.to_excel(writer, index=False, sheet_name=sheet, startrow=row)
            table.to_excel(writer, index=False, sheet_name=sheet, startrow=row + 1)
            row += len(table) + 4

        wb = writer.book
        fill = PatternFill("solid", fgColor="2F5597")
        font = Font(bold=True, color="FFFFFF")
        ws = wb["Отзывы"]
        for cell in ws[1]:
            cell.fill = fill
            cell.font = font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for i, column in enumerate(ws.columns, start=1):
            width = max((len(str(c.value)) for c in column if c.value is not None), default=10)
            ws.column_dimensions[get_column_letter(i)].width = min(width + 2, 70)

    print(f"\nГотово -> {path} ({len(df)} отзывов)")


def main() -> int:
    ap = argparse.ArgumentParser(description="ИИ-анализ отзывов -> Excel")
    ap.add_argument("--input", default="reviews.csv", help="CSV с отзывами")
    ap.add_argument("--col", default="text", help="название колонки с текстом отзыва")
    ap.add_argument("--out", default="analyzed.xlsx", help="выходной Excel")
    ap.add_argument("--offline", action="store_true", help="без API, на эвристике")
    args = ap.parse_args()

    try:
        df = pd.read_csv(args.input)
    except FileNotFoundError:
        print(f"Ошибка: не найден файл {args.input}")
        return 1
    if args.col not in df.columns:
        print(f"Ошибка: нет колонки '{args.col}'. Доступные: {list(df.columns)}")
        return 1

    mode = "офлайн-эвристика" if args.offline else f"LLM ({llm.MODEL})"
    print(f"Анализ {len(df)} отзывов, режим: {mode}")
    analyzed = analyze(df, args.col, args.offline)
    export_excel(analyzed, build_summary(analyzed), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
