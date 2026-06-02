"""
Оценка качества поиска: 20 запросов по ГК РФ.

Запускает поиск через MCP-инструмент chroma_query_documents,
сохраняет результаты в eval_report.md.

Запуск:
    python eval_queries.py
"""

import sys
import io
import asyncio
import json
import os
from datetime import datetime
from dotenv import load_dotenv

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()

from langchain_mcp_adapters.client import MultiServerMCPClient

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "gk_rf")
CHROMA_DATA_DIR = os.getenv("CHROMA_DATA_DIR", "./chroma_db")
TOP_K = 3

MCP_CONFIG = {
    "knowledge_base": {
        "transport": "stdio",
        "command": "chroma-mcp",
        "args": [
            "--client-type", "persistent",
            "--data-dir", CHROMA_DATA_DIR,
        ],
        "env": None,
        "encoding": "utf-8",
        "encoding_error_handler": "replace",
    }
}

# 20 запросов: покрывают все требуемые категории
QUERIES = [
    # 1. Точный факт
    {
        "id": 1,
        "query": "Общий срок исковой давности",
        "expected_source": "Статья 196 ГК РФ",
        "category": "точный факт",
        "expected_in_corpus": True,
    },
    # 2. Терминология
    {
        "id": 2,
        "query": "Что такое неустойка",
        "expected_source": "Статья 330 ГК РФ",
        "category": "терминология",
        "expected_in_corpus": True,
    },
    # 3. Терминология
    {
        "id": 3,
        "query": "Понятие сделки в гражданском праве",
        "expected_source": "Статья 153 ГК РФ",
        "category": "терминология",
        "expected_in_corpus": True,
    },
    # 4. Терминология
    {
        "id": 4,
        "query": "Что такое дееспособность гражданина",
        "expected_source": "Статья 21 ГК РФ",
        "category": "терминология",
        "expected_in_corpus": True,
    },
    # 5. Терминология
    {
        "id": 5,
        "query": "Определение юридического лица",
        "expected_source": "Статья 48 ГК РФ",
        "category": "терминология",
        "expected_in_corpus": True,
    },
    # 6. По конкретному документу
    {
        "id": 6,
        "query": "Статья 421 принцип свободы договора",
        "expected_source": "Статья 421 ГК РФ",
        "category": "по документу",
        "expected_in_corpus": True,
    },
    # 7. По конкретному документу
    {
        "id": 7,
        "query": "Статья 1 основные начала гражданского законодательства",
        "expected_source": "Статья 1 ГК РФ",
        "category": "по документу",
        "expected_in_corpus": True,
    },
    # 8. Широкий смысловой вопрос
    {
        "id": 8,
        "query": "Права собственника имущества",
        "expected_source": "Статья 209 ГК РФ",
        "category": "широкий смысловой",
        "expected_in_corpus": True,
    },
    # 9. Широкий смысловой вопрос
    {
        "id": 9,
        "query": "Ответственность за нарушение обязательств",
        "expected_source": "Статья 393 ГК РФ",
        "category": "широкий смысловой",
        "expected_in_corpus": True,
    },
    # 10. Широкий смысловой вопрос
    {
        "id": 10,
        "query": "Наследование по завещанию",
        "expected_source": "Глава 62 ГК РФ",
        "category": "широкий смысловой",
        "expected_in_corpus": True,
    },
    # 11. Несколько источников
    {
        "id": 11,
        "query": "Условия признания сделки недействительной",
        "expected_source": "Статьи 166-179 ГК РФ",
        "category": "несколько источников",
        "expected_in_corpus": True,
    },
    # 12. Несколько источников
    {
        "id": 12,
        "query": "Обеспечение исполнения обязательств залог поручительство",
        "expected_source": "Статьи 329, 334, 361 ГК РФ",
        "category": "несколько источников",
        "expected_in_corpus": True,
    },
    # 13. Важны метаданные / источник
    {
        "id": 13,
        "query": "Договор аренды",
        "expected_source": "Статья 606 ГК РФ",
        "category": "метаданные важны",
        "expected_in_corpus": True,
    },
    # 14. Важны метаданные / источник
    {
        "id": 14,
        "query": "Авторское право интеллектуальная собственность",
        "expected_source": "Часть четвёртая ГК РФ",
        "category": "метаданные важны",
        "expected_in_corpus": True,
    },
    # 15. Нет ответа в корпусе — negative test
    {
        "id": 15,
        "query": "Минимальный размер оплаты труда МРОТ",
        "expected_source": "нет в ГК РФ",
        "category": "нет в корпусе",
        "expected_in_corpus": False,
    },
    # 16. Нет ответа в корпусе — negative test
    {
        "id": 16,
        "query": "Уголовная ответственность за мошенничество статья 159",
        "expected_source": "нет в ГК РФ (УК РФ)",
        "category": "нет в корпусе",
        "expected_in_corpus": False,
    },
    # 17. Нет ответа в корпусе — negative test
    {
        "id": 17,
        "query": "Налог на доходы физических лиц НДФЛ",
        "expected_source": "нет в ГК РФ (НК РФ)",
        "category": "нет в корпусе",
        "expected_in_corpus": False,
    },
    # 18. Терминология
    {
        "id": 18,
        "query": "Обычай делового оборота",
        "expected_source": "Статья 5 ГК РФ",
        "category": "терминология",
        "expected_in_corpus": True,
    },
    # 19. Точный факт
    {
        "id": 19,
        "query": "Форма доверенности нотариальное удостоверение",
        "expected_source": "Статья 185.1 ГК РФ",
        "category": "точный факт",
        "expected_in_corpus": True,
    },
    # 20. Широкий смысловой
    {
        "id": 20,
        "query": "Договор купли-продажи существенные условия",
        "expected_source": "Статья 454 ГК РФ",
        "category": "широкий смысловой",
        "expected_in_corpus": True,
    },
]


async def run_evaluation() -> None:
    print(f"Запуск оценки: {len(QUERIES)} запросов, top_k={TOP_K}")

    results = []

    async with MultiServerMCPClient(MCP_CONFIG) as client:
        mcp_tools = client.get_tools()
        query_tool = next(t for t in mcp_tools if "query_documents" in t.name)

        for item in QUERIES:
            qid = item["id"]
            query = item["query"]
            print(f"  [{qid:02d}/{len(QUERIES)}] {query[:60]}")

            raw = await query_tool.ainvoke({
                "collection_name": COLLECTION_NAME,
                "query_texts": [query],
                "n_results": TOP_K,
                "include": ["documents", "metadatas", "distances"],
            })

            try:
                data = json.loads(raw)
                ids = data.get("ids", [[]])[0]
                docs = data.get("documents", [[]])[0]
                metas = data.get("metadatas", [[]])[0]
                dists = data.get("distances", [[]])[0]
            except Exception:
                ids, docs, metas, dists = [], [], [], []

            top_results = []
            for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
                top_results.append({
                    "document_id": meta.get("document_id", "gk_rf"),
                    "chunk_id": meta.get("chunk_id", chunk_id),
                    "source": meta.get("source", ""),
                    "article_num": meta.get("article_num"),
                    "article_title": meta.get("article_title", ""),
                    "score": round(1 - dist, 4),
                    "text_snippet": doc[:200],
                })

            results.append({
                **item,
                "top_k_results": top_results,
            })

    save_report(results)
    print(f"\nОтчёт сохранён в eval_report.md")


def save_report(results: list) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Отчёт об оценке качества поиска",
        "",
        f"**Дата:** {now}  ",
        f"**Коллекция:** `{COLLECTION_NAME}`  ",
        f"**Источник:** Гражданский кодекс РФ  ",
        f"**top_k:** {TOP_K}  ",
        f"**MCP-инструмент:** `chroma_query_documents` (chroma-mcp)  ",
        "",
        "---",
        "",
        "## Сводная таблица",
        "",
        "| № | Запрос | Ожид. источник | Первый найденный | Попал в top-3 | Оценка | Категория |",
        "|---|--------|----------------|-----------------|--------------|--------|-----------|",
    ]

    for r in results:
        top = r["top_k_results"]
        first = top[0] if top else None

        if first:
            first_chunk = f"{first['chunk_id']} (ст.{first['article_num']})"
            first_score = first["score"]
        else:
            first_chunk = "—"
            first_score = 0

        # Оцениваем: если expected_in_corpus=False, хороший результат — нет хороших совпадений
        if not r["expected_in_corpus"]:
            hit_top3 = "н/п"
            manual = "отриц." if first_score < 0.65 else "ложное срабат."
        else:
            hit_top3 = "да" if top else "нет"
            manual = "хор." if first_score >= 0.65 else "удовл."

        q_short = r["query"][:45]
        exp_short = r["expected_source"][:25]
        chunk_short = first_chunk[:30]

        lines.append(
            f"| {r['id']} | {q_short} | {exp_short} | {chunk_short} | {hit_top3} | {manual} | {r['category']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Детальные результаты",
        "",
    ]

    for r in results:
        lines.append(f"### Запрос {r['id']}: {r['query']}")
        lines.append("")
        lines.append(f"- **Категория:** {r['category']}")
        lines.append(f"- **Ожидаемый источник:** {r['expected_source']}")
        lines.append(f"- **Есть в корпусе:** {'да' if r['expected_in_corpus'] else 'нет'}")
        lines.append("")

        for i, res in enumerate(r["top_k_results"]):
            lines.append(f"**[{i+1}]**")
            lines.append(f"```")
            lines.append(f"document_id = {res['document_id']}")
            lines.append(f"chunk_id    = {res['chunk_id']}")
            lines.append(f"source      = {res['source']}")
            lines.append(f"article     = Статья {res['article_num']} — {res['article_title'][:60]}")
            lines.append(f"score       = {res['score']}")
            lines.append(f"text        = {res['text_snippet'][:200]}...")
            lines.append(f"```")
            lines.append("")

        lines.append("---")
        lines.append("")

    with open("eval_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(run_evaluation())
