"""
Демонстрация прямого вызова MCP-инструмента chroma_query_documents.

Показывает:
  - конфигурацию MCP-сервера
  - вызов инструмента поиска через MultiServerMCPClient
  - структуру ответа: document_id, chunk_id, source, score

Запуск:
    python search_demo.py
    python search_demo.py "текст запроса" 5
"""

import sys
import io
import asyncio
import json
from dotenv import load_dotenv
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()

from langchain_mcp_adapters.client import MultiServerMCPClient

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "gk_rf")
CHROMA_DATA_DIR = os.getenv("CHROMA_DATA_DIR", "./chroma_db")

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


def format_results(raw_result: str, query: str, top_k: int) -> None:
    """Парсит и красиво выводит результаты поиска."""
    print(f"\nQuery: {query}")
    print(f"Top-k: {top_k}")
    print("-" * 60)

    try:
        data = json.loads(raw_result)
    except Exception:
        # Если результат уже строка
        print(raw_result)
        return

    ids = data.get("ids", [[]])[0]
    docs = data.get("documents", [[]])[0]
    metas = data.get("metadatas", [[]])[0]
    distances = data.get("distances", [[]])[0]

    if not ids:
        print("Результаты не найдены.")
        return

    for i, (chunk_id, doc, meta, dist) in enumerate(zip(ids, docs, metas, distances)):
        score = round(1 - dist, 4)
        print(f"\n[{i+1}]")
        print(f"  document_id = {meta.get('document_id', 'N/A')}")
        print(f"  chunk_id    = {meta.get('chunk_id', chunk_id)}")
        print(f"  source      = {meta.get('source', 'N/A')}")
        print(f"  article     = Статья {meta.get('article_num', '?')} — {meta.get('article_title', '')}")
        print(f"  part/ch     = {meta.get('part', '')} / {meta.get('chapter', '')}")
        print(f"  score       = {score}")
        print(f"  text        = {doc[:250]}...")


async def search(query: str, top_k: int = 3) -> None:
    print(f"\n[MCP] Запуск chroma-mcp сервера (transport=stdio)...")

    async with MultiServerMCPClient(MCP_CONFIG) as client:
        tools = client.get_tools()

        # Найдём инструмент поиска
        query_tool = next(
            (t for t in tools if "query" in t.name.lower()),
            None,
        )
        if query_tool is None:
            print("Инструмент chroma_query_documents не найден!")
            print("Доступные инструменты:", [t.name for t in tools])
            return

        print(f"[MCP] Вызов инструмента: {query_tool.name}")
        print(f"[MCP] Параметры: collection_name={COLLECTION_NAME}, n_results={top_k}")

        result = await query_tool.ainvoke({
            "collection_name": COLLECTION_NAME,
            "query_texts": [query],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        })

        format_results(result, query, top_k)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Что такое юридическое лицо?"
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    asyncio.run(search(query, top_k))
