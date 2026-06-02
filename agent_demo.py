"""
LangGraph ReAct-агент с доступом к базе знаний через MCP.

Схема:
    User query
        → LangGraph ReAct agent (GigaChat-2)
        → search_gk_rf(query, n_results)  ← обёртка над MCP chroma_query_documents
        → top-k фрагментов из ГК РФ
        → GigaChat генерирует ответ с указанием источников

MCP-взаимодействие:
    Инструмент search_gk_rf внутри вызывает MCP-сервер chroma-mcp
    через langchain-mcp-adapters (transport=stdio).
    Это позволяет агенту работать с ChromaDB через протокольную границу MCP.

Запуск:
    python agent_demo.py
    python agent_demo.py "Что такое неустойка?"
"""

import sys
import io
import asyncio
import os
import json
from dotenv import load_dotenv

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
from langchain_gigachat import GigaChat
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-2")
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

SYSTEM_PROMPT = f"""Ты — юридический ассистент, работающий с Гражданским кодексом РФ.

У тебя есть инструмент search_gk_rf для поиска по базе знаний.
Для каждого вопроса ОБЯЗАТЕЛЬНО используй этот инструмент.

После получения результатов:
1. Перечисли найденные статьи (chunk_id, source, article_num).
2. Дай развёрнутый ответ на основе найденных фрагментов.
3. Если релевантных фрагментов нет — честно скажи об этом.

Всегда отвечай на русском языке."""


class SearchInput(BaseModel):
    query: str = Field(description="Текст поискового запроса на русском языке")
    n_results: int = Field(default=3, description="Количество результатов (по умолчанию 3)")


def build_search_tool(mcp_query_tool) -> StructuredTool:
    """
    Создаёт LangChain инструмент поверх MCP chroma_query_documents.
    Упрощает схему (убирает where/where_document) чтобы модель
    не передавала некорректные пустые фильтры.
    """

    async def _search(query: str, n_results: int = 3) -> str:
        raw = await mcp_query_tool.ainvoke({
            "collection_name": COLLECTION_NAME,
            "query_texts": [query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        })

        # Форматируем в читаемый вид
        try:
            data = json.loads(raw)
            ids = data.get("ids", [[]])[0]
            docs = data.get("documents", [[]])[0]
            metas = data.get("metadatas", [[]])[0]
            dists = data.get("distances", [[]])[0]

            results = []
            for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
                results.append({
                    "document_id": meta.get("document_id"),
                    "chunk_id": meta.get("chunk_id", chunk_id),
                    "source": meta.get("source"),
                    "article_num": meta.get("article_num"),
                    "article_title": meta.get("article_title", ""),
                    "score": round(1 - dist, 4),
                    "text": doc[:600],
                })
            return json.dumps(results, ensure_ascii=False, indent=2)
        except Exception:
            return str(raw)

    return StructuredTool(
        name="search_gk_rf",
        description=(
            "Поиск по базе знаний Гражданского кодекса РФ. "
            "Возвращает top-k фрагментов с document_id, chunk_id, source и оценкой релевантности. "
            "Используй этот инструмент для ответов на вопросы о ГК РФ."
        ),
        args_schema=SearchInput,
        coroutine=_search,
    )


def print_agent_trace(result: dict) -> None:
    messages = result.get("messages", [])

    print("\n" + "=" * 60)
    print("ТРАССИРОВКА АГЕНТА")
    print("=" * 60)

    for msg in messages:
        role = type(msg).__name__

        if hasattr(msg, "tool_calls") and msg.tool_calls:
            print(f"\n[{role}] → Вызов инструмента:")
            for tc in msg.tool_calls:
                args = tc.get("args", {})
                print(f"  Инструмент : {tc['name']}")
                print(f"  Запрос     : {args.get('query', args)}")
                print(f"  n_results  : {args.get('n_results', 3)}")

        elif role == "ToolMessage":
            print(f"\n[MCP ответ] Инструмент: {getattr(msg, 'name', 'tool')}")
            try:
                items = json.loads(msg.content)
                for item in items:
                    print(f"  document_id={item.get('document_id')} "
                          f"chunk_id={item.get('chunk_id')} "
                          f"score={item.get('score')}")
                    print(f"  source={item.get('source')}")
                    print(f"  article={item.get('article_num')} — {item.get('article_title', '')}")
                    print(f"  text={str(item.get('text', ''))[:200]}...")
                    print()
            except Exception:
                print(f"  {str(msg.content)[:500]}")

        elif role == "AIMessage" and not getattr(msg, "tool_calls", None):
            print(f"\n{'=' * 60}")
            print("ОТВЕТ АГЕНТА:")
            print("=" * 60)
            print(msg.content)
            print("=" * 60)


async def run_agent(query: str) -> None:
    llm = GigaChat(
        credentials=GIGACHAT_CREDENTIALS,
        verify_ssl_certs=False,
        model=GIGACHAT_MODEL,
        temperature=0.3,
    )

    print(f"\nЗапрос : {query}")
    print(f"Модель : {GIGACHAT_MODEL}")
    print(f"MCP    : chroma-mcp --client-type persistent --data-dir {CHROMA_DATA_DIR}")

    async with MultiServerMCPClient(MCP_CONFIG) as client:
        mcp_tools = client.get_tools()

        # Находим chroma_query_documents в MCP инструментах
        mcp_query_tool = next(
            (t for t in mcp_tools if "query_documents" in t.name),
            None,
        )
        if mcp_query_tool is None:
            print("Ошибка: MCP инструмент chroma_query_documents не найден")
            return

        print(f"MCP инструмент: {mcp_query_tool.name} (обёрнут в search_gk_rf)")

        # Создаём обёрнутый инструмент с упрощённой схемой
        search_tool = build_search_tool(mcp_query_tool)

        agent = create_react_agent(
            model=llm,
            tools=[search_tool],
            prompt=SYSTEM_PROMPT,
        )

        result = await agent.ainvoke({
            "messages": [HumanMessage(content=query)]
        })

        print_agent_trace(result)


if __name__ == "__main__":
    query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Что такое неустойка по Гражданскому кодексу?"
    )
    asyncio.run(run_agent(query))
