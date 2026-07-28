#!/usr/bin/env python3
"""MCP-сервер поверх numpy-индекса (transport=stdio).

Использует чистый numpy вместо faiss — нет OpenMP/AVX конфликтов на Windows.

Запуск:
    python mcp_numpy_server.py [путь_к_индексу]

Инструмент: search_documents(query_embedding, n_results)
"""
import json
import sys
from pathlib import Path

import numpy as np
from mcp.server.fastmcp import FastMCP

INDEX_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./vector_db")

# Загружаем один раз при старте процесса
_emb_matrix: np.ndarray = np.load(str(INDEX_DIR / "embeddings.npy"))
with open(INDEX_DIR / "meta.json", encoding="utf-8") as _f:
    _meta = json.load(_f)
_documents: list = _meta["documents"]
_metadatas: list = _meta["metadatas"]
_ids: list = _meta["ids"]

mcp = FastMCP("numpy-search")


@mcp.tool()
def search_documents(query_embedding: list, n_results: int = 3) -> str:
    """
    Поиск по базе знаний с помощью готового эмбеддинга.

    Параметры:
      query_embedding: вектор запроса (list of float), вычисленный клиентом
      n_results: количество результатов (top-k)

    Возвращает JSON-массив, каждый элемент содержит:
      document_id, chunk_id, source, article_num, article_title, score, text
    """
    q = np.array(query_embedding, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-9)
    sims = _emb_matrix @ q                             # (N,) — cosine similarity
    top_idx = np.argsort(sims)[::-1][:n_results].tolist()

    results = []
    for idx in top_idx:
        meta = _metadatas[idx]
        results.append({
            "document_id":   meta.get("document_id"),
            "chunk_id":      meta.get("chunk_id", _ids[idx]),
            "source":        meta.get("source"),
            "article_num":   meta.get("article_num"),
            "article_title": meta.get("article_title", ""),
            "score":         round(float(sims[idx]), 4),
            "text":          _documents[idx][:600],
        })
    return json.dumps(results, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
