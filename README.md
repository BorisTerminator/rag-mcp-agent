# ДЗ 5: RAG + MCP-агент — Гражданский кодекс РФ

**Курс:** Промышленная разработка ИИ-агентов  
**Тема:** RAG и протоколы взаимодействия ИИ-агентов

## Что реализовано

Полный RAG-пайплайн с доступом через MCP-интерфейс:

```
garant_grajdansky_kodeks_rf.pdf (633 стр.)
    ↓  ingest.py  — разбивка по статьям, индексация
    ↓
ChromaDB ./chroma_db/  (collection: gk_rf, 2543 чанка)
    ↑
chroma-mcp  (community MCP-сервер, transport=stdio)
    Инструмент: chroma_query_documents(query, n_results)
    ↑
LangGraph ReAct-агент + GigaChat-2
    ↓
Ответ с document_id, chunk_id, source и оценкой релевантности
```

## Стек

| Компонент | Версия/название |
|-----------|----------------|
| Векторное хранилище | ChromaDB (local persistent) |
| Embeddings | all-MiniLM-L6-v2 (встроенный ChromaDB) |
| MCP-сервер | `chroma-mcp` (community) |
| Агент | LangGraph `create_react_agent` |
| LLM | GigaChat-2 (Сбер) |
| MCP-адаптер | `langchain-mcp-adapters` |

## Структура проекта

```
Дз5/
├── garant_grajdansky_kodeks_rf.pdf  # корпус (ГК РФ, 633 стр.)
├── ingest.py          # PDF → чанки → ChromaDB
├── agent_demo.py      # LangGraph-агент с GigaChat через MCP
├── search_demo.py     # прямой вызов MCP-инструмента
├── eval_queries.py    # прогон 20 запросов
├── eval_report.md     # результаты оценки (создаётся при запуске)
├── mcp_config.json    # конфигурация MCP-сервера
├── index_stats.json   # статистика индекса (создаётся при ingest)
├── chroma_db/         # локальная БД (создаётся при ingest)
├── .env               # секреты (не в репозитории)
├── .env.example       # шаблон переменных окружения
└── requirements.txt
```

## Установка зависимостей

```bash
pip install -r requirements.txt
```

## Переменные окружения

Скопируйте `.env.example` в `.env` и заполните:

```bash
cp .env.example .env
```

Содержимое `.env`:
```
GIGACHAT_CREDENTIALS=<base64-encoded client_id:client_secret>
GIGACHAT_MODEL=GigaChat-2
CHROMA_DATA_DIR=./chroma_db
COLLECTION_NAME=gk_rf
```

## Шаг 1: Подготовка корпуса и индексация

```bash
python ingest.py
```

Что происходит:
1. PyMuPDF извлекает текст из PDF (2.2 млн символов)
2. Текст разбивается по границам `Статья N.` (1736 статей)
3. Длинные статьи делятся на чанки (max 1500 символов, overlap 200)
4. Итого: **2543 чанка** с метаданными
5. ChromaDB (all-MiniLM-L6-v2) создаёт эмбеддинги и сохраняет локально

Метаданные каждого чанка:
```json
{
  "document_id": "gk_rf",
  "chunk_id": "gk_rf_00042",
  "source": "garant_grajdansky_kodeks_rf.pdf",
  "article_num": 21,
  "article_title": "Дееспособность гражданина",
  "part": "Часть первая",
  "section": "Раздел I",
  "chapter": "Глава 3"
}
```

## Шаг 2: MCP-сервер

### Конфигурация (`mcp_config.json`)

```json
{
  "mcpServers": {
    "knowledge_base": {
      "command": "chroma-mcp",
      "args": ["--client-type", "persistent", "--data-dir", "./chroma_db"],
      "transport": "stdio"
    }
  }
}
```

### Запуск сервера вручную

```bash
chroma-mcp --client-type persistent --data-dir ./chroma_db
```

### Используемый MCP-инструмент

**`chroma_query_documents`** — поиск документов по семантическому сходству.

Параметры:
- `collection_name` — имя коллекции (`gk_rf`)
- `query_texts` — список поисковых запросов
- `n_results` — количество результатов

Возвращает:
```json
{
  "ids": [["gk_rf_00330"]],
  "documents": [["Статья 330. Понятие неустойки..."]],
  "metadatas": [[{"document_id": "gk_rf", "chunk_id": "gk_rf_00330", ...}]],
  "distances": [[0.18]]
}
```

### Ручной вызов через Python (пример журнала)

```
[MCP] Запуск chroma-mcp сервера (transport=stdio)...
[MCP] Вызов инструмента: chroma_query_documents
[MCP] Параметры: collection_name=gk_rf, n_results=3

Query: Что такое юридическое лицо?
Top-k: 3

[1]
  document_id = gk_rf
  chunk_id    = gk_rf_00086
  source      = garant_grajdansky_kodeks_rf.pdf
  article     = Статья 48 — Понятие юридического лица
  score       = 0.7164
```

## Шаг 3: Демонстрационный поиск через MCP

```bash
python search_demo.py "Что такое неустойка?" 3
python search_demo.py "Срок исковой давности" 5
```

## Шаг 4: Демонстрация агента

```bash
python agent_demo.py
python agent_demo.py "Что такое поручительство?"
```

Агент (LangGraph ReAct + GigaChat-2):
1. Получает запрос пользователя
2. Решает вызвать инструмент `search_gk_rf`
3. Инструмент внутри вызывает MCP `chroma_query_documents`
4. Получает top-k фрагментов с `document_id`, `chunk_id`, `source`, `score`
5. GigaChat генерирует ответ на русском языке с указанием статей

## Шаг 5: Оценка на 20 запросах

```bash
python eval_queries.py
```

Результат — файл `eval_report.md` со сводной таблицей и детальными ответами.

Категории запросов:
- Точный факт (например, «срок исковой давности»)
- Терминология (например, «что такое неустойка»)
- По конкретному документу (например, «Статья 421»)
- Широкий смысловой вопрос
- Нет ответа в корпусе — negative test (МРОТ, НДФЛ, уголовная ответственность)
- Несколько источников
- Важны метаданные

## Примечания по качеству поиска

Используется англоязычная модель `all-MiniLM-L6-v2`. Для русского текста она работает
приемлемо (cross-lingual transfer), но иногда возвращает неточные результаты.
Для продакшена рекомендуется `paraphrase-multilingual-MiniLM-L12-v2` или аналог.

Negative-тесты (#15–17) показали: модель иногда находит в ГК РФ статьи о смежных темах
(гражданско-правовая ответственность ≠ уголовная), что является ложным срабатыванием.
