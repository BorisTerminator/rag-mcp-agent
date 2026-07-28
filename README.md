# rag-mcp-agent

A retrieval-augmented agent over the Russian Civil Code, where the knowledge base is not
imported as a library but reached over the **Model Context Protocol** — the retriever runs
as a separate MCP server that any MCP-speaking client can call.

## What this is

A 633-page legal PDF becomes a queryable tool. The pipeline parses the document along its
own structure rather than on a fixed character window, serves it through an MCP server,
and puts a LangGraph ReAct agent in front of it. It ships with an evaluation harness so
that retrieval quality is measured rather than assumed.

```
garant_grajdansky_kodeks_rf.pdf  (633 pages, ~2.2M characters)
        │
        │  ingest.py — PyMuPDF text extraction
        │              split on "Статья N." boundaries → 1736 articles
        │              long articles chunked (1500 chars, 200 overlap) → 2543 passages
        ▼
   vector store  ──────────────►  MCP server (stdio transport)
                                        │
                                        │  tool call
                                        ▼
                        LangGraph ReAct agent + GigaChat-2
                                        │
                                        ▼
              answer with document_id, chunk_id, source, article, score
```

Every passage carries structural metadata, which is what makes citation possible:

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

## Two retrieval backends

The MCP boundary is the point of the design: the agent does not know or care which backend
answers, so swapping one for the other changes nothing above the protocol.

| | Backend A | Backend B |
|---|---|---|
| **Store** | ChromaDB, persistent client, cosine space | numpy matrix, brute-force cosine |
| **Embeddings** | `all-MiniLM-L6-v2` (ChromaDB built-in) | GigaChat embeddings API (~1024-dim) |
| **MCP server** | `chroma-mcp` (community) | `mcp_numpy_server.py` (custom, FastMCP) |
| **Tool exposed** | `chroma_query_documents` | `search_documents` |
| **Used by** | `agent_demo.py`, `search_demo.py` | `rag_mcp_walkthrough.ipynb` |

Backend B exists for a practical reason: ChromaDB pulls in `hnswlib` and `onnxruntime`,
whose native builds conflict inside Windows Jupyter. Rather than fight the toolchain, the
walkthrough swaps in a dependency-free index behind the same protocol.

## Evaluation

`eval_queries.py` runs 20 queries and writes `eval_report.md` with the full retrieved
context for each. The query set is built to probe different failure modes, not to flatter
the system:

| Category | Example |
|---|---|
| Precise fact | general limitation period |
| Terminology | what a penalty (неустойка) is |
| Specific document | Article 421, freedom of contract |
| Broad semantic | liability for breach of obligations |
| Multiple sources | conditions for voiding a transaction |
| Metadata-sensitive | lease agreements |
| **Negative — absent from corpus** | minimum wage, income tax, criminal liability |

The negative cases matter most: a retriever that always returns its three nearest
neighbours will answer confidently about a statute the corpus does not contain.

## Known limitations

**Retrieval quality with the default embeddings is not good enough for production, and the
report shows it.** `all-MiniLM-L6-v2` is trained on English; on Russian legal prose its
cross-lingual transfer is weak. Expected articles frequently fail to appear in the top-3,
and two of the three negative queries return plausible-looking but wrong articles instead
of nothing.

The fix is an embedding model that speaks the language of the corpus —
`paraphrase-multilingual-MiniLM-L12-v2` or similar. That change is the natural next step
and would make the existing evaluation harness immediately useful as a before/after
measurement.

## Repository layout

| Path | Purpose |
|---|---|
| `ingest.py` | PDF → articles → chunks → ChromaDB index |
| `mcp_numpy_server.py` | Custom MCP server over a numpy index (FastMCP, stdio) |
| `mcp_config.json` | MCP server configuration for both backends |
| `search_demo.py` | Direct MCP tool call, no agent |
| `agent_demo.py` | LangGraph ReAct agent + GigaChat-2 over the MCP tool |
| `eval_queries.py` | Runs the 20-query evaluation |
| `eval_report.md` | Generated evaluation output |
| `rag_mcp_walkthrough.ipynb` | End-to-end walkthrough using backend B |
| `mcp_knowledge_base.pdf` | Reference notes on MCP knowledge bases |
| `garant_grajdansky_kodeks_rf.pdf` | Source corpus |

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env      # fill in GIGACHAT_CREDENTIALS
python ingest.py          # build the index (~2543 passages)
python search_demo.py "Что такое неустойка?" 3
python agent_demo.py "Что такое поручительство?"
python eval_queries.py    # regenerate eval_report.md
```

## Stack

Python · ChromaDB · MCP (`mcp`, `langchain-mcp-adapters`) · LangGraph · GigaChat-2 ·
PyMuPDF · numpy
