"""
Индексация Гражданского кодекса РФ в ChromaDB.

Схема:
    PDF → PyMuPDF → текст → разбивка по статьям → чанки → ChromaDB

Запуск:
    python ingest.py
"""

import re
import json
import sys
import io
from pathlib import Path

import fitz  # PyMuPDF
import chromadb
from dotenv import load_dotenv
import os

# Fix Windows console encoding for Russian + symbols
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

load_dotenv()

PDF_PATH = "garant_grajdansky_kodeks_rf.pdf"
CHROMA_DATA_DIR = os.getenv("CHROMA_DATA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "gk_rf")
DOCUMENT_ID = "gk_rf"
CHUNK_MAX_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200


# ---------------------------------------------------------------------------
# 1. Извлечение текста
# ---------------------------------------------------------------------------

def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    pages = [page.get_text() for page in doc]
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# 2. Разбивка на статьи + отслеживание структуры
# ---------------------------------------------------------------------------

PART_RE = re.compile(r'\nЧасть\s+(первая|вторая|третья|четвёртая)', re.IGNORECASE)
SECTION_RE = re.compile(r'\nРаздел\s+([IVXивх]+)', re.IGNORECASE)
CHAPTER_RE = re.compile(r'\nГлава\s+(\d+)')
ARTICLE_START_RE = re.compile(r'\nСтатья\s+(\d+)\.')


def parse_articles(text: str) -> list[dict]:
    """
    Разбивает полный текст на список статей, сохраняя контекст (часть, раздел, глава).
    Каждая статья: {article_num, title, text, part, section, chapter}
    """
    current_part = ""
    current_section = ""
    current_chapter = ""

    # Разбиваем по началу каждой статьи (переносу строки + "Статья N.")
    segments = re.split(r'(?=\nСтатья\s+\d+\.)', text)

    articles = []
    for seg in segments:
        # Обновляем контекстные маркеры из сегмента
        m = PART_RE.search(seg[:500])
        if m:
            current_part = f"Часть {m.group(1)}"

        m = SECTION_RE.search(seg[:500])
        if m:
            current_section = f"Раздел {m.group(1)}"

        m = CHAPTER_RE.search(seg[:500])
        if m:
            current_chapter = f"Глава {m.group(1)}"

        # Проверяем, начинается ли сегмент со статьи
        art_m = re.search(r'\nСтатья\s+(\d+)\.\s*(.*?)(?:\n|$)', seg)
        if not art_m:
            continue

        article_num = int(art_m.group(1))
        title = art_m.group(2).strip()[:120]
        full_text = seg.strip()

        articles.append({
            "article_num": article_num,
            "title": title,
            "text": full_text,
            "part": current_part,
            "section": current_section,
            "chapter": current_chapter,
        })

    return articles


# ---------------------------------------------------------------------------
# 3. Разбивка длинных статей на чанки
# ---------------------------------------------------------------------------

def split_into_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        # Пытаемся разрезать по концу предложения
        if end < len(text):
            cut = chunk.rfind('. ', max_chars // 2)
            if cut > 0:
                chunk = text[start : start + cut + 1]
                end = start + cut + 1
        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if len(c.strip()) > 50]


# ---------------------------------------------------------------------------
# 4. Индексация в ChromaDB
# ---------------------------------------------------------------------------

def build_index():
    print(f"[1/5] Открываем PDF: {PDF_PATH}")
    if not Path(PDF_PATH).exists():
        sys.exit(f"Файл не найден: {PDF_PATH}")

    text = extract_text(PDF_PATH)
    print(f"      Извлечено {len(text):,} символов из PDF")

    print("[2/5] Разбиваем текст по статьям...")
    articles = parse_articles(text)
    print(f"      Найдено статей: {len(articles)}")

    print("[3/5] Формируем чанки...")
    all_ids: list[str] = []
    all_docs: list[str] = []
    all_meta: list[dict] = []

    global_idx = 0
    for art in articles:
        chunks = split_into_chunks(art["text"], CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS)
        for sub_idx, chunk in enumerate(chunks):
            chunk_id = f"gk_rf_{global_idx:05d}"
            all_ids.append(chunk_id)
            all_docs.append(chunk)
            all_meta.append({
                "document_id": DOCUMENT_ID,
                "chunk_id": chunk_id,
                "source": PDF_PATH,
                "article_num": art["article_num"],
                "article_title": art["title"],
                "part": art["part"],
                "section": art["section"],
                "chapter": art["chapter"],
            })
            global_idx += 1

    print(f"      Всего чанков: {len(all_ids)}")

    print(f"[4/5] Подключаемся к ChromaDB ({CHROMA_DATA_DIR})...")
    client = chromadb.PersistentClient(path=CHROMA_DATA_DIR)

    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"      Коллекция '{COLLECTION_NAME}' пересоздана")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    print("[5/5] Загружаем чанки в коллекцию...")
    batch_size = 100
    for i in range(0, len(all_ids), batch_size):
        collection.add(
            ids=all_ids[i : i + batch_size],
            documents=all_docs[i : i + batch_size],
            metadatas=all_meta[i : i + batch_size],
        )
        print(f"      {min(i + batch_size, len(all_ids))}/{len(all_ids)} чанков загружено")

    total = collection.count()
    print(f"\n✅ Готово! В коллекции '{COLLECTION_NAME}': {total} чанков")

    # Сохраняем статистику
    stats = {
        "collection": COLLECTION_NAME,
        "source": PDF_PATH,
        "articles_parsed": len(articles),
        "total_chunks": total,
        "chroma_dir": CHROMA_DATA_DIR,
        "chunk_max_chars": CHUNK_MAX_CHARS,
    }
    with open("index_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("   Статистика → index_stats.json")

    # Проверочный поиск
    print("\n🔍 Проверочный поиск: 'юридическое лицо'")
    results = collection.query(query_texts=["юридическое лицо"], n_results=3)
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        print(f"\n  [{i+1}] chunk_id={meta['chunk_id']}  score={1-dist:.3f}")
        print(f"       source={meta['source']}  article={meta['article_num']}")
        print(f"       text={doc[:120]}...")


if __name__ == "__main__":
    build_index()
