"""
Ingestion script for Weather Intelligence embeddings (Notebooks version).

Reads records from Lakebase `weather_documents`, chunks narrative text,
generates sentence embeddings using sentence-transformers (all-MiniLM-L6-v2),
and writes vectors into `weather_embeddings` via psycopg2 (with pgvector).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone

import psycopg2
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

# Add parent directory to sys.path if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import lakebase

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest-weather-embeddings")

DOCS_TABLE = os.environ.get("WEATHER_DOCUMENTS_TABLE", "weather_documents")
EMBEDS_TABLE = os.environ.get("WEATHER_EMBEDDINGS_TABLE", "weather_embeddings")
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 100))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading SentenceTransformer model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split long narrative text into overlapping chunks using a sliding window."""
    if not text:
        return []
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


def process_weather_embeddings() -> int:
    """Read documents, generate chunk embeddings, and write into weather_embeddings."""
    lakebase.ensure_weather_tables(docs_table=DOCS_TABLE, embeds_table=EMBEDS_TABLE, dim=384)

    # 1. Fetch documents from weather_documents
    logger.info(f"Fetching documents from '{DOCS_TABLE}'...")
    sql_docs = f"SELECT id, location, source_type, headline, narrative_text FROM {DOCS_TABLE}"
    documents = lakebase.run_query(sql_docs)
    logger.info(f"Found {len(documents)} documents to evaluate.")

    if not documents:
        logger.info("No documents found to embed.")
        return 0

    model = get_model()

    # 2. Build chunks
    all_chunks_to_embed = []
    for doc in documents:
        doc_id = doc["id"]
        text = doc.get("narrative_text", "")
        chunks = chunk_text(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        for idx, chunk_str in enumerate(chunks):
            # Generate deterministic chunk ID
            hash_input = f"{doc_id}_{idx}_{chunk_str[:50]}"
            chunk_id = f"embed_{hashlib.md5(hash_input.encode('utf-8')).hexdigest()}"
            all_chunks_to_embed.append(
                {
                    "id": chunk_id,
                    "document_id": doc_id,
                    "chunk_index": idx,
                    "chunk_text": chunk_str,
                }
            )

    logger.info(f"Generated {len(all_chunks_to_embed)} text chunks for embedding.")

    if not all_chunks_to_embed:
        return 0

    # 3. Embed and write in batches
    total_written = 0
    for i in range(0, len(all_chunks_to_embed), BATCH_SIZE):
        batch = all_chunks_to_embed[i : i + BATCH_SIZE]
        texts = [b["chunk_text"] for b in batch]

        # Compute vector embeddings
        embeddings = model.encode(texts, convert_to_numpy=True)

        rows_to_insert = []
        for b, emb in zip(batch, embeddings):
            # Convert embedding numpy array to stringified list for vector cast
            emb_str = "[" + ",".join(map(str, emb.tolist())) + "]"
            rows_to_insert.append(
                (
                    b["id"],
                    b["document_id"],
                    b["chunk_index"],
                    b["chunk_text"],
                    emb_str,
                    MODEL_NAME,
                )
            )

        insert_sql = f"""
            INSERT INTO {EMBEDS_TABLE} (id, document_id, chunk_index, chunk_text, embedding, model_name, created_at)
            VALUES %s
            ON CONFLICT (id) DO UPDATE SET
                chunk_text = EXCLUDED.chunk_text,
                embedding = EXCLUDED.embedding,
                model_name = EXCLUDED.model_name,
                created_at = EXCLUDED.created_at;
        """

        # Execute batch insert via psycopg2 execute_values
        with lakebase.get_connection() as conn:
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    insert_sql,
                    rows_to_insert,
                    template="(%s, %s, %s, %s, %s::vector, %s, now())",
                )
                conn.commit()

        total_written += len(rows_to_insert)
        logger.info(f"Processed and inserted {total_written}/{len(all_chunks_to_embed)} vector chunks.")

    logger.info(f"Successfully finished embedding ingestion. Total chunks in '{EMBEDS_TABLE}': {total_written}")
    return total_written


if __name__ == "__main__":
    count = process_weather_embeddings()
    print(f"Weather embedding ingestion complete. Embedded {count} chunks.")
