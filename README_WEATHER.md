# Weather Intelligence — Unstructured Data → Lakebase Vector Search → REST API

## Overview
This homework project extends the Lakebase RAG reference application to ingest, vectorize, and search unstructured weather text (active weather alerts and multi-day narrative forecasts) harvested from the **National Weather Service API (`api.weather.gov`)**.

---

## 1. Data Source Selection & Justification

We chose the **National Weather Service (NWS) API (`api.weather.gov`)** as our primary unstructured data source:
- **Zero Friction**: Free public REST API requiring no API keys or authentication plumbing.
- **Rich Narrative Text**: Provides detailed free-text fields perfect for semantic search:
  - `GET /alerts/active`: Weather alert warnings and watches with detailed `description` and `instruction` blocks (e.g., flash flood warnings, severe thunderstorm watches).
  - `GET /gridpoints/{office}/{x},{y}/forecast`: Multi-day narrative forecast strings (`detailedForecast`) per period (e.g., "Sunny, with a high near 78. Northwest wind around 6 mph.").
- **Geographic Flexibility**: Resolves any US city or `lat,lon` coordinates via `GET /points/{lat},{lon}` into NWS forecast grid offices.

---

## 2. Architecture & Schema Decisions

### Database Schema (Lakebase / Postgres + pgvector)

1. **`weather_documents` (Raw Document Store)**:
   - `id`: Stable deduplication key (`alert_<id>` or hashed forecast period signature).
   - `location`: Resolved location string (e.g., `"Chicago, IL"`, `"Austin, TX"`).
   - `source_type`: Data product type (`"alert"` or `"forecast"`).
   - `headline`: Title/event summary (e.g., `"Flood Warning"`, `"Saturday Night"`).
   - `narrative_text`: Unstructured text content to embed.
   - `issued_at`: Effective / issued timestamp.
   - `payload`: Full raw JSON payload for audit provenance.
   - `synced_at`: Record ingestion timestamp.

2. **`weather_embeddings` (pgvector Store)**:
   - `id`: Unique chunk embedding identifier.
   - `document_id`: Foreign key referencing `weather_documents(id)` with `ON DELETE CASCADE`.
   - `chunk_index`: Integer index of chunk within narrative text.
   - `chunk_text`: Extracted text snippet.
   - `embedding`: `VECTOR(384)` column formatted for `pgvector`.
   - `model_name`: `"sentence-transformers/all-MiniLM-L6-v2"`.
   - `created_at`: Creation timestamp.
   - **Vector Index**: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` for high-performance cosine similarity retrieval.

### Text Chunking & Embedding Strategy
- **Chunk Size**: `800` characters.
- **Chunk Overlap**: `100` characters.
- **Rationale**: Most single NWS narrative forecasts fit within a single chunk (300–600 chars), while long alert bodies with detailed emergency instructions are cleanly partitioned into overlapping windows to maintain contextual continuity across chunk boundaries.
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).

---

## 3. End-to-End Execution Guide

### Step 1: Harvest Weather Data (Sync)
Send a `POST` request to `/weather/sync` specifying target locations:
```bash
curl -X POST http://localhost:8000/weather/sync \
  -H "Content-Type: application/json" \
  -d '{"locations": ["Chicago, IL", "Austin, TX", "Miami, FL", "Seattle, WA"], "limit": 50}'
```
*Output*: `{"synced": 50, "locations": [...]}`

### Step 2: Run Embedding Ingestion Script
Run the batch embedding script to chunk narrative text and compute vector embeddings via `psycopg2`:
```bash
python ingest_weather_embeddings.py
```
*(Or run `python notebooks/ingest_weather_embeddings.py`)*

### Step 3: Semantic Retrieval (Search)
Query the REST endpoint using semantic queries:
```bash
curl -X POST http://localhost:8000/weather/search \
  -H "Content-Type: application/json" \
  -d '{"query": "flash flood risk near rivers this weekend", "top_k": 5}'
```

*Sample Response*:
```json
{
  "query": "flash flood risk near rivers this weekend",
  "top_k": 5,
  "count": 5,
  "results": [
    {
      "id": "alert_12345",
      "location": "Austin, TX",
      "source_type": "alert",
      "headline": "Flash Flood Watch",
      "narrative_text": "Excessive runoff may result in flooding of rivers, creeks, streams, and other low-lying locations...",
      "chunk_text": "Excessive runoff may result in flooding of rivers...",
      "similarity": 0.8421
    }
  ]
}
```

---

## 4. Edge Case Handling & Design Safeguards
- **Empty Embeddings Table**: If search is called before sync/ingest, returns `{"query": "...", "top_k": 5, "count": 0, "results": []}` instead of throwing an error.
- **Bounds Clamping**: Clamps `top_k` between `1` and `20` to prevent excessive memory/CPU usage.
- **Malformed Inputs**: Rejects non-JSON or empty query requests with a 400 Bad Request JSON response.
- **Graceful Fallbacks**: If specific city points have no active alerts, falls back to fetching active national alerts so downstream search remains functional.

---

## 5. Limitations & Future Enhancements
- **Spatial Queries**: Currently relies on text location names; future iterations could include GIS spatial filtering (`ST_DWithin` in PostGIS).
- **Automated Triggering**: In production, `ingest_weather_embeddings.py` can be scheduled via Databricks Jobs or Celery task queues after every sync execution.
