# Weather Intelligence — Unstructured Data → Lakebase Vector Search → REST API

## Overview

This project extends the Databricks Lakebase RAG reference application to ingest, vectorize, and semantically search **unstructured weather text** — active alerts and multi-day narrative forecasts — harvested from the **National Weather Service (NWS) public API**. The pipeline follows the same architectural pattern as the base news-embedding application: raw document sync → chunk + embed → pgvector similarity search.

---

## 1. Data Source: Why the NWS API?

**Source**: `https://api.weather.gov` (NOAA National Weather Service)

| Criterion | Decision |
|-----------|----------|
| **Access** | Fully public REST API — zero API keys, zero authentication. Works immediately in Databricks without extra secrets beyond Lakebase. |
| **Text richness** | Each alert includes a `description` block (often 300–800+ words of emergency prose) and an `instruction` block with evacuation/safety guidance — ideal for semantic search. |
| **Forecast depth** | `GET /gridpoints/{office}/forecast` returns a `detailedForecast` string per 12-hour period for 7 days (e.g. *"Partly cloudy, with a low around 54. Southwest wind 10 to 15 mph, with gusts as high as 25 mph"*). |
| **Geographic coverage** | `GET /points/{lat},{lon}` resolves any US coordinate to a NWS grid office, making the pipeline reusable for any US city or coordinate pair. |
| **Real-time data** | `GET /alerts/active` returns live, currently-active weather warnings and watches — not historical. Ideal for demonstrating a RAG-over-live-data pipeline. |

**Why not other sources?** OpenWeatherMap requires a paid API key for meaningful text. The Dark Sky API is defunct. NOAA's other APIs (GHCND historical climate) return numeric tabular data — not narrative text suitable for semantic search.

---

## 2. Schema Decisions

### `weather_documents` — Raw Document Store

```sql
CREATE TABLE weather_documents (
    id             TEXT PRIMARY KEY,           -- stable dedup key
    location       TEXT NOT NULL,              -- e.g. "Chicago, IL"
    source_type    TEXT NOT NULL,              -- "alert" | "forecast"
    headline       TEXT NOT NULL,              -- short event summary
    narrative_text TEXT NOT NULL,              -- full prose to embed
    issued_at      TIMESTAMPTZ,                -- NWS effective/sent time
    payload        JSONB NOT NULL,             -- full raw API response (audit)
    synced_at      TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_weather_documents_location    ON weather_documents (location);
CREATE INDEX idx_weather_documents_source_type ON weather_documents (source_type);
```

**Key decisions:**
- `id` uses the NWS-provided alert ID when available; for forecasts it is `forecast_{md5(location + period_number + detail)}` — a deterministic hash ensuring idempotent upserts.
- `payload JSONB` preserves the full raw response so any field can be queried later without re-fetching from NWS.
- `narrative_text` isolates the prose that gets chunked and embedded — decoupling the embedding pipeline from raw payload schema changes.

### `weather_embeddings` — Vector Store

```sql
CREATE TABLE weather_embeddings (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES weather_documents(id) ON DELETE CASCADE,
    chunk_index  INT NOT NULL,
    chunk_text   TEXT NOT NULL,
    embedding    VECTOR(384) NOT NULL,         -- matches all-MiniLM-L6-v2 output dim
    model_name   TEXT NOT NULL,
    created_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_weather_embeddings_hnsw
    ON weather_embeddings USING hnsw (embedding vector_cosine_ops);
```

**Key decisions:**
- `ON DELETE CASCADE` means re-running a sync that replaces a document automatically cleans up its stale embedding rows.
- **HNSW** index (`vector_cosine_ops`) is chosen over IVFFlat because it provides better recall without a training phase — suitable for a dataset that grows incrementally with each sync.
- `model_name` is stored per-row so the table is self-documenting and safe to migrate to a different model (existing rows stay labelled with their original model).

### Chunking Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `CHUNK_SIZE` | 800 chars | NWS forecast periods average 300–600 chars and fit in one chunk. Alert `description` blocks can reach 2000+ chars; 800-char chunks keep each vector semantically focused on one hazard or instruction. |
| `CHUNK_OVERLAP` | 100 chars | Overlap preserves sentence continuity at chunk boundaries — prevents a sentence that straddles a cut from losing context in both adjacent chunks. |

### Embedding Model

| Property | Value |
|----------|-------|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | **384** |
| Licence | Apache 2.0 |
| Why | Strong general-purpose semantic similarity, tiny footprint (~80 MB), runs CPU-only on a standard Databricks driver node. Same model as the base ticker-news reference notebook — ensures consistency and simplifies A/B comparison. |

---

## 3. End-to-End Pipeline: Sync → Embed → Search

### Option A — Databricks Notebook (recommended)

Upload `notebooks/ingest_weather_embeddings.ipynb` to your Databricks workspace and run each cell in order with **Shift + Enter**:

| Cell | Action |
|------|--------|
| 1 | `%pip install sentence-transformers pgvector requests pandas` |
| 2 | `dbutils.library.restartPython()` — **wait for restart, then run Cell 3 manually** |
| 3 | Widget config (table names, locations, model, chunk size) |
| 4 | `dbutils.secrets.get()` → parse Lakebase URL → `get_conn()` context manager |
| 5 | `CREATE TABLE IF NOT EXISTS` for both tables + HNSW index |
| 6 | Fetch alerts + forecasts from `api.weather.gov` |
| 7 | Upsert docs into `weather_documents`, show preview table |
| 8 | Sliding-window chunk all narrative text |
| 9 | Load `all-MiniLM-L6-v2` model (~30s first run) |
| 10 | Encode chunks + batch-insert vectors into `weather_embeddings` |
| 11 | Verify row count + run cosine-similarity test query |

> ⚠️ **Do not use Run All** — Cell 2 restarts the Python kernel. After restart, start from Cell 3 manually.

### Option B — Flask App API Endpoints

**Step 1 — Sync weather documents into Lakebase:**
```bash
curl -X POST http://localhost:8000/weather/sync \
  -H "Content-Type: application/json" \
  -d '{"locations": ["Chicago, IL", "Austin, TX", "Miami, FL", "Seattle, WA"], "limit": 50}'
# → {"synced": 47, "locations": ["Chicago, IL", ...]}
```

**Step 2 — Generate embeddings** by running the notebook (Option A).

**Step 3 — Semantic search:**
```bash
curl -X POST http://localhost:8000/weather/search \
  -H "Content-Type: application/json" \
  -d '{"query": "flash flood risk near rivers this weekend", "top_k": 5}'
```

```json
{
  "query": "flash flood risk near rivers this weekend",
  "top_k": 5,
  "count": 5,
  "results": [
    {
      "location": "Austin, TX",
      "source_type": "alert",
      "headline": "Flash Flood Watch issued May 2 at 3:14AM CDT",
      "chunk_text": "Excessive runoff may result in flooding of rivers, creeks, streams...",
      "similarity": 0.8421
    }
  ]
}
```

**Step 4 — Web UI:**  
Open `http://localhost:8000` (sync dashboard) or `http://localhost:8000/search` (semantic search).

### Running the Flask App Locally

```bash
cd databricks-weather-lakebase-app
pip install -r requirements.txt
export LAKEBASE_URL="postgresql://user:password@host:5432/db?sslmode=require"
python app.py
# → Flask running on http://0.0.0.0:8000
```

### Full API Reference

| Method | Path | Body / Params | Description |
|--------|------|---------------|-------------|
| `GET` | `/` | — | Weather Intelligence home page (sync UI + doc list) |
| `GET` | `/search` | — | Semantic search UI |
| `GET` | `/weather/documents` | `?limit=100` | List recent weather documents (JSON) |
| `POST` | `/weather/sync` | `{"locations": [...], "limit": 50}` | Harvest NWS alerts + forecasts into Lakebase |
| `POST` | `/weather/search` | `{"query": "...", "top_k": 5}` | Vector similarity search over embeddings |
| `GET` | `/healthz` | — | Health check → `{"status": "ok"}` |

---

## 4. Known Limitations & Future Improvements

### Current Limitations

| Limitation | Detail |
|------------|--------|
| **US-only coverage** | NWS API covers the United States and territories only. International locations require a different source (e.g. Open-Meteo, ECMWF). |
| **Manual embedding step** | After syncing, the embedding notebook must be re-run manually — there is no automatic trigger linking `POST /weather/sync` to the embedding pipeline. |
| **Cold-start latency on search** | `POST /weather/search` loads the sentence-transformer on the Flask process. On cold start this adds ~3–5 s. In production this should be a pre-warmed embedding microservice. |
| **No incremental sync** | Every sync re-fetches all active alerts. Alerts that expired since the last sync remain in `weather_documents` as stale rows (not automatically deleted). |
| **Zero retries on NWS errors** | `api.weather.gov` occasionally returns transient 500s under load. The current client raises immediately on any non-2xx response with no retry logic. |
| **Single embedding model** | Switching models requires dropping and re-populating `weather_embeddings` — there is no versioned coexistence of multiple models in the same table. |

### What I'd Improve Given More Time

1. **Auto-trigger embedding after sync** — after `_upsert_weather_batch` completes, enqueue a Databricks Job run of the embedding notebook automatically, making the pipeline fully event-driven end-to-end.
2. **Stale document pruning** — on each sync, compare fetched alert IDs against the DB and `DELETE` rows whose NWS alert has since expired, keeping the vector index fresh.
3. **Retry + exponential back-off** in `WeatherClient` for transient NWS 5xx responses, with a configurable `MAX_RETRIES` parameter in the widget config.
4. **Hybrid keyword + vector search** — add a `tsvector` column to `weather_documents` and combine pgvector cosine similarity with Postgres full-text search using Reciprocal Rank Fusion, improving precision for queries containing exact location names or official alert event types (e.g. "Tornado Watch").
5. **International coverage** — add an Open-Meteo adapter alongside `WeatherClient` that writes to the same `weather_documents` schema, extending coverage beyond the US without changing any downstream search or embedding code.
6. **Model versioning** — add an `embedding_model_version` column and support parallel `weather_embeddings_v{n}` tables to enable zero-downtime model upgrades with rollback capability.
