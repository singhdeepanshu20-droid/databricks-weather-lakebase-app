# Databricks Deployment & Execution Guide

This folder contains all the standalone files required to deploy and run the **Weather Intelligence RAG Pipeline** on Databricks with Lakebase (Postgres + pgvector).

---

## Folder Structure

```
databricks-weather-lakebase-app/
├── app.py                         # Flask REST API with /weather/sync & /weather/search
├── weather_client.py              # National Weather Service (NWS) API client
├── lakebase.py                    # Lakebase Postgres helper (secret scope lookup)
├── massive_client.py             # Base API client wrapper
├── ingest_weather_embeddings.py   # Python batch embedding ingestion script (psycopg2)
├── README_WEATHER.md              # Detailed homework architecture & schema documentation
├── DATABRICKS_RUN_GUIDE.md        # Step-by-step execution guide (this file)
├── requirements.txt               # Dependencies
├── app.yaml                       # Databricks App deployment manifest
├── databricks.yml                 # Databricks bundle config
├── notebooks/
│   └── ingest_weather_embeddings.py # Databricks Notebook version of embedding script
└── sql/
    └── 05_setup_weather_tables.sql # DDL script for weather tables & pgvector HNSW index
```

---

## Step-by-Step Execution Walkthrough

### Step 1: Upload to Databricks Workspace
1. In your Databricks Workspace UI, go to **Workspace** -> **Users** -> `<your-email>`.
2. Right-click and choose **Import** -> Upload the `databricks-weather-lakebase-app` folder or zip.
3. Alternatively, push using Databricks CLI:
   ```bash
   databricks workspace import_dir ./databricks-weather-lakebase-app /Workspace/Users/<your-email>/databricks-weather-lakebase-app
   ```

---

### Step 2: Ensure Lakebase Secret Scope is Configured
Ensure your Databricks secret scope is set up (using scope `database` and key `lakebase-url`):
- `lakebase.py` automatically retrieves the Postgres URL via:
  ```python
  WorkspaceClient().secrets.get_secret(scope="database", key="lakebase-url")
  ```

---

### Step 3: Run Database Table Migration
The tables (`weather_documents` and `weather_embeddings`) are created automatically when the app or notebook runs.

If you prefer to create them manually:
- Open `sql/05_setup_weather_tables.sql` in Databricks SQL Editor and execute it against your Lakebase Postgres instance.

---

### Step 4: Sync Weather Data & Ingest Embeddings

1. **Sync Raw Weather Text**:
   Start `app.py` or invoke `WeatherClient` to fetch NWS alerts and narrative forecasts into `weather_documents`:
   ```bash
   curl -X POST http://localhost:8000/weather/sync \
     -H "Content-Type: application/json" \
     -d '{"locations": ["Chicago, IL", "Austin, TX", "Miami, FL", "Seattle, WA"], "limit": 50}'
   ```

2. **Run Vector Embedding Pipeline**:
   - **Notebook**: Open `notebooks/ingest_weather_embeddings.py` in Databricks, attach a cluster, and click **Run All**.
   - **Command Line**: Run `python ingest_weather_embeddings.py`.

   This script chunks narrative text (800 chars / 100 overlap), computes 384-dim dense vectors using `sentence-transformers/all-MiniLM-L6-v2`, and batch inserts them into `weather_embeddings` via `psycopg2` using `%s::vector`.

---

### Step 5: Test Retrieval API (`POST /weather/search`)

Perform semantic search over ingested weather text:
```bash
curl -X POST http://localhost:8000/weather/search \
  -H "Content-Type: application/json" \
  -d '{"query": "flash flood risk near rivers this weekend", "top_k": 5}'
```

*Response*:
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
