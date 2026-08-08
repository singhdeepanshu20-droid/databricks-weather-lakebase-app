-- Setup script for weather intelligence tables in Lakebase (Postgres + pgvector)
-- Creates weather_documents and weather_embeddings tables

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Raw / Normalized Weather Documents Table
CREATE TABLE IF NOT EXISTS weather_documents (
    id TEXT PRIMARY KEY,
    location TEXT NOT NULL,
    source_type TEXT NOT NULL,
    headline TEXT NOT NULL,
    narrative_text TEXT NOT NULL,
    issued_at TIMESTAMPTZ,
    payload JSONB NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Indexes for filtering
CREATE INDEX IF NOT EXISTS idx_weather_documents_location ON weather_documents(location);
CREATE INDEX IF NOT EXISTS idx_weather_documents_source_type ON weather_documents(source_type);

-- 2. Weather Vector Embeddings Table
CREATE TABLE IF NOT EXISTS weather_embeddings (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES weather_documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    model_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS idx_weather_embeddings_embedding
ON weather_embeddings
USING hnsw (embedding vector_cosine_ops);
