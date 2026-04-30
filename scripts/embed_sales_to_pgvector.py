import json
import os
from typing import Iterable

import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector


def env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        raise ValueError(f"Missing required env var: {name}")
    return value


def chunks(seq: list[dict], size: int) -> Iterable[list[dict]]:
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num} in {path}: {e}") from e
    return rows


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def ensure_schema(conn, table_name: str) -> None:
    sql = f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS {table_name} (
      id TEXT PRIMARY KEY,
      content TEXT NOT NULL,
      metadata JSONB NOT NULL,
      embedding vector NOT NULL,
      embedding_model TEXT NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def upsert_batch(conn, table_name: str, rows: list[tuple]) -> None:
    sql = f"""
    INSERT INTO {table_name} (id, content, metadata, embedding, embedding_model, updated_at)
    VALUES (%s, %s, %s::jsonb, %s, %s, NOW())
    ON CONFLICT (id) DO UPDATE
    SET
      content = EXCLUDED.content,
      metadata = EXCLUDED.metadata,
      embedding = EXCLUDED.embedding,
      embedding_model = EXCLUDED.embedding_model,
      updated_at = NOW();
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()


def main():
    input_jsonl = env("EMBED_INPUT_JSONL", "output/sales_orders_for_embedding.jsonl")
    pg_dsn = env("PGVECTOR_DSN")
    table_name = env("PGVECTOR_TABLE", "sales_order_vectors")
    model = env("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    batch_size = int(env("EMBED_BATCH_SIZE", "100"))

    client = OpenAI(api_key=env("OPENAI_API_KEY"))

    with psycopg.connect(pg_dsn) as conn:
        register_vector(conn)
        ensure_schema(conn, table_name)

        rows = load_jsonl(input_jsonl)
        if not rows:
            print(f"No records found in {input_jsonl}")
            return

        total = 0
        for batch in chunks(rows, batch_size):
            ids = [str(r["id"]) for r in batch]
            docs = [str(r.get("text") or "") for r in batch]
            metas = [r.get("metadata") or {} for r in batch]

            vectors = embed_texts(client, model, docs)
            upsert_rows = []
            for i in range(len(batch)):
                upsert_rows.append(
                    (
                        ids[i],
                        docs[i],
                        json.dumps(metas[i], ensure_ascii=True),
                        vectors[i],
                        model,
                    )
                )

            upsert_batch(conn, table_name, upsert_rows)
            total += len(batch)
            print(f"Upserted {total}/{len(rows)}")

    print(f"Done. Upserted {total} records into pgvector table '{table_name}'")


if __name__ == "__main__":
    main()
