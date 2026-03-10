import json
import math
import sqlite3
from pathlib import Path

from app.config.settings import settings
from app.data import MOCK_DOCS
from app.services.embedding_client import EmbeddingClient


class SQLiteVectorStore:
    def __init__(self, db_path: Path | None = None, embedding_client: EmbeddingClient | None = None) -> None:
        self.db_path = Path(db_path or settings.database_path)
        self.embedding_client = embedding_client or EmbeddingClient()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_docs()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                USING fts5(chunk_id UNINDEXED, content)
                """
            )

    def _seed_docs(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
            for doc in MOCK_DOCS:
                embedding = self.embedding_client.embed(doc["content"])
                conn.execute(
                    "INSERT INTO chunks(chunk_id, doc_id, content, source, embedding) VALUES (?, ?, ?, ?, ?)",
                    (doc["chunk_id"], doc["doc_id"], doc["content"], doc["source"], json.dumps(embedding, ensure_ascii=False)),
                )
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, chunk_id, content) VALUES ((SELECT rowid FROM chunks WHERE chunk_id = ?), ?, ?)",
                    (doc["chunk_id"], doc["chunk_id"], doc["content"]),
                )

    def search(self, query: str, vector_top_k: int | None = None, bm25_top_k: int | None = None) -> list[dict]:
        vector_candidates = self._vector_search(query, vector_top_k or settings.vector_top_k)
        bm25_candidates = self._keyword_search(query, bm25_top_k or settings.bm25_top_k)
        merged: dict[str, dict] = {}
        for item in [*vector_candidates, *bm25_candidates]:
            current = merged.get(item["chunk_id"])
            if current is None or item["score"] > current["score"]:
                merged[item["chunk_id"]] = item
        return sorted(merged.values(), key=lambda item: item["score"], reverse=True)

    def _vector_search(self, query: str, top_k: int) -> list[dict]:
        query_vector = self.embedding_client.embed(query)
        with self._connect() as conn:
            rows = conn.execute("SELECT chunk_id, doc_id, content, source, embedding FROM chunks").fetchall()
        scored = []
        for chunk_id, doc_id, content, source, raw_embedding in rows:
            score = self._cosine(query_vector, json.loads(raw_embedding))
            if score > 0:
                scored.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "content": content,
                        "source": source,
                        "score": score,
                        "rerank_score": None,
                    }
                )
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]

    def _keyword_search(self, query: str, top_k: int) -> list[dict]:
        tokens = self.embedding_client.tokenize(query)
        fts_query = " OR ".join(tokens)
        if not fts_query:
            return []
        with self._connect() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT c.chunk_id, c.doc_id, c.content, c.source, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    JOIN chunks AS c ON c.rowid = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, top_k),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        results = []
        for chunk_id, doc_id, content, source, rank in rows:
            results.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "content": content,
                    "source": source,
                    "score": 1 / (1 + max(rank, 0)),
                    "rerank_score": None,
                }
            )
        return results

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        if not left or not right:
            return 0.0
        common = set(left) & set(right)
        dot_product = sum(left[key] * right[key] for key in common)
        left_norm = math.sqrt(sum(value * value for value in left.values())) or 1.0
        right_norm = math.sqrt(sum(value * value for value in right.values())) or 1.0
        return dot_product / (left_norm * right_norm)
