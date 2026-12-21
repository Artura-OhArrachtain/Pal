"""Vector store for RAG - SQLite-based embeddings with cosine similarity search."""

import hashlib
import sqlite3
import numpy as np
from typing import List, Optional, Tuple, Dict


DB_PATH = "chat_history.db"


class VectorStore:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._ensure_schema()

    def _ensure_schema(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS vector_embeddings "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "message_id INTEGER NOT NULL, "
                "role TEXT NOT NULL, "
                "content TEXT NOT NULL, "
                "embedding BLOB NOT NULL, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
                "FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vec_emb_session "
                "ON vector_embeddings(session_id, created_at DESC)"
            )
            conn.commit()

    def _encode(self, text):
        hashes = []
        for i in range(0, len(text), 3):
            ngram = text[i:i+3]
            h = hashlib.md5(ngram.encode("utf-8")).hexdigest()
            val = (int(h, 16) / (2**64 - 1)) * 2 - 1
            hashes.append(val)
        dim = 384
        embedding = np.zeros(dim, dtype=np.float32)
        for i, h in enumerate(hashes):
            if i < dim:
                embedding[i] = h
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def store(self, session_id, message_id, role, content):
        embedding = self._encode(content)
        embedding_blob = embedding.tobytes()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO vector_embeddings "
                "(session_id, message_id, role, content, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, message_id, role, content, embedding_blob)
            )
            conn.commit()
            return str(cursor.lastrowid)

    def search(self, query, session_id=None, top_k=3, exclude_session=None):
        query_embedding = self._encode(query)
        with sqlite3.connect(self.db_path) as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT id, session_id, message_id, role, content, embedding "
                    "FROM vector_embeddings WHERE session_id = ? ORDER BY id DESC",
                    (session_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, session_id, message_id, role, content, embedding "
                    "FROM vector_embeddings ORDER BY id DESC"
                ).fetchall()
        results = []
        for row in rows:
            row_embedding = np.frombuffer(row[5], dtype=np.float32)
            sim = np.dot(query_embedding, row_embedding)
            if sim > 0:
                results.append(
                    ({"id": row[0], "session_id": row[1], "message_id": row[2],
                      "role": row[3], "content": row[4]}, float(sim))
                )
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def store_session_embeddings(self, session_id, messages):
        stored = 0
        with sqlite3.connect(self.db_path) as conn:
            existing = conn.execute(
                "SELECT message_id FROM vector_embeddings WHERE session_id = ?",
                (session_id,)
            ).fetchall()
            existing_ids = set(r[0] for r in existing)
            for i, msg in enumerate(messages):
                if msg.get("role") == "assistant" and i not in existing_ids:
                    content = msg.get("content", "")
                    if content.strip():
                        conn.execute(
                            "INSERT INTO vector_embeddings "
                            "(session_id, message_id, role, content, embedding) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (session_id, i, msg["role"], content,
                             self._encode(content).tobytes())
                        )
                        stored += 1
            conn.commit()
        return stored

    def get_stats(self):
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM vector_embeddings").fetchone()[0]
            sessions = conn.execute(
                "SELECT COUNT(DISTINCT session_id) FROM vector_embeddings"
            ).fetchone()[0]
        return {"total_embeddings": total, "total_sessions": sessions}


_vector_store_instance = None


def get_vector_store() -> VectorStore:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore()
    return _vector_store_instance