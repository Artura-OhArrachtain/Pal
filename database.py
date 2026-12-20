import sqlite3
from typing import List, Dict

DB_PATH = "chat_history.db"

def _get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with _get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                app_id TEXT NOT NULL DEFAULT 'pal-web',
                title TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Safe migration for existing chat_history.db
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN app_id TEXT NOT NULL DEFAULT 'pal-web'")
        except sqlite3.OperationalError:
            pass

        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_app_sessions ON sessions(app_id, updated_at DESC)")

def save_message(session_id: str, role: str, content: str, app_id: str = "pal-web"):
    with _get_conn() as conn:
        title = content[:40] + ("..." if len(content) > 40 else "")
        conn.execute(
            """
            INSERT INTO sessions (session_id, app_id, title) VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET updated_at = CURRENT_TIMESTAMP
            """,
            (session_id, app_id, title),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )

def get_history(session_id: str, limit: int = 20) -> List[Dict[str, str]]:
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content FROM messages
                WHERE session_id = ?
                ORDER BY id DESC LIMIT ?
            ) ORDER BY id ASC
            """,
            (session_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]

def list_sessions(app_id: str = "pal-web") -> List[Dict[str, str]]:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT session_id, title, updated_at FROM sessions WHERE app_id = ? ORDER BY updated_at DESC",
            (app_id,),
        ).fetchall()
    return [dict(row) for row in rows]
