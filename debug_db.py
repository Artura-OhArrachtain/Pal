import sqlite3
conn = sqlite3.connect("chat_history.db")
cursor = conn.execute("PRAGMA table_info(vector_embeddings)")
print(cursor.fetchall())
cursor = conn.execute("SELECT * FROM vector_embeddings LIMIT 1")
row = cursor.fetchone()
print(f"Row: {row}")
print(f"Row length: {len(row) if row else 'None'}")
conn.close()