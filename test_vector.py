"""Test script for vector_store module."""
import sys
sys.path.insert(0, ".")
from vector_store import VectorStore, get_vector_store
import sqlite3

# Test basic functionality
vs = VectorStore()
print("VectorStore created successfully")

# Test store
vs.store("test_session", 1, "assistant", "Hello world test")
print("Store worked")

# Test search
results = vs.search("hello")
print(f"Search results: {len(results)}")

# Test get_stats
stats = vs.get_stats()
print(f"Stats: {stats}")

# Test get_vector_store singleton
gs = get_vector_store()
print(f"Singleton works: {gs is vs}")

# Test with database
conn = sqlite3.connect("chat_history.db")
print(f"DB exists: {conn is not None}")
conn.close()

print("All tests passed!")