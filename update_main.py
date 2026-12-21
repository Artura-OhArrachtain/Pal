#!/usr/bin/env python3
import re

with open('/mnt/storage/Pal/main.py', 'r') as f:
    content = f.read()

# 1. Add vector_store import after the database import
old_import = 'from database import init_db, save_message, get_history, list_sessions'
new_import = '''from database import init_db, save_message, get_history, list_sessions
from vector_store import get_vector_store, VectorStore'''

if old_import in content:
    content = content.replace(old_import, new_import)
    print("Import added")

# 2. Add RAG context injection after save_message
old_save = '''save_message(session_id, "user", user_prompt, app_id=active_app)

    history = [{"role": "system", "content": "You are a helpful AI assistant."}] + get_history(session_id)

    # Compute prompt text from history'''

new_save = '''save_message(session_id, "user", user_prompt, app_id=active_app)

    # --- RAG: Retrieve top 3 relevant past snippets ---
    vector_store: VectorStore = get_vector_store()
    # Search across all sessions for relevant context
    rag_results = vector_store.search(user_prompt, top_k=3)
    rag_context_parts = []
    for record, sim in rag_results:
        content = record["content"]
        # Only include if similarity is meaningful
        if sim > 0.1:
            rag_context_parts.append(f"Past ({record['role']}, similarity {sim:.2f}): {content}")
    # Build combined system prompt with injected RAG context
    if rag_context_parts:
        system_prompt = "You are a helpful AI assistant. Relevant past conversations: " + "; ".join(rag_context_parts)
    else:
        system_prompt = "You are a helpful AI assistant."
    history = [{"role": "system", "content": system_prompt}] + get_history(session_id)

    # --- Store embedding for this user message ---
    vector_store.store(session_id, len(get_history(session_id)), "user", user_prompt)

    # Compute prompt text from history'''

if old_save in content:
    content = content.replace(old_save, new_save)
    print("RAG context injection added")
else:
    print("Old save pattern not found")

# 3. Store embedding for assistant message in the finally block
old_finally = '''if assistant_text:
                save_message(session_id, "assistant", assistant_text, app_id=active_app)'''

new_finally = '''if assistant_text:
                save_message(session_id, "assistant", assistant_text, app_id=active_app)
                # Store embedding for future RAG
                vector_store.store(session_id, len(get_history(session_id)), "assistant", assistant_text)'''

if old_finally in content:
    content = content.replace(old_finally, new_finally)
    print("Assistant embedding added")
else:
    print("Old finally pattern not found")

with open('/mnt/storage/Pal/main.py', 'w') as f:
    f.write(content)

print("Update complete")