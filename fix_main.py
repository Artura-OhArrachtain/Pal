#!/usr/bin/env python3
import re

with open('/mnt/storage/Pal/main.py', 'r') as f:
    content = f.read()

# Replace the original RAG section
old = """save_message(session_id, "user", user_prompt, app_id=active_app)

    history = [{"role": "system", "content": "You are a helpful AI assistant."}] + get_history(session_id)

    # Compute prompt text from history"""

new = """save_message(session_id, "user", user_prompt, app_id=active_app)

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

    # Compute prompt text from history"""

if old in content:
    content = content.replace(old, new)
    with open('/mnt/storage/Pal/main.py', 'w') as f:
        f.write(content)
    print("Replacement successful")
else:
    print("Old text not found - checking what's there...")
    # Print context around the target
    idx = content.find('save_message(session_id, "user"')
    if idx >= 0:
        print(content[idx:idx+500])