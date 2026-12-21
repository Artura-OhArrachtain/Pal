#!/usr/bin/env python3
with open('/mnt/storage/Pal/main.py', 'r') as f:
    lines = f.readlines()

# Find the line with "history = ..." and replace it
new_lines = []
for line in lines:
    if 'history = [{"role": "system", "content": "You are a helpful AI assistant."}] + get_history(session_id)' in line:
        # Replace with the new RAG-injected version
        new_lines.append('    # --- RAG: Retrieve top 3 relevant past snippets ---\\n')
        new_lines.append('    vector_store: VectorStore = get_vector_store()\\n')
        new_lines.append('    # Search across all sessions for relevant context\\n')
        new_lines.append('    rag_results = vector_store.search(user_prompt, top_k=3)\\n')
        new_lines.append('    rag_context_parts = []\\n')
        new_lines.append('    for record, sim in rag_results:\\n')
        new_lines.append('        content = record["content"]\\n')
        new_lines.append('        # Only include if similarity is meaningful\\n')
        new_lines.append('        if sim > 0.1:\\n')
        new_lines.append('            rag_context_parts.append(f"Past ({record[chr(114)+chr(111)+chr(109)+chr(101)], similarity {sim:.2f}): {content}")\\n')
        new_lines.append('    # Build combined system prompt with injected RAG context\\n')
        new_lines.append('    if rag_context_parts:\\n')
        new_lines.append('        system_prompt = "You are a helpful AI assistant. Relevant past conversations: " + "; ".join(rag_context_parts)\\n')
        new_lines.append('    else:\\n')
        new_lines.append('        system_prompt = "You are a helpful AI assistant."\\n')
        new_lines.append('    history = [{"role": "system", "content": system_prompt}] + get_history(session_id)\\n')
        new_lines.append('    # --- Store embedding for this user message ---\\n')
        new_lines.append('    vector_store.store(session_id, len(get_history(session_id)), "user", user_prompt)\\n')
        new_lines.append('\\n')
        new_lines.append('    # Compute prompt text from history\\n')
    else:
        new_lines.append(line)

with open('/mnt/storage/Pal/main.py', 'w') as f:
    f.writelines(new_lines)

print("Done")