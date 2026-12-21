with open('/mnt/storage/Pal/main.py', 'r') as f:
    content = f.read()

# Find the position after "save_message(session_id, \"user\", user_prompt, app_id=active_app)"
target = 'save_message(session_id, "user", user_prompt, app_id=active_app)'
insert_after = content.find(target)

if insert_after >= 0:
    # Find the end of that line
    line_end = content.find('\n', insert_after)
    new_section = '''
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

'''
    # Insert after the save_message line
    new_content = content[:line_end+1] + new_section + content[line_end+1:]
    
    # Also remove the old history line if it exists
    old_history = '    history = [{"role": "system", "content": "You are a helpful AI assistant."}] + get_history(session_id)\\n'
    if old_history in new_content:
        new_content = new_content.replace(old_history, '')
    
    with open('/mnt/storage/Pal/main.py', 'w') as f:
        f.write(new_content)
    print("Done")
else:
    print("Target not found")