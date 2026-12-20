import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Dict, List

DEFAULT_SYSTEM_PROMPT = "You are a helpful AI assistant."


def load_clean_sessions(
    db_path: str,
    min_turns: int = 1,
    min_reply_chars: int = 10,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> List[Dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    sessions = conn.execute(
        "SELECT session_id, title, updated_at FROM sessions ORDER BY updated_at ASC"
    ).fetchall()

    dataset = []
    seen_hashes = set()

    for s in sessions:
        sid = s["session_id"]
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
            (sid,),
        ).fetchall()

        # 1. Pair consecutive user -> assistant turns and drop incomplete/short replies
        cleaned_turns = []
        i = 0
        while i < len(rows) - 1:
            user_msg = rows[i]
            asst_msg = rows[i + 1]

            if user_msg["role"] == "user" and asst_msg["role"] == "assistant":
                u_text = user_msg["content"].strip()
                a_text = asst_msg["content"].strip()

                if len(u_text) > 0 and len(a_text) >= min_reply_chars:
                    cleaned_turns.append({"role": "user", "content": u_text})
                    cleaned_turns.append({"role": "assistant", "content": a_text})
                i += 2
            else:
                i += 1

        # 2. Enforce minimum number of full user/assistant exchanges
        num_turns = len(cleaned_turns) // 2
        if num_turns < min_turns:
            continue

        messages = [{"role": "system", "content": system_prompt}] + cleaned_turns

        # 3. Deduplicate identical conversations
        convo_hash = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if convo_hash in seen_hashes:
            continue
        seen_hashes.add(convo_hash)

        # 4. Build the exact flat string template your model trains and infers on
        formatted_text = "".join(
            f"<|{m['role']}|>\n{m['content']}\n" for m in messages
        )

        dataset.append({
            "session_id": sid,
            "turns": num_turns,
            "messages": messages,
            "text": formatted_text,
        })

    conn.close()
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Export Pal SQLite chats to SFT JSONL")
    parser.add_argument("--db", default="chat_history.db", help="Path to SQLite database")
    parser.add_argument("--out", default="sft_dataset.jsonl", help="Output JSONL file path")
    parser.add_argument("--min-turns", type=int, default=1, help="Minimum user/assistant pairs per session")
    parser.add_argument("--min-chars", type=int, default=15, help="Minimum assistant reply length")
    args = parser.parse_args()

    records = load_clean_sessions(
        db_path=args.db,
        min_turns=args.min_turns,
        min_reply_chars=args.min_chars,
    )

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Exported {len(records)} clean sessions to {out_path.resolve()}")


if __name__ == "__main__":
    main()