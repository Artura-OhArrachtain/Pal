import requests
import json

resp = requests.post(
    "http://localhost:8000/v1/chat/completions",
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-local-dev-123"
    },
    json={"prompt": "What is Python?"}
)
print(f"Status: {resp.status_code}")
print(f"Response: {resp.text[:500]}")