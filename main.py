import json
import asyncio
import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, Depends, HTTPException, Request, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from typing import List, Optional, Dict
from collections import deque
from collections import defaultdict
import torch

from pal_core import create_pal_model, Config
from pal_core.tokenizer import PalTokenizer
from database import init_db, save_message, get_history, list_sessions

# Global model state - loaded once on startup
ml_models = {}

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        try:
            test_tensor = torch.tensor([1.0], device="cuda")
            _ = test_tensor + 1
            return "cuda"
        except Exception:
            print("CUDA available but failed initialization, falling back to CPU")
    return "cpu"

@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()
    print(f"Loading model on device: {device}")

    # Initialize SQLite database
    init_db()

    config = Config(vocab_size=50257, max_seq_length=512, dimension=768, n_layers=2, n_heads=4)
    model = create_pal_model(config)
    tokenizer = PalTokenizer(vocab_size=50257)

    model.load_state_dict(torch.load("weights_sft.pt", map_location=device))

    ml_models["model"] = model
    ml_models["tokenizer"] = tokenizer
    ml_models["device"] = device

    # Add stream_tokens method for KV-cached generation (with Top-K, Top-P, repetition penalty)
    model.stream_tokens = model.stream_tokens  # Use the method from model.py

    yield

    ml_models.clear()
    print("Model unloaded from memory")

app = FastAPI(lifespan=lifespan)

# Allow requests from your other web app (replace "*" with your app's exact URL in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Authentication & Rate Limiting ---

VALID_API_KEYS = set(os.getenv("LLM_API_KEYS", "sk-local-dev-123").split(","))
RATE_LIMIT_MAX_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60
request_timestamps: dict[str, deque[float]] = defaultdict(deque)

inference_semaphore = asyncio.Semaphore(1)
security = HTTPBearer()

def verify_api_key_and_rate_limit(
    credentials: HTTPAuthorizationCredentials = Security(security),
) -> str:
    api_key = credentials.credentials
    if api_key not in VALID_API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )

    now = time.time()
    history = request_timestamps[api_key]

    while history and history[0] <= now - RATE_LIMIT_WINDOW_SECONDS:
        history.popleft()

    if len(history) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({RATE_LIMIT_MAX_REQUESTS} req/{RATE_LIMIT_WINDOW_SECONDS}s)",
        )

    history.append(now)
    return api_key


# --- Data Models ---

class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    app_id: Optional[str] = None
    prompt: Optional[str] = None
    messages: Optional[List[Dict[str, str]]] = None
    max_tokens: int = 200
    temperature: float = 0.8


# --- Routes ---

@app.get("/v1/sessions")
async def fetch_sessions(
    x_app_id: str = Header(default="pal-web"),
    api_key: str = Depends(verify_api_key_and_rate_limit),
):
    return {"app_id": x_app_id, "sessions": list_sessions(app_id=x_app_id)}


@app.post("/v1/chat/completions")
async def generate_chat(
    req: ChatRequest,
    request: Request,
    x_app_id: str = Header(default="pal-web"),
    api_key: str = Depends(verify_api_key_and_rate_limit),
):
    active_app = req.app_id or x_app_id
    session_id = req.session_id or str(uuid.uuid4())

    # Extract the newest user prompt from either `prompt` or OpenAI-style `messages`
    if req.prompt:
        user_prompt = req.prompt
    elif req.messages:
        user_prompt = next((m["content"] for m in reversed(req.messages) if m["role"] == "user"), "")
    else:
        raise HTTPException(status_code=400, detail="Provide either 'prompt' or 'messages'.")

    save_message(session_id, "user", user_prompt, app_id=active_app)
    history = [{"role": "system", "content": "You are a helpful AI assistant."}] + get_history(session_id)

    # Compute prompt text from history
    prompt_text = "".join(f"<|{m['role']}|>\\n{m['content']}\\n" for m in history) + "<|assistant|>\\n"
# Token-aware history trimming: keep within ~75% of max_seq_len
    # Always keep system prompt at index 0 and latest user prompt at the end
    from pal_core.tokenizer import PalTokenizer
    tokenizer = PalTokenizer(vocab_size=50257)

    # Encode all messages and count tokens
    encoded_messages = []
    total_tokens = 0

    for msg in history:
        ids = tokenizer.encode(msg["content"], add_special_tokens=False)
        encoded_messages.append((msg["role"], ids))
        total_tokens += len(ids)

    # Keep ~75% for prompt, reserve rest for generation
    max_prompt_tokens = int(512 * 0.75)

    # Build trimmed history from newest to oldest, stopping at token limit
    trimmed = []
    system_kept = False

    # Process in reverse (newest first), but keep system at position 0
    for i in range(len(encoded_messages) - 1, -1, -1):
        role, ids = encoded_messages[i]
        if role == "system" and not system_kept:
            # Always keep system prompt
            trimmed.insert(0, (role, ids))
            system_kept = True
            continue

        # Try adding this message
        if total_tokens + len(ids) <= max_prompt_tokens:
            trim_pos = 1 if system_kept else 0
            trimmed.insert(trim_pos, (role, ids))
            total_tokens += len(ids)
        else:
            break

    # Decode back to text
    result = []
    for role, ids in trimmed:
        result.append(f"<|{role}|>\\n{tokenizer.decode(ids)}\\n")

    prompt_text = "".join(result) + "<|assistant|>\\n"



    async def event_stream():
        full_reply = []
        try:
            async with inference_semaphore:
                for chunk in stream_tokens(
                    model=ml_models["model"],
                    tokenizer=ml_models["tokenizer"],
                    prompt=prompt_text,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_k=40,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    device=ml_models["device"],
                ):
                    if await request.is_disconnected() or "<|user|>" in chunk or "<|system|>" in chunk or "<|assistant|>" in chunk:
                        break
                    full_reply.append(chunk)
                    payload = json.dumps({"content": chunk, "session_id": session_id})
                    yield f"data: {payload}\n\n"
                    await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
            yield json.dumps({"usage": {"prompt_tokens": len(prompt_text.split()), "completion_tokens": len("".join(full_reply).split()), "total_tokens": len(prompt_text.split()) + len("".join(full_reply).split())}})
        finally:
            assistant_text = "".join(full_reply).strip()
            if assistant_text:
                save_message(session_id, "assistant", assistant_text, app_id=active_app)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _stream_tokens(model, tokenizer, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8, device: str = "cuda"):
    """Generator that yields token strings one at a time with KV caching.

    Step 0 processes the full prompt (prefill). Steps 1+ feed only the single newest token (decode),
    leveraging past_key_values for O(N) generation instead of O((L+N)^2).
    """
    model.eval()
    input_ids = tokenizer.encode(prompt)

    # Guard against exceeding model context window
    max_ctx = model.config.max_seq_length if hasattr(model.config, "max_seq_length") else 512
    if len(input_ids) >= max_ctx:
        input_ids = input_ids[-(max_ctx - max_new_tokens):]

    curr_input = torch.tensor([input_ids], dtype=torch.long, device=device)
    past_key_values = None

    for _ in range(max_new_tokens):
        # Forward pass with KV caching
        logits, past_key_values = model(
            curr_input,
            past_key_values=past_key_values,
            use_cache=True,
        )

        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        token_id = next_token.item()
        if token_id == tokenizer.eos_token_id:
            break

        yield tokenizer.decode([token_id])

        # Feed only the single new token on the next loop
        curr_input = next_token


@app.get("/")
async def serve_ui():
    return FileResponse("static/index.html")
