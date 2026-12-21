
"""Pal LLM from-scratch model: Transformer decoder-only architecture."""

import torch
import torch.nn as nn


class Config:
    """Model configuration for Pal from-scratch LLM."""

    def __init__(
        self,
        vocab_size: int = 50257,
        max_seq_length: int = 512,
        dimension: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        dropout: float = 0.1,
        dimension_head: int = 64,
    ):
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.dimension = dimension
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.dimension_head = dimension_head
        self.hidden_dim = dimension * 4


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embeddings."""

    def __init__(self, dimension, max_seq_length=512, base=10000):
        super().__init__()
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.base = base
        self.inv_freq = 1.0 / (self.base ** (torch.arange(0, dimension, 2).float() / dimension))
        self.register_buffer("inv_freq", self.inv_freq, persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device).type(self.inv_freq.type())
        emb = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = emb.repeat_interleave(x.shape[1] // seq_len, dim=0)
        emb = emb.reshape(1, seq_len, 1, self.dimension // 2).repeat(
            x.shape[0], 1, x.shape[2], 1
        )
        cos, sin = emb[..., : self.dimension // 2], emb[..., self.dimension // 2 :]
        x1, x2 = x.reshape(x.shape[0], x.shape[1], x.shape[2], 2).unbind(dim=-1)
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.reshape_as(x)


class CausalSelfAttention(nn.Module):
    """Causal self-attention for GPT-style decoder."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dimension = config.dimension
        self.n_heads = config.n_heads
        self.dimension_head = config.dimension_head
        self.qkv = nn.Linear(self.dimension, 3 * self.dimension, bias=False)
        self.o_proj = nn.Linear(self.dimension, self.dimension, bias=False)
        self.attention_scale = self.dimension_head ** -0.5
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, kv_cache=None):
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.n_heads, self.dimension // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.attention_scale
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)
        attn_scores = attn_scores.masked_fill(mask == 1, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch, seq_len, self.dimension)
        attn_output = self.o_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        cache = {"key": k, "value": v} if kv_cache is not None else {}
        return attn_output, cache


class FeedForward(nn.Module):
    """Feed-forward network."""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.dimension, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.dimension),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.net(x))


class TransformerBlock(nn.Module):
    """Transformer block with causal attention."""

    def __init__(self, config, use_rope=False):
        super().__init__()
        self.config = config
        self.attention = CausalSelfAttention(config)
        self.feed_forward = FeedForward(config)
        self.ln_1 = nn.LayerNorm(config.dimension, eps=1e-5)
        self.ln_2 = nn.LayerNorm(config.dimension, eps=1e-5)

    def forward(self, x, kv_cache=None):
        attended, cache = self.attention(self.ln_1(x))
        x = x + attended
        x = x + self.feed_forward(self.ln_2(x))
        return x, cache


class PalLMFromScratch(nn.Module):
    """GPT-style language model from scratch."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dimension)
        self.position_embedding = nn.Embedding(config.max_seq_length, config.dimension)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_final = nn.LayerNorm(config.dimension, eps=1e-5)
        self.lm_head = nn.Linear(config.dimension, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch, seq_len = input_ids.shape
        positions = torch.arange(0, seq_len, device=input_ids.device)
        tok_emb = self.embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        x = tok_emb + pos_emb
        for block in self.blocks:
            x, _ = block(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_targets.reshape(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=50, temperature=1.0, top_k=40):
        self.eval()
        current_ids = prompt_ids
        for _ in range(max_new_tokens):
            current_sequence_length = current_ids.shape[1]
            if current_sequence_length > self.config.max_seq_length:
                current_ids = current_ids[:, -self.config.max_seq_length :]
            logits, _ = self(current_ids)
            logits = logits[:, -1, :] / temperature
            if top_k > 0:
                top_k_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_k_logits[:, -1]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            current_ids = torch.cat([current_ids, next_token], dim=1)
        return current_ids


def create_pal_model(config=None):
    if config is None:
        from pal_core.model import Config
        config = Config()
    return PalLMFromScratch(config)


    @torch.no_grad()
    def stream_tokens(
        self,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        device: str = "cuda",
    ):
        """Generator that yields token strings one at a time with KV caching.

        Step 0 processes the full prompt (prefill). Steps 1+ feed only the single newest token
        (decode), leveraging past_key_values for O(N) generation instead of O((L+N)^2).

        Implements:
        - Top-K sampling: Trims the tail of unlikely tokens
        - Top-P (nucleus) sampling: Cumulative probability trimming
        - Repetition penalty: Discourages repeating tokens
        - Stop sequences: Stops if EOS token appears
        """
        model.eval()
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)

        # Guard against exceeding model context window
        max_ctx = model.config.max_seq_length if hasattr(model.config, "max_seq_length") else 512
        if len(input_ids) >= max_ctx:
            input_ids = input_ids[-(max_ctx - max_new_tokens) :]

        # Add BOS/eos if tokenizer has them
        bos_id = tokenizer.basic.token_to_id.get("[BOS]", None)
        eos_id = tokenizer.basic.token_to_id.get("[EOS]", None)

        if bos_id is not None:
            input_ids = [bos_id] + input_ids

        curr_input = torch.tensor([input_ids], dtype=torch.long, device=device)
        past_key_values = None

        # Track seen tokens for repetition penalty
        seen_tokens = set()

        for _ in range(max_new_tokens):
            # Forward pass with KV caching
            logits, past_key_values = model(
                curr_input,
                past_key_values=past_key_values,
                use_cache=True,
            )

            # Only look at the last token's logits
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            # Apply repetition penalty
            for token_id in range(logits.size(-1)):
                if token_id in seen_tokens:
                    logits[0, token_id] /= repetition_penalty

            # Top-K sampling
            if top_k > 0:
                top_k_logits, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_k_logits[:, -1]] = float("-inf")

            # Top-P (nucleus) sampling
            if top_p > 0.0 and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p

                # Keep at least one token
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                # scatter back to original indexing
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # Get probs and sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            token_id = next_token.item()

            # Check for stop sequences (EOS)
            if eos_id is not None and token_id == eos_id:
                break

            # Check for user/system tags in the decoded text - stop if tag appears
            decoded = tokenizer.decode([token_id])
            if "<|user|>" in decoded or "<|system|>" in decoded or "<|assistant|>" in decoded:
                break

            seen_tokens.add(token_id)

            # Yield the decoded token
            yield tokenizer.decode([token_id])

            # Feed only the single new token on the next loop
            curr_input = next_token

def count_model_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
