"""Supervised Fine-Tuning script for Pal LLM.

This script fine-tunes the pretrained model on instruction-response pairs,
masking user prompt tokens with -100 so gradients only update on the
assistant's response and EOS token.

Usage:
    python sft.py

Output:
    weights_sft.pt - fine-tuned model weights
"""
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pal_core.model import PalLMFromScratch, Config
from pal_core.tokenizer import PalTokenizer


# Use CPU for safety (avoid CUDA kernel issues with random init)
DEVICE = "cpu"
BATCH_SIZE = 8
EPOCHS = 3
LR = 3e-5
BLOCK_SIZE = 512


class SFTDataset(Dataset):
    """Dataset for SFT, formatting user/assistant pairs with -100 masking."""

    def __init__(self, json_path, tokenizer, block_size=512):
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Tokenizer special values: [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4
        self.eos_token_id = 3  # [SEP] token is used as EOS

        self.samples = []
        for item in raw_data:
            # Format using the exact tags your FastAPI format_chat_prompt uses:
            prompt = f"<|user|>\n{item['user']}\n<|assistant|>\n"
            reply = f"{item['assistant']}"

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            reply_ids = tokenizer.encode(reply, add_special_tokens=False) + [
                self.eos_token_id
            ]

            # Combine and truncate to block_size
            full_ids = prompt_ids + reply_ids
            if len(full_ids) > block_size:
                full_ids = full_ids[-block_size:]

            # Mask prompt tokens with -100 (ignore_index in CrossEntropyLoss)
            labels = ([-100] * len(prompt_ids) + reply_ids)[:block_size]

            # Pad to block_size if needed
            pad_len = block_size - len(full_ids)
            input_ids = full_ids + [self.eos_token_id] * pad_len
            target_ids = labels + [-100] * pad_len

            # Shift for teacher forcing: predict token t+1 from token t
            self.samples.append(
                (
                    torch.tensor(input_ids[:-1], dtype=torch.long),
                    torch.tensor(target_ids[1:], dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def train_sft():
    """Run SFT training on instruction-response pairs."""
    print("Loading tokenizer...")
    tokenizer = PalTokenizer(vocab_size=50257)

    print("Creating model...")
    cfg = Config(vocab_size=50257, max_seq_length=512, dimension=768, n_layers=2, n_heads=4)
    model = PalLMFromScratch(cfg)

    # Load pretrained weights if available
    try:
        model.load_state_dict(torch.load("weights.pt", map_location="cpu"))
        print("Loaded pretrained weights from weights.pt")
    except FileNotFoundError:
        print("WARNING: weights.pt not found, using randomly initialized model")

    model.to(DEVICE)

    print("Creating dataset from sft_data.json...")
    try:
        dataset = SFTDataset("sft_data.json", tokenizer, BLOCK_SIZE)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    if len(dataset) == 0:
        print("ERROR: No training data found in sft_data.json")
        return

    print(f"Creating DataLoader with batch_size={BATCH_SIZE}...")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        num_batches = 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()

            # Forward pass
            logits, loss = model(x, targets=y)

            # If loss is None, compute manually
            if loss is None:
                shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
                shift_targets = y[:, 1:].contiguous().view(-1)
                loss = criterion(shift_logits, shift_targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # Save fine-tuned weights
    torch.save(model.state_dict(), "weights_sft.pt")
    print(f"Saved fine-tuned weights to weights_sft.pt")

    # Also save as weights.pt so the main server picks it up automatically
    torch.save(model.state_dict(), "weights.pt")
    print("Also saved to weights.pt (main server will use this)")


if __name__ == "__main__":
    train_sft()