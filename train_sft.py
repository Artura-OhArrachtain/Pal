import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, '/mnt/storage/Pal')
from pal_core.model import PalLMFromScratch, Config
from pal_core.tokenizer import PalTokenizer

IGNORE_INDEX = -100


class SFTDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_seq_len: int):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    encoded = self._encode_with_mask(record["messages"])
                    if encoded is not None:
                        self.samples.append(encoded)

    def _encode_with_mask(self, messages: list[dict]):
        input_ids = []
        labels = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            header_ids = self.tokenizer.encode(f"<|{role}|>\n")
            body_ids = self.tokenizer.encode(f"{content}\n")

            if role == "assistant":
                # Mask the role header, but train on the reply + EOS token
                eos_id = getattr(self.tokenizer, "eos_token_id", None)
                reply_ids = body_ids + ([eos_id] if eos_id is not None else [])

                input_ids.extend(header_ids + reply_ids)
                labels.extend([IGNORE_INDEX] * len(header_ids) + reply_ids)
            else:
                # Mask system and user prompts completely
                turn_ids = header_ids + body_ids
                input_ids.extend(turn_ids)
                labels.extend([IGNORE_INDEX] * len(turn_ids))

        # Truncate to model context window
        input_ids = input_ids[: self.max_seq_len]
        labels = labels[: self.max_seq_len]

        # Skip samples with no trainable assistant tokens left after truncation
        if all(lbl == IGNORE_INDEX for lbl in labels):
            return None

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_sft(batch, pad_token_id: int = 0):
    max_len = max(item[0].size(0) for item in batch)
    padded_inputs = []
    padded_labels = []

    for inp, lbl in batch:
        pad_len = max_len - inp.size(0)
        if pad_len > 0:
            inp = F.pad(inp, (0, pad_len), value=pad_token_id)
            lbl = F.pad(lbl, (0, pad_len), value=IGNORE_INDEX)
        padded_inputs.append(inp)
        padded_labels.append(lbl)

    return torch.stack(padded_inputs), torch.stack(padded_labels)


def train_sft(
    model: torch.nn.Module,
    tokenizer,
    jsonl_path: str,
    save_path: str = "pal_sft.pt",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 2e-5,
    max_seq_len: int = 1024,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    model.to(device)
    model.train()

    dataset = SFTDataset(jsonl_path, tokenizer, max_seq_len=max_seq_len)
    if len(dataset) == 0:
        raise ValueError(f"No valid training samples found in {jsonl_path}")

    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, pad_token_id=pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) // grad_accum_steps) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Starting SFT on {len(dataset)} sessions | Device: {device} | Epochs: {epochs}")

    optimizer.zero_grad()
    global_step = 0

    for epoch in range(1, epochs + 1):
        running_loss = 0.0

        for step, (input_ids, labels) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                # use_cache=False during training so full sequence gradients flow cleanly
                logits, _ = model(input_ids, use_cache=False)

                # Shift logits and labels by 1 for next-token prediction
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()

                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=IGNORE_INDEX,
                )
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch}/{epochs} | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved fine-tuned weights to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train SFT on Pal chat dataset")
    parser.add_argument("--jsonl", default="sft_dataset.jsonl", help="Path to SFT JSONL dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Per-GPU batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Maximum sequence length")
    parser.add_argument("--save_path", default="pal_sft.pt", help="Path to save fine-tuned weights")
    args = parser.parse_args()

    # Load model and tokenizer
    config = Config(vocab_size=50257, max_seq_length=512, dimension=768, n_layers=2, n_heads=4)
    model = PalLMFromScratch(config)
    tokenizer = PalTokenizer(vocab_size=50257)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Train
    train_sft(
        model=model,
        tokenizer=tokenizer,
        jsonl_path=args.jsonl,
        save_path=args.save_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        device=device,
    )


if __name__ == "__main__":
    main()