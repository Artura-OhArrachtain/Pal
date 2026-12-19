"""Pal training loop utilities."""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class PalDataset(Dataset):
    """Dataset for Pal model training."""
    
    def __init__(self, texts, tokenizer, max_seq_length=512):
        self.examples = []
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        
        for text in texts:
            tokens = tokenizer.encode(
                text, 
                add_special_tokens=True, 
                max_length=max_seq_length, 
                truncation=True
            )
            self.examples.append({
                'input_ids': torch.tensor(tokens, dtype=torch.long),
                'attention_mask': torch.tensor([1] * len(tokens), dtype=torch.long),
            })
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        return self.examples[idx]


def train_model(
    model,
    train_texts,
    tokenizer,
    epochs=3,
    batch_size=8,
    learning_rate=5e-5,
    max_seq_length=512,
    device='cpu',
    log_interval=100,
):
    """Train the Pal model.
    
    Args:
        model: PalBaseModel instance
        train_texts: List of training text strings
        tokenizer: HuggingFace tokenizer
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        max_seq_length: Maximum sequence length
        device: Training device
        log_interval: Steps between logging
    
    Returns:
        Trained model
    """
    model.train()
    model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Create dataset and dataloader
    dataset = PalDataset(train_texts, tokenizer, max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    total_steps = len(dataloader) * epochs
    global_step = 0
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Compute loss (next token prediction)
            # Shift outputs for teacher forcing: predict token t+1 from token t
            shift_logits = outputs[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            
            loss = criterion(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            if global_step % log_interval == 0:
                print(f"Step {global_step}/{total_steps} | Loss: {loss.item():.4f}")
        
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} complete | Average Loss: {avg_epoch_loss:.4f}")
    
    return model


def generate(
    model,
    prompt,
    tokenizer,
    max_new_tokens=50,
    temperature=1.0,
    device='cpu',
):
    """Generate text from the Pal model.
    
    Args:
        model: PalBaseModel instance
        prompt: Starting text prompt
        tokenizer: HuggingFace tokenizer
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature
        device: Computation device
    
    Returns:
        Generated text string
    """
    model.eval()
    model.to(device)
    
    # Encode the prompt
    input_ids = tokenizer.encode(
        prompt, 
        add_special_tokens=False, 
        return_tensors='pt'
    ).to(device)
    
    # Generate tokens
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = model(input_ids=input_ids)
            
            # Get logits for the last token
            logits = outputs[:, -1, :] / temperature
            
            # Sample next token
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
    
    # Decode generated text
    generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return generated_text

