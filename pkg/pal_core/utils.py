"""Pal utility functions for model persistence and evaluation."""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def save_model(model: nn.Module, path: str, config: dict = None):
    """Save model state dictionary to disk.
    
    Args:
        model: Model to save
        path: File path to save to
        config: Optional configuration dict to also save
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    
    state = {
        'model_state_dict': model.state_dict(),
    }
    
    if config:
        state['config'] = config
    
    torch.save(state, path)
    print(f"Model saved to {path}")


def load_model(model: nn.Module, path: str, device='cpu'):
    """Load model state dictionary from disk.
    
    Args:
        model: Model to load weights into
        path: File path to load from
        device: Device to map tensors to
    
    Returns:
        Model with loaded weights
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    
    state = torch.load(path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    print(f"Model loaded from {path}")
    return model


def evaluate_model(
    model,
    texts,
    tokenizer,
    batch_size=8,
    max_seq_length=512,
    device='cpu',
):
    """Evaluate model on a set of texts.
    
    Args:
        model: PalBaseModel instance
        texts: List of text strings to evaluate on
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size for evaluation
        max_seq_length: Maximum sequence length
        device: Computation device
    
    Returns:
        Average loss over all texts
    """
    model.eval()
    model.to(device)
    
    from pal_core.training import PalDataset
    dataset = PalDataset(texts, tokenizer, max_seq_length=max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Compute loss
            shift_logits = outputs[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            
            loss = criterion(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
    
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    return avg_loss


def count_trainable_params(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
