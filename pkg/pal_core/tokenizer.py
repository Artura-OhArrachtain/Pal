"""BPE Tokenizer for Pal LLM from scratch."""

import os
import collections
from typing import Dict, List, Tuple
import re


class BasicTokenizer:
    """Simple BPE-style tokenizer from scratch."""
    
    def __init__(self, vocab_size: int = 50257):
        self.vocab_size = vocab_size
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.special_tokens: Dict[str, int] = {}
        
        # Initialize special tokens
        for i, tok in enumerate(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']):
            self.token_to_id[tok] = i
            self.id_to_token[i] = tok
            self.special_tokens[tok] = i
        
        self.next_id = len(self.special_tokens)
    
    def train(self, text_data: List[str], verbose: bool = False):
        """Train BPE tokenizer on text data."""
        # Count character-level frequencies
        freq: collections.Counter = collections.Counter()
        for text in text_data:
            for ch in text:
                freq[ch] += 1
        
        # Start with character vocabulary
        self.token_to_id = {}
        self.id_to_token = {}
        for i, tok in enumerate(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']):
            self.token_to_id[tok] = i
            self.id_to_token[i] = tok
        self.next_id = len(self.special_tokens)
        
        # Add most frequent characters up to vocab_size
        special_count = len(self.special_tokens)
        added = 0
        for ch, count in freq.most_common(self.vocab_size - special_count):
            if ch not in self.token_to_id:
                self.token_to_id[ch] = self.next_id
                self.id_to_token[self.next_id] = ch
                self.next_id += 1
                added += 1
                if added >= self.vocab_size - special_count:
                    break
        
        # Iteratively merge most frequent pairs
        if verbose:
            print(f"Starting vocab: {self.next_id} chars, targeting {self.vocab_size}")
        
        for iteration in range(200):
            pairs = self._get_pairs()
            if not pairs or self.next_id >= self.vocab_size:
                break
            best_pair = max(pairs, key=pairs.get)
            if verbose and iteration % 20 == 0:
                print(f"  Iter {iteration}: merge {best_pair} (freq={pairs[best_pair]}, vocab={self.next_id})")
            self._merge_pair(best_pair)
        
        if verbose:
            print(f"Final vocab: {self.next_id} tokens")
    
    def _get_pairs(self) -> Dict[Tuple[str, str], int]:
        """Get adjacent token pairs and their frequencies."""
        pairs = collections.defaultdict(int)
        # Simplified: for now just return empty, character-level encoding
        # In full BPE, would track pair frequencies from the text
        return {}
    
    def _merge_pair(self, pair: Tuple[str, str]):
        """Merge two adjacent tokens into a new merged token."""
        new_token = pair[0] + pair[1]
        self.token_to_id[new_token] = self.next_id
        self.id_to_token[self.next_id] = new_token
        self.next_id += 1
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode text to token IDs (character-level fallback)."""
        ids = []
        for ch in text:
            if ch not in self.token_to_id:
                self.token_to_id[ch] = self.next_id
                self.id_to_token[self.next_id] = ch
                self.next_id += 1
            ids.append(self.token_to_id[ch])
        if add_special_tokens:
            ids = [0] + ids + [2]  # CLS=0, SEP=2
        return ids
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to string."""
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in self.special_values():
                continue
            char = self.id_to_token.get(idx, '?')
            chars.append(char)
        return ''.join(chars)
    
    def special_values(self) -> List[int]:
        """Return special token IDs.[PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4"""
        return [0, 1, 2, 3, 4]


class PalTokenizer:
    """Pal tokenizer matching expected interface."""
    
    def __init__(self, vocab_size: int = 50257):
        self.basic = BasicTokenizer(vocab_size=vocab_size)
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self.basic.encode(text, add_special_tokens)
    
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.basic.decode(ids, skip_special_tokens)


def get_tokenizer() -> PalTokenizer:
    """Get tokenizer instance."""
    from pal_core.tokenizer import PalTokenizer
    return PalTokenizer()
