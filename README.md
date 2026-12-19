# Pal LLM Base Model

A minimal LLM base model implementation named "Pal".

## Project Structure

```
pal/
├── pyproject.toml          # Project configuration
├── pal_core/               # Main package
│   ├── __init__.py        # Package init
│   ├── cli.py             # CLI entry point
│   ├── model.py           # Model implementation (PalConfig, PalBaseModel)
│   └── training.py        # Training loop utilities and generation
├── configs/                # Configuration files
│   └── default.yaml       # Default model configuration
├── tests/                  # Test suite
│   └── test_basic.py      # Basic tests
└── README.md              # Documentation
```

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
# Basic usage
python3 -c "from pal_core import PalBaseModel, PalConfig, load_tokenizer; \
    tokenizer = load_tokenizer(); model = PalBaseModel(PalConfig(), tokenizer=tokenizer)"

# Encode/decode text
python3 -c "
from pal_core import load_tokenizer, PalConfig, PalBaseModel
tokenizer = load_tokenizer()
model = PalBaseModel(PalConfig(), tokenizer=tokenizer)
encoded = model.encode('Hello World')
decoded = model.decode(encoded)
print(f'Encoded: {encoded}')
print(f'Decoded: {decoded}')
"

# Train the model
python3 -c "
from pal_core import train_model, PalConfig, load_tokenizer
train_texts = ['Hello world', 'Pal is a minimal LLM', 'Training text example']
tokenizer = load_tokenizer()
model = PalBaseModel(PalConfig())
trained_model = train_model(model, train_texts, tokenizer, epochs=1, batch_size=2)"

# Generate text
python3 -c "
from pal_core import generate, PalConfig, load_tokenizer
tokenizer = load_tokenizer()
model = PalBaseModel(PalConfig(), tokenizer=tokenizer)
generated = generate(model, 'Once upon a time', tokenizer, max_new_tokens=20)
print(f'Generated: {generated}')
"
```

## Configuration

Edit `configs/default.yaml` to customize model parameters:
- `dimension`: Embedding dimension (default: 768)
- `layers`: Number of transformer layers (default: 12)
- `hidden_size`: Model hidden dimension (default: 768)
- `num_heads`: Number of attention heads (default: 12)
- `max_seq_length`: Maximum sequence length (default: 512)
- `dropout`: Dropout rate (default: 0.1)

## CLI

```bash
pal-cli --model-name pal    # Use Pal model
pal-cli --version          # Show version
```

## Training

The `pal_core.training` module provides:
- `PalDataset`: Dataset class for text training data
- `train_model()`: Complete training loop with AdamW optimizer, CrossEntropyLoss, and progress logging
- `generate()`: Text generation with temperature sampling

Example training:
```python
from pal_core import train_model, PalConfig, load_tokenizer

train_texts = [
    'The quick brown fox jumps over the lazy dog',
    'Pal is a minimal LLM base model',
    'Artificial intelligence and machine learning',
    'Natural language processing is fascinating'
]

tokenizer = load_tokenizer()
model = PalBaseModel(PalConfig())
trained_model = train_model(
    model, train_texts, tokenizer,
    epochs=3, batch_size=8, learning_rate=5e-5,
    max_seq_length=512, device='cpu'
)
```

## Generation / Inference

The `generate()` function provides simple text generation:

```python
from pal_core import generate, PalConfig, load_tokenizer

tokenizer = load_tokenizer()
model = PalBaseModel(PalConfig(), tokenizer=tokenizer)

# Generate from prompt
generated = generate(
    model, 
    'Once upon a time in', 
    tokenizer, 
    max_new_tokens=50,   # Generate 50 new tokens
    temperature=0.8,     # Lower = more deterministic
    device='cpu'
)
print(generated)
```

**Sampling parameters:**
- `temperature`: Controls randomness (0.1 = deterministic, 1.0 = uniform, >1.0 = random)
- `max_new_tokens`: Maximum number of tokens to generate
```

## Development

```bash
# Run tests
pytest tests/

# Format code
black pal_core/ tests/

# Type check
mypy pal_core/
```

## License

MIT
