"""Basic tests for Pal LLM model."""

import sys
sys.path.insert(0, '/mnt/storage/Pal')

import torch
from pal_core import __version__
from pal_core.cli import main
from pal_core import __version__, Config, create_pal_model, count_model_params


def test_version():
    """Test that version is set."""
    assert __version__ == "0.1.0", f"Expected version 0.1.0, got {__version__}"


def test_config():
    """Test that Config can be instantiated."""
    cfg = Config()
    assert cfg.vocab_size == 50257
    assert cfg.dimension == 768
    assert cfg.n_layers == 12


def test_create_config():
    """Test create_pal_model function."""
    model = create_pal_model(Config(vocab_size=100, dimension=64, n_layers=2, n_heads=4))
    assert model is not None


def test_model_forward():
    """Test model forward pass."""
    cfg = Config(vocab_size=100, dimension=64, n_layers=2, n_heads=4)
    model = create_pal_model(cfg)
    x = torch.randint(0, 100, (2, 10))
    logits, loss = model(x, torch.randint(0, 100, (2, 10)))
    assert logits.shape == (2, 10, 100)
    assert loss is not None


def test_count_parameters():
    """Test parameter counting."""
    cfg = Config(vocab_size=100, dimension=64, n_layers=2, n_heads=4)
    model = create_pal_model(cfg)
    params = count_model_params(model)
    assert params > 0
    assert params == 145152


def test_cli_version():
    """Test version flag."""
    import pal_core
    assert hasattr(pal_core, '__version__')


if __name__ == "__main__":
    test_version()
    test_config()
    test_create_pal_config()
    test_model_forward()
    test_count_parameters()
    test_cli_version()
    print("All tests passed!")
