"""CLI entry point for Pal LLM base model."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Pal LLM base model")
    parser.add_argument("--version", action="store_true", help="Show version")
    parser.add_argument("--model-name", type=str, default="pal", help="Model name identifier")
    args = parser.parse_args()
    print(f"Pal model: {args.model_name}")
    from pal_core import __version__
    print(f"Version: {__version__}")


if __name__ == "__main__":
    main()
