"""
Pre-download the SentenceTransformer embedding model at setup time.

Running this once during `make setup` caches weights under the user's
Hugging Face cache (`~/.cache/huggingface`) so the first `/ingest` request
does not race the download and hit `BrokenPipeError` on macOS.
"""

from __future__ import annotations

import os
import sys

from sentence_transformers import SentenceTransformer


def main() -> int:
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    print(f"Pre-warming embedding model: {model_name}", flush=True)
    SentenceTransformer(model_name)
    print("Embedding model cached.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
