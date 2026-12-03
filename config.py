"""Application configuration.

Values can be overridden with environment variables so the same code works
locally and in a container.
"""

import os
from pathlib import Path

# Project root (the folder that contains the `app` package).
BASE_DIR = Path(__file__).resolve().parent.parent

# Directory that holds the fine-tuned BART model (saved from the notebook).
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "saved_summary_model"))

# Fallback base model used if the fine-tuned model is not present.
BASE_MODEL = os.getenv("BASE_MODEL", "facebook/bart-base")

# Shared generation settings.
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "4"))
LENGTH_PENALTY = float(os.getenv("LENGTH_PENALTY", "1.5"))
NO_REPEAT_NGRAM_SIZE = int(os.getenv("NO_REPEAT_NGRAM_SIZE", "3"))

# Length presets chosen by the user in the UI (short / medium / detailed).
# These override the single-shot and chunk generation limits.
DEFAULT_LENGTH = os.getenv("DEFAULT_LENGTH", "medium")
LENGTH_PRESETS = {
    "short": {
        "max_new_tokens": 50,
        "min_new_tokens": 5,
        "chunk_max_new_tokens": 30,
        "chunk_min_new_tokens": 5,
        "length_penalty": 0.7,
    },
    "medium": {
        "max_new_tokens": 130,
        "min_new_tokens": 25,
        "chunk_max_new_tokens": 120,
        "chunk_min_new_tokens": 10,
        "length_penalty": 1.5,
    },
    "detailed": {
        "max_new_tokens": 260,
        "min_new_tokens": 50,
        "chunk_max_new_tokens": 200,
        "chunk_min_new_tokens": 15,
        "length_penalty": 2.6,
    },
}

# Single-shot generation for short inputs (<= CHUNK_TOKENS tokens).
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "150"))
MIN_NEW_TOKENS = int(os.getenv("MIN_NEW_TOKENS", "40"))


CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "512"))      
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))     
CHUNK_MAX_NEW_TOKENS = int(os.getenv("CHUNK_MAX_NEW_TOKENS", "120"))
CHUNK_MIN_NEW_TOKENS = int(os.getenv("CHUNK_MIN_NEW_TOKENS", "10"))
REDUCE_MAX_NEW_TOKENS = int(os.getenv("REDUCE_MAX_NEW_TOKENS", "200"))
REDUCE_MIN_NEW_TOKENS = int(os.getenv("REDUCE_MIN_NEW_TOKENS", "8"))

# summaries further, which produces a shorter but less complete result.
MAX_REDUCE_ROUNDS = int(os.getenv("MAX_REDUCE_ROUNDS", "0"))

# Safety cap on how many chunks a single request may produce (~CHUNK_TOKENS each).
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "64"))

# Server settings.
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
