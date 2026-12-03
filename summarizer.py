"""Model loading and summarization logic.

This ports the "core logic" cells from ``text_summarizer.ipynb`` into a reusable
class, and adds chunked map-reduce summarisation so that long inputs (articles,
documents) are summarised in full instead of being silently truncated to the
model's first token window.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from . import config

logger = logging.getLogger(__name__)


def clean_data(text: str) -> str:
    """Normalise raw text exactly as done during training.

    - collapse ``\r\n`` line breaks into single spaces
    - collapse repeated whitespace
    - strip HTML tags
    - trim and lowercase
    """
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()


def split_token_windows(ids: List[int], window: int, overlap: int) -> List[List[int]]:
    """Split a flat list of token ids into overlapping windows."""
    if window <= 0:
        raise ValueError("window must be positive")
    stride = max(1, window - max(0, overlap))

    chunks: List[List[int]] = []
    start = 0
    n = len(ids)
    while start < n:
        end = min(start + window, n)
        chunks.append(ids[start:end])
        if end >= n:
            break
        start += stride
    return chunks


def dedupe_sentences(text: str) -> str:
    """Drop repeated sentences while preserving order.

    Chunk overlap can make neighbouring chunks repeat a point; this keeps the
    combined summary readable without losing any distinct content.
    """
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    seen = set()
    kept: List[str] = []
    for part in parts:
        sentence = part.strip()
        if not sentence:
            continue
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
    return " ".join(kept)


@dataclass
class SummaryResult:
    summary: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    device: str
    num_chunks: int = 1
    reduce_rounds: int = 0
    truncated: bool = False


class Summarizer:
    """Lazily-loaded, thread-safe wrapper around the fine-tuned BART model."""

    def __init__(self, model_dir: Optional[str] = None) -> None:
        self._model_dir = str(model_dir or config.MODEL_DIR)
        self._lock = threading.Lock()
        self._model: Optional[AutoModelForSeq2SeqLM] = None
        self._tokenizer = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._source = "not-loaded"

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Load the tokenizer and model if they are not loaded yet."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:  # double-checked locking
                return

            source = self._model_dir
            try:
                logger.info("Loading tokenizer from '%s'", source)
                self._tokenizer = AutoTokenizer.from_pretrained(source)
            except Exception:  # noqa: BLE001 - fall back to the base model
                logger.warning(
                    "Could not load local model at '%s'; falling back to '%s'.",
                    source,
                    config.BASE_MODEL,
                )
                source = config.BASE_MODEL
                self._tokenizer = AutoTokenizer.from_pretrained(source)

            logger.info("Loading model from '%s'", source)
            model = AutoModelForSeq2SeqLM.from_pretrained(source)
            model.to(self._device)
            model.eval()

            self._model = model
            self._source = source
            logger.info("Model ready on device '%s'.", self._device)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _generate(
        self,
        ids: List[int],
        max_new_tokens: int,
        min_new_tokens: int,
        length_penalty: Optional[float] = None,
    ) -> str:
        """Run beam-search generation for a single window of token ids."""
        assert self._model is not None and self._tokenizer is not None

        input_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                num_beams=config.NUM_BEAMS,
                length_penalty=length_penalty if length_penalty is not None else config.LENGTH_PENALTY,
                no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE,
                early_stopping=True,
            )

        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def _token_count(self, text: str) -> int:
        assert self._tokenizer is not None
        return len(self._tokenizer(text, truncation=False)["input_ids"])

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def summarize(self, text: str, length: str = config.DEFAULT_LENGTH) -> SummaryResult:
        """Summarise ``text``, covering the whole input via chunked map-reduce.

        ``length`` selects one of the presets in ``config.LENGTH_PRESETS``
        (``short`` / ``medium`` / ``detailed``).
        """
        if not text or not text.strip():
            raise ValueError("Input text must not be empty.")

        self.load()
        assert self._tokenizer is not None and self._model is not None

        preset = config.LENGTH_PRESETS.get(length, config.LENGTH_PRESETS[config.DEFAULT_LENGTH])
        max_new = int(preset["max_new_tokens"])
        min_new = int(preset["min_new_tokens"])
        chunk_max_new = int(preset["chunk_max_new_tokens"])
        chunk_min_new = int(preset["chunk_min_new_tokens"])
        length_penalty = float(preset.get("length_penalty", config.LENGTH_PENALTY))

        cleaned = clean_data(text)
        ids = self._tokenizer(cleaned, truncation=False, add_special_tokens=True)["input_ids"]
        total_tokens = len(ids)

        truncated = False
        # Safety cap: never build an unbounded number of chunks for one request.
        max_tokens_allowed = config.CHUNK_TOKENS * config.MAX_CHUNKS
        if total_tokens > max_tokens_allowed:
            logger.warning(
                "Input has %d tokens; capping at %d (MAX_CHUNKS=%d).",
                total_tokens,
                max_tokens_allowed,
                config.MAX_CHUNKS,
            )
            ids = ids[:max_tokens_allowed]
            total_tokens = len(ids)
            truncated = True

        started = time.perf_counter()

        # Generation is not thread-safe, so serialise the whole job.
        with self._lock:
            if total_tokens <= config.CHUNK_TOKENS:
                # Fast path: the input fits in a single window.
                summary = self._generate(ids, max_new, min_new, length_penalty)
                num_chunks = 1
                reduce_rounds = 0
            else:
                # MAP: summarise each chunk so every part is represented.
                chunks = split_token_windows(ids, config.CHUNK_TOKENS, config.CHUNK_OVERLAP)
                num_chunks = len(chunks)
                map_summaries = [
                    self._generate(chunk, chunk_max_new, chunk_min_new, length_penalty)
                    for chunk in chunks
                ]
                combined = " ".join(s for s in map_summaries if s).strip()
                combined = dedupe_sentences(combined)

                # REDUCE: repeatedly compress the combined summaries until they
                # fit in a single window (or we run out of rounds).
                reduce_rounds = 0
                while reduce_rounds < config.MAX_REDUCE_ROUNDS:
                    combined_ids = self._tokenizer(combined, truncation=False)["input_ids"]
                    if len(combined_ids) <= config.CHUNK_TOKENS:
                        break
                    reduce_rounds += 1
                    sub_windows = split_token_windows(combined_ids, config.CHUNK_TOKENS, 0)
                    reduced = [
                        self._generate(w, config.REDUCE_MAX_NEW_TOKENS, config.REDUCE_MIN_NEW_TOKENS)
                        for w in sub_windows
                    ]
                    new_combined = " ".join(s for s in reduced if s).strip()
                    if not new_combined or new_combined == combined:
                        break
                    combined = new_combined

                summary = combined

        elapsed = time.perf_counter() - started

        return SummaryResult(
            summary=summary,
            input_tokens=total_tokens,
            output_tokens=self._token_count(summary),
            elapsed_seconds=round(elapsed, 3),
            device=str(self._device),
            num_chunks=num_chunks,
            reduce_rounds=reduce_rounds,
            truncated=truncated,
        )

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def info(self) -> dict:
        return {
            "loaded": self.is_loaded,
            "device": str(self._device),
            "cuda_available": torch.cuda.is_available(),
            "model_source": self._source,
            "configured_model_dir": self._model_dir,
            "chunk_tokens": config.CHUNK_TOKENS,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "max_new_tokens": config.MAX_NEW_TOKENS,
            "min_new_tokens": config.MIN_NEW_TOKENS,
            "num_beams": config.NUM_BEAMS,
        }


# Single shared instance used by the API layer.
summarizer = Summarizer()
