"""FastAPI application: serves the summarization API and the web UI."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .samples import SAMPLES
from .schemas import (
    HealthResponse,
    ModelInfoResponse,
    SamplesResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from .summarizer import summarizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("app.main")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the model in a background thread so startup stays fast."""
    logger.info("Starting Text Summarizer service...")

    def _warmup() -> None:
        try:
            summarizer.load()
        except Exception:  # noqa: BLE001
            logger.exception("Model warm-up failed; it will retry on first request.")

    threading.Thread(target=_warmup, name="model-warmup", daemon=True).start()
    yield
    logger.info("Shutting down Text Summarizer service.")


app = FastAPI(
    title="Text Summarizer API",
    description="Fine-tuned BART (facebook/bart-base) summarizer trained on SAMSum.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"app_title": "Text Summarizer"},
    )

@app.get("/api/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    info = summarizer.info()
    return HealthResponse(
        status="ok",
        model_loaded=info["loaded"],
        device=info["device"],
        cuda_available=info["cuda_available"],
        model_source=info["model_source"],
    )


@app.get("/api/model-info", response_model=ModelInfoResponse, tags=["system"])
async def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**summarizer.info())


@app.get("/api/samples", response_model=SamplesResponse, tags=["system"])
async def samples() -> SamplesResponse:
    return SamplesResponse(samples=SAMPLES, count=len(SAMPLES))


@app.post("/api/summarize", response_model=SummarizeResponse, tags=["summarization"])
async def summarize(payload: SummarizeRequest) -> SummarizeResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text must not be empty.")

    try:
        result = summarizer.summarize(text, length=payload.length)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Summarization failed")
        raise HTTPException(
            status_code=500, detail=f"Summarization failed: {exc}"
        ) from exc

    return SummarizeResponse(
        summary=result.summary,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        elapsed_seconds=result.elapsed_seconds,
        device=result.device,
        num_chunks=result.num_chunks,
        reduce_rounds=result.reduce_rounds,
        truncated=result.truncated,
    )
