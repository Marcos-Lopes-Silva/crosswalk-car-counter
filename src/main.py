from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import load_settings
from .pipeline import VideoPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATIC_DIR = Path(__file__).parent / "static"
settings = load_settings()
pipeline = VideoPipeline(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Inicia o pipeline com o servidor e o encerra no desligamento."""
    pipeline.start()
    yield
    pipeline.stop()


app = FastAPI(title="Crosswalk Car Counter", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve a página do dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/counts")
def counts() -> dict:
    """Contagens atuais somadas ao estado do pipeline."""
    return {**pipeline.counter.snapshot(), **pipeline.stats()}


@app.get("/api/layout")
def layout() -> dict:
    """Polígonos da faixa e das listras na resolução do vídeo."""
    return pipeline.layout.to_dict()


@app.post("/api/reset")
def reset() -> dict:
    """Zera todas as contagens."""
    pipeline.reset_counts()
    return {"ok": True}


@app.get("/health")
def health() -> dict:
    """Estado do pipeline."""
    return pipeline.stats()


@app.get("/video_feed")
async def video_feed(request: Request) -> StreamingResponse:
    """Stream MJPEG com o vídeo anotado.

    Args:
        request: Requisição usada para detectar a desconexão do cliente.

    Returns:
        Resposta ``multipart/x-mixed-replace`` com um JPEG por frame.
    """
    async def frames():
        last_id = -1
        while not await request.is_disconnected():
            frame_id, jpeg = pipeline.latest_jpeg()
            if jpeg is not None and frame_id != last_id:
                last_id = frame_id
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(0.03)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")
