"""Ponto de entrada do executável: sobe o servidor e abre o dashboard."""
from __future__ import annotations

import os
import threading
import webbrowser

import uvicorn

from src.main import app


def main() -> None:
    host = os.getenv("CCC_HOST", "127.0.0.1")
    port = int(os.getenv("CCC_PORT", "8000"))
    if os.getenv("CCC_OPEN_BROWSER", "true").lower() in {"1", "true", "yes"}:
        threading.Timer(2.0, webbrowser.open, args=(f"http://{host}:{port}",)).start()
    uvicorn.run(app, host=host, port=port, log_config=None)


if __name__ == "__main__":
    main()
