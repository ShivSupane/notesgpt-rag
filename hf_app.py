"""Hugging Face Spaces (Gradio SDK, Free Tier) single-URL entrypoint for NotesGPT.

Serves BOTH:
- The NotesGPT web frontend (`frontend/`) at `/`
- The full FastAPI REST API (`/health`, `/docs`, `/validate-key`, `/documents/*`, `/ask`, `/summarize`, `/quiz/*`)
- A minimal Gradio status page at `/hf-status` so Hugging Face's free Gradio SDK runs cleanly.
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.main import app as fastapi_app

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

# Replace the JSON root route with the full NotesGPT web UI when frontend/ is present.
if FRONTEND_DIR.is_dir():
    fastapi_app.router.routes = [
        route for route in fastapi_app.router.routes if getattr(route, "path", None) != "/"
    ]

    @fastapi_app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    fastapi_app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )

with gr.Blocks(title="NotesGPT API Status") as demo:
    gr.Markdown(
        f"""
        # NotesGPT (v{__version__})

        - **Web App:** [`/`](/)
        - **Health check:** [`/health`](/health)
        - **Interactive Swagger Docs:** [`/docs`](/docs)
        - **ReDoc:** [`/redoc`](/redoc)
        """
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/hf-status")

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
