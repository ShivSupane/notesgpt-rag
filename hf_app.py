"""Hugging Face Spaces (Gradio SDK / ZeroGPU Free) single-URL entrypoint for NotesGPT.

Serves:
- The NotesGPT web frontend (`frontend/`) at `/`
- The full FastAPI REST API (`/health`, `/docs`, `/validate-key`, `/documents/*`, `/ask`, `/summarize`, `/quiz/*`)
- A minimal Gradio status page at `/hf-status`
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None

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


def _gpu_health_check() -> str:
    return f"NotesGPT v{__version__} is running (LLM calls use Google Gemini API)."


# ZeroGPU Spaces require at least one @spaces.GPU-decorated function at startup.
if spaces is not None:
    gpu_health_check = spaces.GPU(duration=10)(_gpu_health_check)
else:
    gpu_health_check = _gpu_health_check

with gr.Blocks(title="NotesGPT Status") as demo:
    gr.Markdown(
        f"""
        # NotesGPT (v{__version__})

        - **Web App:** [`/`](/)
        - **Health check:** [`/health`](/health)
        - **Interactive Swagger Docs:** [`/docs`](/docs)
        - **ReDoc:** [`/redoc`](/redoc)
        """
    )
    status_btn = gr.Button("Check Status")
    status_out = gr.Textbox(label="Status")
    status_btn.click(fn=gpu_health_check, outputs=status_out)

# Mount Gradio with ssr_mode=False so Gradio's Node SSR proxy does not hijack port 7860.
app = gr.mount_gradio_app(fastapi_app, demo, path="/hf-status", ssr_mode=False)

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
