# NotesGPT Frontend

A minimal, responsive, zero-build-step frontend (HTML, CSS, Vanilla JS) designed to connect directly to the **NotesGPT FastAPI backend**.

## Features

- **BYOK Google Gemini API Key Panel (open by default on load/refresh):**
  - Password-masked input with **Show / Hide** toggle.
  - Stored **only in your browser** (`localStorage`) — persists across refreshes and is never saved on the server.
  - Live verification (`POST /validate-key`) with immediate alert if rejected.
  - **Delete Key** button to remove your key anytime.
  - Model dropdown (`Auto (recommended fallback)` + all configured models from `/health`).
  - Expandable instructions linking to Google AI Studio to generate a free key.
- **True-Black Dark Mode:** Pure black/neutral gray palette (no blue tint), saved in `localStorage`.
- **Study Materials Sidebar:** Multi-PDF drag-and-drop upload, status feedback (`processed`, `duplicate`, `failed`), listing, and removal.
- **Ask Notes:** Grounded Q&A with exact file names, page numbers, relevance scores, and excerpts.
- **Summarize Notes:** Structured summary, key concepts, definitions, revision points, and source references.
- **Generate Quiz:** Interactive 5-question MCQ quiz with answers hidden until submission.

## Run Locally

1. Start the FastAPI backend in the project root:

   ```powershell
   .\.venv\Scripts\uvicorn.exe app.main:app --reload
   ```

2. Serve `frontend/` in a second terminal:

   ```powershell
   python -m http.server 3000 --directory frontend
   ```

3. Open `http://127.0.0.1:3000` in your browser.

## Free Static Hosting

Because there is no build step (`index.html`, `styles.css`, `app.js`), `frontend/` can be deployed directly to **GitHub Pages** or **Cloudflare Pages** (free tier). Simply update **Backend API URL** in the Settings bar to point at your hosted FastAPI backend.
