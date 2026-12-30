# NotesGPT — AI-Powered Study Assistant

**NotesGPT** is a practical, full-stack Retrieval-Augmented Generation (RAG) study assistant that lets students upload multiple PDF study materials, ask evidence-based questions with exact **file name and page number citations**, generate structured **summaries**, and attempt **AI-generated MCQ quizzes**.

It supports **Bring Your Own Key (BYOK)** so visitors can safely supply their own Google Gemini API key directly in the browser (stored only in `localStorage`, never saved on the server).

---

## Problem Statement

Students spend significant time searching across lecture notes, textbooks, and syllabus PDFs. General-purpose AI chatbots often hallucinate or answer outside the syllabus. NotesGPT solves this by grounding every answer, summary, and quiz strictly in the student's uploaded documents.

---

## Key Features

- **Multi-PDF Ingestion:** Extracts text with PyMuPDF while preserving exact 1-based page numbers, detects duplicates via SHA-256 hashing, and rejects empty, corrupt, encrypted, or oversized files.
- **Page-Aware RAG Pipeline:** Splits text per page (`chunk_size=800`, `chunk_overlap=100`), generates Gemini embeddings (`gemini-embedding-001`), stores vectors in session-isolated ChromaDB collections, and retrieves top-`K` (`4`) chunks using cosine similarity.
- **Verified Source Citations:** Every grounded answer includes the exact `file_name`, `page_number`, relevance score, and supporting excerpt built strictly from retrieved chunks (never trusting fabricated LLM citations).
- **Hallucination Control & Security:** Combines a deterministic relevance threshold gate, strict grounding prompts, prompt-injection defense (PDF text is isolated as untrusted `<context>`), and standardized fallback: `"Not found in the uploaded notes."`
- **AI Notes Summarization:** Generates a short summary, important concepts, key definitions (with page badges), revision points, and source references for any uploaded PDF.
- **Interactive Quiz Generator:** Creates 5 four-option MCQs with answers hidden server-side until submission, then grades answers with score, percentage, explanations, and citations.
- **BYOK Google Gemini Support:** Password-masked key input accepting all Google AI Studio key formats (e.g., `AIza...` and `AQ....`), free key setup instructions, live verification (`POST /validate-key`), model selector with automatic fallback across Gemini models, delete-key option, and clear `401`/`429` error alerts.
- **Minimal Responsive Frontend:** Zero-build-step HTML/CSS/JS UI with **Settings open by default** (credentials persist across refresh) and a **true-black Dark Mode** toggle.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **LLM & Embeddings** | Google Gemini API (`gemini-3.5-flash-lite` + fallbacks, `gemini-embedding-001`), LangChain |
| **PDF Processing** | PyMuPDF (`pymupdf`) |
| **Vector Database** | ChromaDB (per-session isolated collections, cosine similarity) |
| **Backend API** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, Tenacity |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (zero build step) |
| **Testing & Eval** | Pytest (38 offline tests), Ragas |

---

## Architecture

```mermaid
flowchart TD
    A["PDF Upload (Multi-file)"] --> B["PyMuPDF Text Extraction (1-based pages)"]
    B --> C["SHA-256 Duplicate Check"]
    C --> D["Page-Isolated Chunking (800 / 100)"]
    D --> E["Gemini Embeddings (gemini-embedding-001)"]
    E --> F["ChromaDB Vector Store (per-session collection)"]

    G["Student Question"] --> H["Query Embedding & Top-K Retrieval"]
    F --> H
    H --> I{"Relevance Gate"}
    I -- Below threshold --> J["Not found in the uploaded notes."]
    I -- Relevant --> K["Context Construction + Injection Defense"]
    K --> L["Gemini Generation (with Model Fallback)"]
    L --> M["Grounded Answer + Verified Page Citations"]
```

---

## Folder Structure

```text
live rag/
├── app/
│   ├── main.py              # FastAPI app, CORS, /, /health, /validate-key
│   ├── config.py            # Pydantic settings & configurable RAG/model options
│   ├── schemas.py           # Request/response & domain Pydantic models
│   ├── dependencies.py      # Session isolation, BYOK key resolution, error mapping
│   ├── rate_limit.py        # Sliding-window in-memory rate limiter
│   ├── ingestion.py         # PDF validation, SHA-256 hashing, page-aware chunking
│   ├── embeddings.py        # Gemini embedding provider with retries
│   ├── vector_store.py      # ChromaDB wrapper with per-session isolation
│   ├── rag.py               # Grounded RAG pipeline, fallback models, citations
│   ├── summarizer.py        # Grounded structured document summarization
│   ├── quiz.py              # 5-MCQ generator, hidden answer store, grading
│   └── routes/
│       ├── documents.py     # /documents/upload, /documents, /documents/{id}
│       ├── questions.py     # /ask
│       └── study.py         # /summarize, /quiz/generate, /quiz/submit
├── frontend/
│   ├── index.html           # Zero-build-step responsive UI
│   ├── styles.css           # Light mode + true-black dark mode
│   ├── app.js               # API client, BYOK key manager, quiz & Q&A logic
│   └── README.md
├── tests/
│   ├── conftest.py
│   ├── test_ingestion.py
│   ├── test_rag.py
│   ├── test_citations.py
│   ├── test_api.py
│   ├── test_study.py
│   └── test_byok.py
├── evaluation/
│   ├── test_questions.csv   # 15 answerable + 5 unanswerable questions
│   ├── evaluate.py          # Deterministic + Ragas evaluation runner
│   └── results/             # Saved JSON/CSV evaluation outputs
├── sample_data/
│   └── sample_notes.pdf     # 4-page sample ML/RL/NN/RAG study guide
├── .env.example
├── .gitattributes
├── .gitignore
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Local Installation & Setup

### 1. Create virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables (optional if using BYOK in the UI)

```powershell
copy .env.example .env
```

Edit `.env` to set `GEMINI_API_KEY` (never commit `.env`). If left blank, visitors can supply their own Google Gemini API key directly in the website **Settings** bar.

### 3. Run the FastAPI backend

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload
```

- API Root: `http://127.0.0.1:8000/`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Run the frontend

In a second terminal:

```powershell
python -m http.server 3000 --directory frontend
```

Open `http://127.0.0.1:3000`. The **Settings** bar opens by default so you can paste and verify your Google Gemini API key (`AIza...` or `AQ....`), select a model (`Auto` or specific model), and toggle **Dark Mode** (true black, zero blue tint). Credentials remain stored locally across refreshes until you click **Delete Key**.

---

## API Documentation

Headers supported across endpoints:
- `X-Session-ID`: Optional alphanumeric session ID (isolates documents & quizzes; defaults to `"default"`).
- `X-Gemini-API-Key`: Optional user-supplied Google Gemini API key (sent per request, never stored on server).
- `X-Gemini-Model`: Optional model name or `"auto"` for fallback.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | API overview and links |
| `GET` | `/health` | Service status and `available_models` list |
| `POST` | `/validate-key` | Verifies a Google Gemini API key live |
| `POST` | `/documents/upload` | Upload one or more PDF files (`multipart/form-data`) |
| `GET` | `/documents` | List indexed documents in current session |
| `DELETE` | `/documents/{document_id}` | Delete a document and its vectors |
| `POST` | `/ask` | Ask a grounded question with source citations |
| `POST` | `/summarize` | Generate a structured summary for a selected PDF |
| `POST` | `/quiz/generate` | Generate 5 MCQs (answers hidden server-side) |
| `POST` | `/quiz/submit` | Grade answers and return score, explanations, citations |

### Example `POST /ask` Request

```json
{
  "question": "What is a Markov Decision Process?"
}
```

### Example `POST /ask` Response

```json
{
  "session_id": "stu_abc123",
  "question": "What is a Markov Decision Process?",
  "answer": "Reinforcement learning (RL) is formally modeled as a Markov Decision Process (MDP) defined by the tuple (S, A, P, R, gamma) [Source 1]...",
  "grounded": true,
  "sources": [
    {
      "document_id": "a1b2c3d4e5f6g7h8",
      "file_name": "sample_notes.pdf",
      "page_number": 2,
      "excerpt": "Unit 2: Reinforcement Learning Fundamentals...",
      "relevance_score": 0.7071
    }
  ]
}
```

---

## Testing

All unit and API integration tests mock external Gemini calls and run **offline** without an API key:

```powershell
.\.venv\Scripts\pytest.exe
```

Latest verified run: **38 passed in 1.47s** covering PDF extraction, page preservation, chunking, duplicate detection, citations, prompt-injection isolation, FastAPI CRUD/isolation/rate-limiting, summarization, quiz answer hiding & scoring, and BYOK key validation (including `AIza...` and `AQ....` Google AI Studio formats).

---

## Evaluation Methodology & Actual Results

Run the 20-question evaluation suite (`15` answerable + `5` unanswerable) against `sample_data/sample_notes.pdf`:

```powershell
.\.venv\Scripts\python.exe evaluation/evaluate.py
```

### Actual Measured Results

Run config: `gemini-3.5-flash-lite` | `gemini-embedding-001` | `chunk_size=800` | `chunk_overlap=100` | `top_k=4` | `min_relevance_score=0.35`

| Metric | Result | Notes |
| --- | --- | --- |
| Retrieval Hit Rate | **1.0000 (15/15)** | Expected page appeared in top-4 retrieved chunks |
| Citation Accuracy | **1.0000 (15/15)** | Exact `(file_name, page_number)` returned |
| Unanswerable Handling | **1.0000 (5/5)** | Returned `"Not found in the uploaded notes."` |
| Avg Top Cosine Similarity (Answerable) | **0.7496** | Range: `0.7010` – `0.7993` |
| Avg Top Cosine Similarity (Unanswerable) | **0.5736** | Range: `0.5138` – `0.6826` |
| Ragas Faithfulness | **1.0000** | Averaged across **14/15** completed judge calls (1 timed out) |
| Ragas Answer Relevancy | **0.8379** | Averaged across **5/15** completed judge calls (10 timed out) |

Detailed outputs are saved locally in `evaluation/results/evaluation_details.csv` and `evaluation/results/evaluation_summary.json` (gitignored).

---

## Deployment Notes (Free, Resume-Friendly)

Because **PyMuPDF**, **ChromaDB**, and **LangChain** require native Python binaries and a persistent runtime, the backend cannot run directly inside Cloudflare Workers.

A practical zero-cost setup for portfolio demos:
- **Frontend (`frontend/`):** Host statically on **GitHub Pages** or **Cloudflare Pages** (always free, zero sleep).
- **Backend (`app/`):** Host as a Python web service on **Render (Free)** or **Hugging Face Spaces (Docker, Free)** only when actively demoing or interviewing.

---

## Limitations & Future Improvements

- **In-memory QuizStore & Rate Limiter:** Reset on server restart; suitable for single-instance demos.
- **Scanned/Image PDFs:** Only text-selectable PDFs are supported (OCR is not yet implemented).
- **Evaluation Scope:** Current benchmark uses the 4-page `sample_notes.pdf`; larger multi-PDF decks should be added to stress-test chunk retrieval.
- **Ragas Timeouts:** Default Ragas judge concurrency can hit Gemini rate limits on `answer_relevancy`; lowering concurrency resolves timeouts.
- **Future Additions:** Persistent database for quizzes/documents, OCR fallback for scanned notes, streaming responses, and optional user accounts if multi-device sync is ever needed.

---

## License

MIT — see [LICENSE](LICENSE).
