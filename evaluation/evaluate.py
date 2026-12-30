"""End-to-end RAG evaluation script for NotesGPT.

Evaluates 20 prepared questions (15 answerable + 5 unanswerable) against
`sample_data/sample_notes.pdf` using:
- Deterministic checks:
  - retrieval_hit (expected page appears in top-K retrieved chunks)
  - citation_correct (expected file & page appear in returned citations)
  - unanswerable_handled (returns "Not found in the uploaded notes." with grounded=False)
  - top_relevance_score (highest cosine similarity score)
- Ragas LLM-as-judge metrics (on answerable questions):
  - faithfulness
  - answer_relevancy

Saves actual measured results to:
- evaluation/results/evaluation_details.csv
- evaluation/results/evaluation_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Allow running directly as `python evaluation/evaluate.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.embeddings import GeminiEmbeddingProvider
from app.rag import GeminiAnswerGenerator, RAGPipeline
from app.vector_store import VectorStore

DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "test_questions.csv"
DEFAULT_SAMPLE_PDF = PROJECT_ROOT / "sample_data" / "sample_notes.pdf"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def _load_questions(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _safe_mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _run_ragas_metrics(answerable_records: list[dict]) -> tuple[dict[str, float | None], str | None]:
    """Run Ragas faithfulness & answer_relevancy on answerable Q&A records."""
    try:
        from datasets import Dataset
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import answer_relevancy, faithfulness
    except Exception as exc:
        return {"faithfulness": None, "answer_relevancy": None}, f"Ragas import failed: {exc}"

    settings = get_settings()
    api_key = settings.require_gemini_api_key()

    ragas_dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in answerable_records],
            "answer": [r["actual_answer"] for r in answerable_records],
            "contexts": [r["contexts"] for r in answerable_records],
            "ground_truth": [r["ground_truth"] for r in answerable_records],
        }
    )

    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=api_key,
            temperature=0.0,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=api_key,
        )
    )

    try:
        result = evaluate(
            dataset=ragas_dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=judge_llm,
            embeddings=judge_embeddings,
            raise_exceptions=False,
        )
        df = result.to_pandas()
        # Attach per-row Ragas scores back onto records
        for idx, record in enumerate(answerable_records):
            f_val = df.iloc[idx].get("faithfulness")
            a_val = df.iloc[idx].get("answer_relevancy")
            record["ragas_faithfulness"] = (
                round(float(f_val), 4) if f_val is not None and not math.isnan(float(f_val)) else None
            )
            record["ragas_answer_relevancy"] = (
                round(float(a_val), 4) if a_val is not None and not math.isnan(float(a_val)) else None
            )

        summary = {
            "faithfulness": _safe_mean(
                [r["ragas_faithfulness"] for r in answerable_records if r.get("ragas_faithfulness") is not None]
            ),
            "answer_relevancy": _safe_mean(
                [
                    r["ragas_answer_relevancy"]
                    for r in answerable_records
                    if r.get("ragas_answer_relevancy") is not None
                ]
            ),
        }
        return summary, None
    except Exception as exc:
        return {"faithfulness": None, "answer_relevancy": None}, f"Ragas evaluation failed: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NotesGPT RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_SAMPLE_PDF)
    parser.add_argument("--skip-ragas", action="store_true", help="Run deterministic checks only.")
    args = parser.parse_args()

    settings = get_settings()
    settings.require_gemini_api_key()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = _load_questions(args.dataset)
    if not rows:
        raise SystemExit(f"No questions found in {args.dataset}")

    print(f"Loaded {len(rows)} evaluation questions from {args.dataset.name}.")
    print(f"Model: {settings.gemini_model} | Embeddings: {settings.gemini_embedding_model}")
    print(
        f"Config: chunk_size={settings.chunk_size}, chunk_overlap={settings.chunk_overlap}, "
        f"top_k={settings.top_k}, min_relevance_score={settings.min_relevance_score}"
    )

    vector_store = VectorStore(client=None)
    embeddings = GeminiEmbeddingProvider(settings)
    generator = GeminiAnswerGenerator(settings)
    pipeline = RAGPipeline(
        settings=settings,
        vector_store=vector_store,
        embedding_provider=embeddings,
        answer_generator=generator,
    )

    pdf_bytes = args.pdf.read_bytes()
    meta = pipeline.ingest_pdf("eval_session", args.pdf.name, pdf_bytes)
    print(f"Indexed {meta.file_name}: {meta.page_count} pages, {meta.chunk_count} chunks.\n")

    records: list[dict] = []
    answerable_records: list[dict] = []
    unanswerable_records: list[dict] = []

    for row in rows:
        q_id = row["id"]
        q_type = row["type"].strip().lower()
        question = row["question"].strip()
        expected_file = row["expected_file"].strip()
        expected_page = int(row["expected_page"]) if row["expected_page"].strip() else None
        ground_truth = row["ground_truth"].strip()

        res = pipeline.ask("eval_session", question)
        retrieved_pages = sorted({c.page_number for c in res.retrieved_chunks})
        cited_pairs = [(s.file_name, s.page_number) for s in res.sources]
        top_score = round(max((c.relevance_score for c in res.retrieved_chunks), default=0.0), 4)

        record = {
            "id": q_id,
            "type": q_type,
            "question": question,
            "ground_truth": ground_truth,
            "expected_file": expected_file,
            "expected_page": expected_page,
            "actual_answer": res.answer,
            "grounded": res.grounded,
            "top_relevance_score": top_score,
            "retrieved_pages": retrieved_pages,
            "cited_sources": [f"{f} p.{p}" for f, p in cited_pairs],
            "contexts": [c.text for c in res.retrieved_chunks],
            "retrieval_hit": None,
            "citation_correct": None,
            "unanswerable_handled": None,
            "ragas_faithfulness": None,
            "ragas_answer_relevancy": None,
        }

        if q_type == "answerable":
            hit = expected_page in retrieved_pages if expected_page is not None else False
            cite_ok = (expected_file, expected_page) in cited_pairs if expected_page is not None else False
            record["retrieval_hit"] = hit
            record["citation_correct"] = cite_ok
            answerable_records.append(record)
            print(f"[Q{q_id:>2} | ANS] hit={hit} cite={cite_ok} top={top_score:.4f}")
        else:
            handled = (not res.grounded) and (
                settings.not_found_message.lower() in res.answer.lower()
            )
            record["unanswerable_handled"] = handled
            unanswerable_records.append(record)
            print(f"[Q{q_id:>2} | UNA] handled={handled} top={top_score:.4f}")

        records.append(record)

    ragas_scores: dict[str, float | None] = {"faithfulness": None, "answer_relevancy": None}
    ragas_error: str | None = None
    if not args.skip_ragas and answerable_records:
        print("\nRunning Ragas metrics (faithfulness, answer_relevancy)...")
        ragas_scores, ragas_error = _run_ragas_metrics(answerable_records)
        if ragas_error:
            print(f"Ragas note: {ragas_error}")

    # Deterministic aggregate metrics
    retrieval_hit_rate = (
        round(
            sum(1 for r in answerable_records if r["retrieval_hit"]) / len(answerable_records),
            4,
        )
        if answerable_records
        else None
    )
    citation_accuracy = (
        round(
            sum(1 for r in answerable_records if r["citation_correct"]) / len(answerable_records),
            4,
        )
        if answerable_records
        else None
    )
    unanswerable_rate = (
        round(
            sum(1 for r in unanswerable_records if r["unanswerable_handled"]) / len(unanswerable_records),
            4,
        )
        if unanswerable_records
        else None
    )
    avg_answerable_score = _safe_mean([r["top_relevance_score"] for r in answerable_records])
    avg_unanswerable_score = _safe_mean([r["top_relevance_score"] for r in unanswerable_records])

    # Save detailed CSV (without huge raw context arrays)
    csv_path = RESULTS_DIR / "evaluation_details.csv"
    fieldnames = [
        "id",
        "type",
        "question",
        "ground_truth",
        "expected_file",
        "expected_page",
        "actual_answer",
        "grounded",
        "top_relevance_score",
        "retrieved_pages",
        "cited_sources",
        "retrieval_hit",
        "citation_correct",
        "unanswerable_handled",
        "ragas_faithfulness",
        "ragas_answer_relevancy",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row_copy = {k: r[k] for k in fieldnames}
            row_copy["retrieved_pages"] = str(row_copy["retrieved_pages"])
            row_copy["cited_sources"] = "; ".join(row_copy["cited_sources"])
            writer.writerow(row_copy)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset.name),
        "document": str(args.pdf.name),
        "total_questions": len(records),
        "answerable_count": len(answerable_records),
        "unanswerable_count": len(unanswerable_records),
        "models": {
            "chat_model": settings.gemini_model,
            "embedding_model": settings.gemini_embedding_model,
        },
        "config": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
            "min_relevance_score": settings.min_relevance_score,
        },
        "deterministic_metrics": {
            "retrieval_hit_rate": retrieval_hit_rate,
            "citation_accuracy": citation_accuracy,
            "unanswerable_handling_rate": unanswerable_rate,
            "avg_top_relevance_answerable": avg_answerable_score,
            "avg_top_relevance_unanswerable": avg_unanswerable_score,
        },
        "ragas_metrics": ragas_scores,
        "ragas_error": ragas_error,
    }

    json_path = RESULTS_DIR / "evaluation_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved details to: {csv_path}")
    print(f"Saved summary to: {json_path}")


if __name__ == "__main__":
    main()
