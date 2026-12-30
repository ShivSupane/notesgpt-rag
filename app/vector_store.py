"""ChromaDB vector store with per-session collection isolation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from app.ingestion import validate_session_id
from app.schemas import RetrievedChunk, TextChunk


def _collection_name_for_session(session_id: str) -> str:
    """Build a valid, collision-free ChromaDB collection name for a session."""
    safe_id = validate_session_id(session_id)
    digest = hashlib.sha256(safe_id.encode("utf-8")).hexdigest()[:16]
    return f"notesgpt_{digest}"


def _distance_to_relevance(distance: float) -> float:
    """Convert ChromaDB cosine distance (0..2) into similarity score (0..1)."""
    return max(0.0, min(1.0, 1.0 - float(distance)))


class VectorStore:
    """Persistent (or in-memory) ChromaDB wrapper with strict session isolation."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        client: ClientAPI | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif persist_dir is not None:
            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        else:
            self._client = chromadb.EphemeralClient()

    def _get_collection(self, session_id: str, create: bool = True) -> Collection | None:
        name = _collection_name_for_session(session_id)
        if create:
            return self._client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "session_id": validate_session_id(session_id)},
            )
        try:
            return self._client.get_collection(name=name)
        except Exception:
            return None

    def add_chunks(
        self,
        session_id: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Store page-aware text chunks and embeddings in the session's collection."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return 0

        collection = self._get_collection(session_id, create=True)
        assert collection is not None

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk.document_id,
                "session_id": chunk.session_id,
                "file_name": chunk.file_name,
                "file_hash": chunk.file_hash,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in chunks
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def find_document_by_hash(self, session_id: str, file_hash: str) -> dict[str, Any] | None:
        """Return existing document metadata if the exact file hash is already indexed."""
        collection = self._get_collection(session_id, create=False)
        if collection is None:
            return None

        result = collection.get(
            where={"file_hash": file_hash},
            include=["metadatas"],
            limit=1,
        )
        metadatas = result.get("metadatas") or []
        if not metadatas:
            return None
        return dict(metadatas[0])

    def list_documents(self, session_id: str) -> list[dict[str, Any]]:
        """List unique indexed documents belonging to a session."""
        collection = self._get_collection(session_id, create=False)
        if collection is None:
            return []

        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
        docs: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            doc_id = str(meta["document_id"])
            if doc_id not in docs:
                docs[doc_id] = {
                    "document_id": doc_id,
                    "file_name": str(meta["file_name"]),
                    "file_hash": str(meta["file_hash"]),
                    "chunk_count": 0,
                    "pages": set(),
                }
            docs[doc_id]["chunk_count"] += 1
            docs[doc_id]["pages"].add(int(meta["page_number"]))

        formatted = []
        for doc in docs.values():
            formatted.append(
                {
                    "document_id": doc["document_id"],
                    "file_name": doc["file_name"],
                    "file_hash": doc["file_hash"],
                    "chunk_count": doc["chunk_count"],
                    "pages_indexed": sorted(doc["pages"]),
                }
            )
        return formatted

    def get_document_count(self, session_id: str) -> int:
        """Return the number of unique documents indexed in the session."""
        return len(self.list_documents(session_id))

    def get_document_chunks(self, session_id: str, document_id: str) -> list[RetrievedChunk]:
        """Retrieve all stored chunks for a document ordered by page and chunk index."""
        collection = self._get_collection(session_id, create=False)
        if collection is None:
            return []

        result = collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        paired = sorted(
            zip(ids, documents, metadatas),
            key=lambda item: (int(item[2]["page_number"]), int(item[2]["chunk_index"])),
        )
        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=str(meta["document_id"]),
                file_name=str(meta["file_name"]),
                page_number=int(meta["page_number"]),
                text=str(text),
                distance=0.0,
                relevance_score=1.0,
            )
            for chunk_id, text, meta in paired
        ]

    def delete_document(self, session_id: str, document_id: str) -> int:
        """Delete all chunks belonging to a document inside the given session."""
        collection = self._get_collection(session_id, create=False)
        if collection is None:
            return 0

        existing = collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0

        collection.delete(ids=ids)
        return len(ids)

    def similarity_search(
        self,
        session_id: str,
        query_embedding: list[float],
        top_k: int = 4,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-K most relevant chunks within the session's collection."""
        collection = self._get_collection(session_id, create=False)
        if collection is None or collection.count() == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        available = collection.count()
        n_results = max(1, min(top_k, available))

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        results = collection.query(**query_kwargs)
        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, documents, metadatas, distances):
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=str(meta["document_id"]),
                    file_name=str(meta["file_name"]),
                    page_number=int(meta["page_number"]),
                    text=str(text),
                    distance=float(dist),
                    relevance_score=_distance_to_relevance(dist),
                )
            )
        return chunks
