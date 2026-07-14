# ============================================================
# src/rag/embedder.py
# ============================================================
# Builds and persists a FAISS vector index over the knowledge base.
# Uses SentenceTransformers for local, offline embeddings.
# No external API calls are made during embedding.
# ============================================================

import json
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config.settings import get_settings
from src.rag.document_loader import DocumentLoader, KBDocument, get_document_loader

logger = logging.getLogger(__name__)


class KnowledgeBaseEmbedder:
    """
    Builds a FAISS flat L2 index over the knowledge base documents
    using SentenceTransformer embeddings.

    The index is persisted to disk and reloaded on subsequent
    application starts — avoiding repeated embedding computation.

    Usage:
        embedder = KnowledgeBaseEmbedder()
        embedder.build_or_load()
        scores, docs = embedder.search("authentication login failure", top_k=3)
    """

    def __init__(
        self,
        loader: Optional[DocumentLoader] = None,
        index_dir: Optional[Path] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """
        Initialise the embedder.

        Args:
            loader    : DocumentLoader instance. Uses singleton if None.
            index_dir : Directory to persist the FAISS index.
            model_name: SentenceTransformer model name.
        """
        self._settings  = get_settings()
        self._loader    = loader or get_document_loader()
        self._index_dir = index_dir or self._settings.faiss_index_path
        self._model_name = model_name or self._settings.embedding_model

        self._model: Optional[SentenceTransformer] = None
        self._index: Optional[faiss.IndexFlatIP] = None
        self._documents: list[KBDocument] = []

        # File paths for persistence
        self._index_file    = self._index_dir / "index.faiss"
        self._metadata_file = self._index_dir / "metadata.json"

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def build_or_load(self) -> None:
        """
        Load the FAISS index from disk if it exists,
        otherwise build it from scratch and save it.

        This is the main entry point — call this at startup.
        """
        self._ensure_model_loaded()

        if self._index_exists():
            logger.info("FAISS index found on disk — loading...")
            self._load_index()
        else:
            logger.info("No FAISS index found — building from knowledge base...")
            self._build_index()
            self._save_index()

    def rebuild(self) -> None:
        """
        Force a full rebuild of the FAISS index from the knowledge base.
        Use this when KB documents have changed.
        """
        logger.info("Forcing FAISS index rebuild...")
        self._ensure_model_loaded()
        self._build_index()
        self._save_index()

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> tuple[list[float], list[KBDocument]]:
        """
        Search the FAISS index for documents most similar to the query.

        Args:
            query : The search query string.
            top_k : Number of results to return.
                    Defaults to settings.rag_top_k.

        Returns:
            Tuple of (scores, documents) where scores are cosine
            similarity values (0.0 to 1.0) and documents are the
            corresponding KBDocument objects.

        Raises:
            RuntimeError: If the index has not been built or loaded.
        """
        if self._index is None or not self._documents:
            raise RuntimeError(
                "FAISS index is not loaded. Call build_or_load() first."
            )

        k = min(top_k or self._settings.rag_top_k, len(self._documents))
        if k == 0:
            return [], []

        # Embed the query
        query_vector = self._model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        # Search the index
        distances, indices = self._index.search(query_vector, k)

        scores: list[float] = []
        results: list[KBDocument] = []

        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            # Inner product of normalized vectors = cosine similarity
            # Clamp to [0, 1]
            cosine_score = float(max(0.0, min(1.0, score)))
            scores.append(cosine_score)
            results.append(self._documents[idx])

        logger.debug(
            f"FAISS search: query='{query[:50]}' "
            f"top_k={k} → {len(results)} results"
        )
        return scores, results

    @property
    def document_count(self) -> int:
        """Number of documents in the current index."""
        return len(self._documents)

    @property
    def is_ready(self) -> bool:
        """True if the index is loaded and ready for search."""
        return self._index is not None and len(self._documents) > 0

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        """Load the SentenceTransformer model if not already loaded."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self._model_name}")
            start = time.time()
            self._model = SentenceTransformer(self._model_name)
            elapsed = time.time() - start
            logger.info(f"Embedding model loaded in {elapsed:.2f}s")

    def _build_index(self) -> None:
        """
        Load all KB documents, generate embeddings, and build FAISS index.
        Uses IndexFlatIP (Inner Product) with normalized vectors
        for cosine similarity search.
        """
        self._documents = self._loader.load_all()

        if not self._documents:
            raise ValueError(
                "No documents found in knowledge base. "
                "Cannot build FAISS index."
            )

        logger.info(
            f"Generating embeddings for {len(self._documents)} documents..."
        )

        # Build text to embed: title + content for richer matching
        texts = [
            f"{doc.title}\n\n{doc.content}"
            for doc in self._documents
        ]

        start = time.time()
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,   # Required for cosine similarity via IP
            show_progress_bar=True,
            batch_size=32,
        ).astype(np.float32)
        elapsed = time.time() - start

        logger.info(
            f"Embeddings generated: shape={embeddings.shape} "
            f"in {elapsed:.2f}s"
        )

        # Build FAISS index
        dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dimension)
        self._index.add(embeddings)

        logger.info(
            f"FAISS index built: {self._index.ntotal} vectors, "
            f"dimension={dimension}"
        )

    def _save_index(self) -> None:
        """Persist the FAISS index and document metadata to disk."""
        self._index_dir.mkdir(parents=True, exist_ok=True)

        # Save FAISS binary
        faiss.write_index(self._index, str(self._index_file))
        logger.info(f"FAISS index saved to {self._index_file}")

        # Save document metadata as JSON
        metadata = [doc.to_dict() for doc in self._documents]
        with open(self._metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"Metadata saved to {self._metadata_file}")

    def _load_index(self) -> None:
        """Load FAISS index and document metadata from disk."""
        # Load FAISS binary
        self._index = faiss.read_index(str(self._index_file))
        logger.info(
            f"FAISS index loaded: {self._index.ntotal} vectors"
        )

        # Load document metadata
        with open(self._metadata_file, "r", encoding="utf-8") as f:
            metadata_list = json.load(f)

        self._documents = []
        for meta in metadata_list:
            doc = KBDocument(
                document_id=meta["document_id"],
                title=meta["title"],
                file_path=Path(meta["file_path"]),
                category=meta["category"],
                content=meta["content"],
                metadata=meta.get("metadata", {}),
            )
            self._documents.append(doc)

        logger.info(
            f"Document metadata loaded: {len(self._documents)} documents"
        )

    def _index_exists(self) -> bool:
        """Return True if both index files exist on disk."""
        return (
            self._index_file.exists()
            and self._metadata_file.exists()
        )


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_embedder() -> KnowledgeBaseEmbedder:
    """
    Return a singleton KnowledgeBaseEmbedder.
    Automatically calls build_or_load() on first access.
    """
    embedder = KnowledgeBaseEmbedder()
    embedder.build_or_load()
    return embedder


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("KnowledgeBaseEmbedder — Self Test")
    print("=" * 60)

    embedder = get_embedder()

    print(f"\nIndex ready       : {embedder.is_ready}")
    print(f"Documents indexed : {embedder.document_count}")

    test_queries = [
        "cannot log in authentication failure",
        "invoice billing charge incorrect",
        "how to set up onboarding new user",
        "API rate limit exceeded 429 error",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        scores, docs = embedder.search(query, top_k=2)
        for score, doc in zip(scores, docs):
            print(f"  [{score:.3f}] {doc.category}/{doc.title}")

    print("\n" + "=" * 60)
    print("✅ Embedder self-test complete")
    print("=" * 60)