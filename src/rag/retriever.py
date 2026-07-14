# ============================================================
# src/rag/retriever.py
# ============================================================
# RAG retrieval layer.
# Composes the embedder search results into structured
# RAGResult objects ready for LLM prompt injection.
# ============================================================

import logging
from functools import lru_cache
from typing import Optional

from src.config.settings import get_settings
from src.models.ticket_models import KnowledgeBaseDocument, RAGResult
from src.rag.embedder import KnowledgeBaseEmbedder, get_embedder

logger = logging.getLogger(__name__)


class KnowledgeBaseRetriever:
    """
    Retrieves relevant knowledge base documents for a given query
    and formats them as a RAGResult for LLM prompt injection.

    Usage:
        retriever = KnowledgeBaseRetriever()
        result = retriever.retrieve("authentication SSO login failure")
    """

    def __init__(self, embedder: Optional[KnowledgeBaseEmbedder] = None) -> None:
        """
        Initialise the retriever.

        Args:
            embedder: KnowledgeBaseEmbedder instance.
                      Uses the singleton if None.
        """
        self._settings = get_settings()
        self._embedder = embedder or get_embedder()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> RAGResult:
        """
        Retrieve the most relevant KB documents for the query and
        return a structured RAGResult.

        Args:
            query : The search query derived from the ticket.
            top_k : Number of documents to retrieve.

        Returns:
            RAGResult with documents and synthesized context.
        """
        k = top_k or self._settings.rag_top_k

        logger.debug(f"RAG retrieval: query='{query[:80]}' top_k={k}")

        try:
            scores, raw_docs = self._embedder.search(query, top_k=k)
        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            return self._empty_result(query, error=str(e))

        # Convert to Pydantic KnowledgeBaseDocument objects
        kb_documents: list[KnowledgeBaseDocument] = []
        for score, doc in zip(scores, raw_docs):
            kb_doc = KnowledgeBaseDocument(
                document_id=doc.document_id,
                title=doc.title,
                file_path=doc.relative_path,
                category=doc.category,
                content_snippet=doc.content_snippet,
                relevance_score=round(score, 4),
            )
            kb_documents.append(kb_doc)

        # Build synthesized context string for LLM injection
        context = self._synthesize_context(
            query=query,
            documents=list(zip(scores, raw_docs)),
        )

        result = RAGResult(
            query_used=query,
            documents=kb_documents,
            synthesized_context=context,
        )

        top_score = scores[0] if scores else 0.0
        logger.debug(
            f"RAG retrieval complete: {len(kb_documents)} documents, "
            f"top score={top_score:.3f}"
        )

        return result

    def build_query_from_ticket(
        self,
        subject: str,
        body: str,
        product: Optional[str] = None,
    ) -> str:
        """
        Build an optimised FAISS search query from ticket fields.

        Combines subject and the first 300 chars of the body to
        create a focused query. Prepends product name if known.

        Args:
            subject : Ticket subject line.
            body    : Ticket body text.
            product : Product name if known.

        Returns:
            Search query string.
        """
        parts = []

        if product:
            parts.append(product)

        parts.append(subject.strip())

        # Use first 300 chars of body for context
        body_excerpt = body.strip()[:300]
        parts.append(body_excerpt)

        query = " ".join(parts)
        logger.debug(f"Built RAG query: '{query[:100]}...'")
        return query

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _synthesize_context(
        self,
        query: str,
        documents: list[tuple[float, object]],
    ) -> str:
        """
        Format retrieved documents into a clean context string
        for injection into the LLM prompt.

        Args:
            query     : Original search query.
            documents : List of (score, KBDocument) tuples.

        Returns:
            Formatted context string.
        """
        if not documents:
            return (
                "No relevant knowledge base articles were found "
                "for this ticket. Please use general support guidelines."
            )

        lines = [
            "RELEVANT KNOWLEDGE BASE ARTICLES",
            "=" * 40,
            "",
        ]

        for rank, (score, doc) in enumerate(documents, start=1):
            lines.extend([
                f"[Article {rank}]",
                f"Title    : {doc.title}",
                f"Category : {doc.category}",
                f"Relevance: {score:.2%}",
                f"Source   : {doc.relative_path}",
                "",
                doc.content,
                "",
                "-" * 40,
                "",
            ])

        return "\n".join(lines)

    def _empty_result(self, query: str, error: str = "") -> RAGResult:
        """
        Return an empty RAGResult when retrieval fails gracefully.

        Args:
            query : The original query.
            error : Error message to include in context.

        Returns:
            RAGResult with no documents.
        """
        context = (
            f"Knowledge base retrieval was unavailable. "
            f"Reason: {error}. "
            "Please proceed using general support best practices."
            if error
            else "No relevant knowledge base documents found."
        )
        return RAGResult(
            query_used=query,
            documents=[],
            synthesized_context=context,
        )


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_retriever() -> KnowledgeBaseRetriever:
    """Return a singleton KnowledgeBaseRetriever instance."""
    return KnowledgeBaseRetriever()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("KnowledgeBaseRetriever — Self Test")
    print("=" * 60)

    retriever = get_retriever()

    test_cases = [
        {
            "subject": "SSO login broken for all users",
            "body": "Since this morning no one can log in. We get a 401 error.",
            "product": None,
        },
        {
            "subject": "Incorrect invoice amount",
            "body": "We were charged for 500 seats but only have 200 users.",
            "product": None,
        },
        {
            "subject": "Dashboard charts not loading",
            "body": "The analytics dashboard shows a blank page. No data visible.",
            "product": "Analytics Suite",
        },
    ]

    for case in test_cases:
        query = retriever.build_query_from_ticket(
            subject=case["subject"],
            body=case["body"],
            product=case.get("product"),
        )
        result = retriever.retrieve(query, top_k=2)

        print(f"\nSubject  : {case['subject']}")
        print(f"Query    : {query[:80]}...")
        print(f"Docs found: {len(result.documents)}")
        for doc in result.documents:
            print(f"  [{doc.relevance_score:.3f}] {doc.category}/{doc.title}")

        top = result.top_document
        if top:
            print(f"Top doc  : {top.title} ({top.category})")

    print("\n" + "=" * 60)
    print("✅ Retriever self-test complete")
    print("=" * 60)