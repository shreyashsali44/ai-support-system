# ============================================================
# src/rag/document_loader.py
# ============================================================
# Loads all Markdown documents from the knowledge base directory.
# Parses frontmatter metadata if present.
# Produces a clean list of document dicts ready for embedding.
# ============================================================

import logging
import re
from pathlib import Path
from typing import Optional
from functools import lru_cache

from src.config.settings import get_settings

logger = logging.getLogger(__name__)


# ============================================================
# Document structure
# ============================================================

class KBDocument:
    """
    Represents a single knowledge base document loaded from disk.

    Attributes:
        document_id : Unique ID derived from the file path.
        title       : Human-readable title (from content or filename).
        file_path   : Absolute path to the source file.
        category    : KB category (products/troubleshooting/billing/onboarding).
        content     : Full markdown content of the document.
        metadata    : Any additional key-value metadata parsed from content.
    """

    def __init__(
        self,
        document_id: str,
        title: str,
        file_path: Path,
        category: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> None:
        self.document_id = document_id
        self.title = title
        self.file_path = file_path
        self.category = category
        self.content = content
        self.metadata = metadata or {}

    @property
    def content_snippet(self) -> str:
        """First 500 characters of content for display purposes."""
        return self.content[:500]

    @property
    def relative_path(self) -> str:
        """File path relative to project root as a string."""
        try:
            settings = get_settings()
            return str(self.file_path.relative_to(settings.knowledge_base_path.parent))
        except ValueError:
            return str(self.file_path)

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary for FAISS metadata storage."""
        return {
            "document_id": self.document_id,
            "title": self.title,
            "file_path": str(self.file_path),
            "category": self.category,
            "content": self.content,
            "content_snippet": self.content_snippet,
            "metadata": self.metadata,
        }

    def __repr__(self) -> str:
        return (
            f"KBDocument(id={self.document_id!r}, "
            f"category={self.category!r}, "
            f"title={self.title!r})"
        )


# ============================================================
# Loader
# ============================================================

class DocumentLoader:
    """
    Recursively loads all Markdown (.md) files from the knowledge
    base directory and its subdirectories.

    Knowledge base structure expected:
        knowledge-base/
            products/       → category = "products"
            troubleshooting/→ category = "troubleshooting"
            billing/        → category = "billing"
            onboarding/     → category = "onboarding"

    Usage:
        loader = DocumentLoader()
        documents = loader.load_all()
    """

    # Supported file extensions
    SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt"}

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        """
        Initialise the document loader.

        Args:
            kb_path: Override path to the knowledge base root.
                     Defaults to settings.knowledge_base_path.
        """
        self._settings = get_settings()
        self._kb_path = kb_path or self._settings.knowledge_base_path

    # ----------------------------------------------------------
    # Public
    # ----------------------------------------------------------

    def load_all(self) -> list[KBDocument]:
        """
        Load all supported documents from the knowledge base.

        Returns:
            List of KBDocument objects sorted by category then filename.

        Raises:
            FileNotFoundError: If the knowledge base directory does not exist.
        """
        if not self._kb_path.exists():
            raise FileNotFoundError(
                f"Knowledge base directory not found: {self._kb_path}"
            )

        logger.info(f"Loading knowledge base from {self._kb_path}")

        documents: list[KBDocument] = []
        files_found = list(self._kb_path.rglob("*"))
        md_files = [
            f for f in files_found
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]

        logger.info(f"Found {len(md_files)} knowledge base files")

        for file_path in sorted(md_files):
            try:
                doc = self._load_file(file_path)
                if doc is not None:
                    documents.append(doc)
            except Exception as e:
                logger.warning(
                    f"Failed to load KB file {file_path}: {e}"
                )

        logger.info(f"Successfully loaded {len(documents)} KB documents")
        return documents

    def load_by_category(self, category: str) -> list[KBDocument]:
        """
        Load documents from a specific KB category subdirectory.

        Args:
            category: Category name matching a subdirectory name.

        Returns:
            List of KBDocument objects for that category.
        """
        all_docs = self.load_all()
        return [d for d in all_docs if d.category == category]

    # ----------------------------------------------------------
    # Private
    # ----------------------------------------------------------

    def _load_file(self, file_path: Path) -> Optional[KBDocument]:
        """
        Load and parse a single markdown file.

        Args:
            file_path: Absolute path to the file.

        Returns:
            KBDocument or None if the file should be skipped.
        """
        content = file_path.read_text(encoding="utf-8").strip()

        if not content:
            logger.debug(f"Skipping empty file: {file_path}")
            return None

        category = self._determine_category(file_path)
        title = self._extract_title(content, file_path)
        document_id = self._build_document_id(file_path)

        return KBDocument(
            document_id=document_id,
            title=title,
            file_path=file_path,
            category=category,
            content=content,
        )

    def _determine_category(self, file_path: Path) -> str:
        """
        Determine category from the file's parent directory name.
        Falls back to 'general' if not under a known subdirectory.

        Args:
            file_path: Path to the file.

        Returns:
            Category string.
        """
        try:
            relative = file_path.relative_to(self._kb_path)
            parts = relative.parts
            if len(parts) >= 2:
                return parts[0].lower()
            return "general"
        except ValueError:
            return "general"

    def _extract_title(self, content: str, file_path: Path) -> str:
        """
        Extract a human-readable title from the document.

        Priority:
        1. First H1 heading (# Title)
        2. First H2 heading (## Title)
        3. Filename without extension

        Args:
            content: Full document content.
            file_path: Path to the file (fallback).

        Returns:
            Title string.
        """
        # Look for markdown headings
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("# "):
                return line.lstrip("# ").strip()
            if line.startswith("## "):
                return line.lstrip("# ").strip()

        # Fall back to filename
        return file_path.stem.replace("-", " ").replace("_", " ").title()

    def _build_document_id(self, file_path: Path) -> str:
        """
        Build a unique, filesystem-safe document ID from the file path.

        Example:
            knowledge-base/troubleshooting/api-errors.md
            → "troubleshooting_api-errors"

        Args:
            file_path: Path to the file.

        Returns:
            Document ID string.
        """
        try:
            relative = file_path.relative_to(self._kb_path)
            parts = list(relative.parts)
            # Remove file extension from last part
            parts[-1] = file_path.stem
            doc_id = "_".join(parts)
            # Sanitise: keep alphanumeric, hyphens, underscores
            doc_id = re.sub(r"[^\w\-]", "_", doc_id)
            return doc_id.lower()
        except ValueError:
            return file_path.stem.lower()


# ============================================================
# Singleton factory
# ============================================================

@lru_cache(maxsize=1)
def get_document_loader() -> DocumentLoader:
    """Return a singleton DocumentLoader instance."""
    return DocumentLoader()


# ============================================================
# Quick self-test
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DocumentLoader — Self Test")
    print("=" * 60)

    loader = get_document_loader()
    docs = loader.load_all()

    print(f"\nTotal documents loaded: {len(docs)}")

    categories: dict[str, int] = {}
    for doc in docs:
        categories[doc.category] = categories.get(doc.category, 0) + 1

    print(f"\nDocuments by category:")
    for cat, count in sorted(categories.items()):
        print(f"  {cat:<20} : {count}")

    if docs:
        sample = docs[0]
        print(f"\nSample document:")
        print(f"  ID       : {sample.document_id}")
        print(f"  Title    : {sample.title}")
        print(f"  Category : {sample.category}")
        print(f"  Path     : {sample.relative_path}")
        print(f"  Snippet  : {sample.content_snippet[:100]}...")

    print("\n" + "=" * 60)
    print("✅ DocumentLoader self-test complete")
    print("=" * 60)