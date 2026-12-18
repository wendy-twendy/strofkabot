"""BM25 keyword search index for hybrid retrieval.

This module provides a memory-efficient BM25 index using bm25s library
with scipy sparse matrices and memory-mapped loading.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import bm25s


@dataclass
class BM25Result:
    """Result from BM25 search."""

    chunk_id: str
    score: float
    document: str | None = None


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 indexing.

    Simple tokenization that works well for Albanian and English:
    - Lowercase
    - Split on word boundaries
    - Keep tokens with 2+ characters

    Args:
        text: Text to tokenize.

    Returns:
        List of tokens.
    """
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    return [t for t in tokens if len(t) > 1]


class BM25Index:
    """Memory-efficient BM25 index using bm25s with sparse matrices.

    Uses scipy sparse matrices for significant memory reduction compared
    to rank_bm25. Supports memory-mapped loading for large indices.

    Example:
        >>> index = BM25Index()
        >>> index.build_index(["id1", "id2"], ["hello world", "goodbye world"])
        >>> results = index.search("hello", k=1)
        >>> results[0].chunk_id
        'id1'
    """

    def __init__(self) -> None:
        """Initialize empty BM25 index."""
        self._retriever: bm25s.BM25 | None = None
        self._chunk_ids: list[str] = []

    def build_index(self, chunk_ids: list[str], documents: list[str]) -> None:
        """Build BM25 index from documents.

        Args:
            chunk_ids: Unique identifiers for each document.
            documents: Document texts to index.

        Raises:
            ValueError: If chunk_ids and documents have different lengths.
        """
        if len(chunk_ids) != len(documents):
            raise ValueError(
                f"chunk_ids ({len(chunk_ids)}) and documents ({len(documents)}) "
                "must have the same length"
            )

        self._chunk_ids = list(chunk_ids)

        # Tokenize using our custom tokenizer for consistency
        corpus_tokens = bm25s.tokenize(
            documents,
            stopwords=None,
            stemmer=None,
            lower=True,
        )

        # Build index
        self._retriever = bm25s.BM25()
        self._retriever.index(corpus_tokens)

    def search(self, query: str, k: int = 10) -> list[BM25Result]:
        """Search the index for documents matching the query.

        Args:
            query: Search query string.
            k: Maximum number of results to return.

        Returns:
            List of BM25Result objects sorted by score (descending).
            Note: document field is None - fetch from LanceDB if needed.

        Raises:
            RuntimeError: If index has not been built.
        """
        if self._retriever is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        if not query.strip():
            return []

        # Tokenize query
        query_tokens = bm25s.tokenize(
            [query],
            stopwords=None,
            stemmer=None,
            lower=True,
        )

        # Handle empty tokenized query
        if len(query_tokens) == 0 or len(query_tokens[0]) == 0:
            return []

        # bm25s requires k <= corpus size
        effective_k = min(k, len(self._chunk_ids))
        if effective_k == 0:
            return []

        # Get top-k results
        # bm25s returns (indices, scores) arrays
        results, scores = self._retriever.retrieve(query_tokens, k=effective_k)

        # Convert to BM25Result objects
        output = []
        for idx, score in zip(results[0], scores[0], strict=True):
            if score > 0:
                output.append(
                    BM25Result(
                        chunk_id=self._chunk_ids[idx],
                        score=float(score),
                        document=None,
                    )
                )
        return output

    def add_documents(self, chunk_ids: list[str], documents: list[str]) -> None:
        """Add new documents to the index.

        Note: bm25s doesn't support incremental updates, so this rebuilds
        the entire index. For large indices, consider batching updates.

        Args:
            chunk_ids: Unique identifiers for new documents.
            documents: New document texts to add.

        Raises:
            ValueError: If chunk_ids and documents have different lengths.
            NotImplementedError: Always raised - use build_index instead.
        """
        raise NotImplementedError(
            "Incremental add not supported with bm25s. "
            "Collect all documents and call build_index() instead."
        )

    def save(self, path: Path) -> None:
        """Save the index to disk.

        Creates a directory with bm25s index files and chunk_ids.json.

        Args:
            path: File path (will create directory with same stem).
        """
        if self._retriever is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Create directory based on path stem
        save_dir = path.parent / path.stem
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save bm25s index
        self._retriever.save(str(save_dir))

        # Save chunk_ids separately
        with open(save_dir / "chunk_ids.json", "w") as f:
            json.dump(self._chunk_ids, f)

    @classmethod
    def load(cls, path: Path, mmap: bool = True) -> BM25Index:
        """Load an index from disk.

        Args:
            path: File path to load the index from.
            mmap: If True, use memory mapping for low RAM usage.

        Returns:
            BM25Index instance with loaded data.

        Raises:
            FileNotFoundError: If neither new nor legacy format exists.
        """
        # Try new directory format first
        save_dir = path.parent / path.stem
        if save_dir.exists() and (save_dir / "chunk_ids.json").exists():
            return cls._load_bm25s(save_dir, mmap=mmap)

        # Try legacy pickle format
        if path.exists():
            return cls._load_legacy(path)

        raise FileNotFoundError(f"No BM25 index found at {path} or {save_dir}")

    @classmethod
    def _load_bm25s(cls, save_dir: Path, mmap: bool = True) -> BM25Index:
        """Load bm25s format index."""
        index = cls()

        # Load with memory mapping for low RAM usage
        index._retriever = bm25s.BM25.load(str(save_dir), mmap=mmap)

        # Load chunk_ids
        with open(save_dir / "chunk_ids.json") as f:
            index._chunk_ids = json.load(f)

        return index

    @classmethod
    def _load_legacy(cls, path: Path) -> BM25Index:
        """Load legacy pickle format and convert to bm25s.

        This handles the old rank_bm25 pickle format for backward compatibility.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        chunk_ids = data["chunk_ids"]
        documents = data.get("documents", [])
        tokenized = data.get("tokenized_corpus", [])

        index = cls()
        index._chunk_ids = chunk_ids

        # Rebuild index using bm25s
        if documents:
            # Best case: we have original documents
            corpus_tokens = bm25s.tokenize(
                documents,
                stopwords=None,
                stemmer=None,
                lower=True,
            )
        elif tokenized:
            # Fallback: reconstruct from tokens (lossy but functional)
            # bm25s expects a Tokens object, so we create fake documents
            fake_docs = [" ".join(tokens) for tokens in tokenized]
            corpus_tokens = bm25s.tokenize(
                fake_docs,
                stopwords=None,
                stemmer=None,
                lower=True,
            )
        else:
            raise ValueError("Legacy index has neither documents nor tokenized_corpus")

        index._retriever = bm25s.BM25()
        index._retriever.index(corpus_tokens)

        return index

    def count(self) -> int:
        """Return the number of documents in the index."""
        return len(self._chunk_ids)

    def get_chunk_ids(self) -> list[str]:
        """Return all chunk IDs in the index."""
        return list(self._chunk_ids)
