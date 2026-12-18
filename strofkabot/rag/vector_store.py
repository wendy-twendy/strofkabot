"""LanceDB storage for conversation chunks (writes and housekeeping).

Searching lives in `strofkabot.rag.search`. This module only writes: it never loads
the whole table into memory (the production table is ~1.4 GB).
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import lancedb

from .search import TABLE_NAME, ensure_indexes

logger = logging.getLogger(__name__)


def _open_table(db, name: str):
    try:
        return db.open_table(name)
    except (FileNotFoundError, ValueError):
        return None


class VectorStore:
    """LanceDB-backed store for conversation chunks.

    Args:
        persist_dir: Directory for LanceDB persistence.
        collection_name: Name of the table.
    """

    def __init__(self, persist_dir: Path, collection_name: str = TABLE_NAME):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.persist_dir))
        self._table = _open_table(self._db, collection_name)

    def add_chunks(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        """Insert chunks; a chunk whose id already exists is replaced (upsert)."""
        if not chunk_ids:
            return
        if not (len(chunk_ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError(
                f"add_chunks length mismatch: ids={len(chunk_ids)} vectors={len(embeddings)} "
                f"documents={len(documents)} metadatas={len(metadatas)}"
            )
        records = [
            {"id": cid, "vector": vec, "document": doc, **meta}
            for cid, vec, doc, meta in zip(chunk_ids, embeddings, documents, metadatas, strict=True)
        ]
        if self._table is None:
            self._table = self._db.create_table(self.collection_name, data=records)
        else:
            (
                self._table.merge_insert("id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(records)
            )
        logger.debug("stored %d chunks in %s", len(records), self.collection_name)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if not chunk_ids or self._table is None:
            return
        quoted = ", ".join("'" + cid.replace("'", "''") + "'" for cid in chunk_ids)
        self._table.delete(f"id IN ({quoted})")
        logger.debug("deleted %d chunks", len(chunk_ids))

    def clear(self) -> None:
        if self._table is not None:
            self._db.drop_table(self.collection_name)
            self._table = None
        logger.info("cleared table %s", self.collection_name)

    def count(self) -> int:
        return 0 if self._table is None else self._table.count_rows()

    def maintain(self, *, vector_index_type: str = "IVF_PQ") -> dict:
        """Create missing indexes, fold new rows into them, compact small files.

        Safe to run while the bot searches: LanceDB writes new versions and readers
        keep using the version they opened until they refresh.
        """
        if self._table is None:
            return {"created": [], "optimized": False}
        created = ensure_indexes(self._table, vector_index_type=vector_index_type)
        self._table.optimize(cleanup_older_than=datetime.timedelta(days=7))
        return {"created": created, "optimized": True}
