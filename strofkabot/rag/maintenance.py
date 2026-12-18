"""History index housekeeping, run by hand on the server.

    python -m strofkabot.rag.maintenance status
    python -m strofkabot.rag.maintenance indexes [--vector-index IVF_PQ]

`indexes` compacts the table's small files and creates any missing search index
(full-text, filters, vector). The first run on the full history takes a few
minutes and ~1-2 GB of memory; later runs only fold in new rows. Run it while the
bot is stopped, or at least not indexing, to avoid two writers at once.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import lancedb

from strofkabot.config import RAG_VECTOR_STORE_DIR, VECTOR_INDEX_TYPE
from strofkabot.rag.search import TABLE_NAME
from strofkabot.rag.vector_store import VectorStore


def _dir_size(path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def status() -> int:
    if not RAG_VECTOR_STORE_DIR.exists():
        print(f"no history index at {RAG_VECTOR_STORE_DIR}")
        return 1
    table = lancedb.connect(str(RAG_VECTOR_STORE_DIR)).open_table(TABLE_NAME)
    stats = table.stats()
    frags = stats.get("fragment_stats", {})
    print(f"rows: {stats.get('num_rows', 0):,} (deleted {stats.get('num_deleted_rows', 0):,})")
    print(f"version: {table.version}")
    print(f"fragments: {frags.get('num_fragments')} ({frags.get('num_small_fragments')} small)")
    for idx in table.list_indices():
        print(
            f"index: {idx.name} on {list(idx.columns)} ({idx.index_type}), "
            f"{idx.num_indexed_rows:,} rows indexed, {idx.num_unindexed_rows:,} not yet"
        )
    print(f"disk: {_dir_size(RAG_VECTOR_STORE_DIR) / 1e9:.2f} GB")
    return 0


def indexes(vector_index_type: str) -> int:
    started = time.monotonic()
    store = VectorStore(RAG_VECTOR_STORE_DIR)
    if store.count() == 0:
        print("history index is empty; nothing to do")
        return 1
    result = store.maintain(vector_index_type=vector_index_type)
    print(
        f"created: {result['created'] or 'nothing new'}; compacted in {time.monotonic() - started:.0f}s"
    )
    return status()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="rows, fragments, indexes, disk size")
    p = sub.add_parser("indexes", help="compact and create missing indexes")
    p.add_argument(
        "--vector-index", default=VECTOR_INDEX_TYPE, help="IVF_PQ (default), IVF_HNSW_SQ, IVF_FLAT"
    )
    args = parser.parse_args(argv)
    if args.command == "status":
        return status()
    return indexes(args.vector_index)


if __name__ == "__main__":
    sys.exit(main())
