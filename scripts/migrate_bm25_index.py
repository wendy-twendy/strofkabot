#!/usr/bin/env python3
"""Migrate BM25 index from rank_bm25 pickle format to bm25s format.

This script converts the old pickle-based BM25 index to the new
memory-efficient bm25s format with memory mapping support.

Usage:
    .venv/bin/python scripts/migrate_bm25_index.py [--input PATH] [--dry-run]

The script will:
1. Load the existing pickle index (with full documents)
2. Build a new bm25s index
3. Save in the new directory format
4. Optionally delete the old pickle file
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.rag.bm25_index import BM25Index


def main():
    parser = argparse.ArgumentParser(
        description="Migrate BM25 index from pickle to bm25s format"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/vector_store/bm25_index.pkl"),
        help="Path to old pickle index (default: data/vector_store/bm25_index.pkl)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )
    args = parser.parse_args()

    old_path: Path = args.input
    new_dir = old_path.parent / old_path.stem

    print(f"Migration: {old_path} -> {new_dir}/")
    print()

    # Check if old format exists
    if not old_path.exists():
        print(f"ERROR: Old index not found at {old_path}")
        return 1

    # Check if already migrated
    if new_dir.exists() and (new_dir / "chunk_ids.json").exists():
        print(f"Index already migrated to {new_dir}/")
        print("To re-migrate, delete the directory first.")
        return 0

    # Load old format
    print(f"Loading old pickle index from {old_path}...")
    with open(old_path, "rb") as f:
        data = pickle.load(f)

    chunk_ids = data["chunk_ids"]
    documents = data.get("documents", [])
    tokenized = data.get("tokenized_corpus", [])

    print(f"  Documents: {len(chunk_ids)}")
    print(f"  Has full documents: {bool(documents)}")
    print(f"  Has tokenized corpus: {bool(tokenized)}")
    print()

    if args.dry_run:
        print("DRY RUN - would create:")
        print(f"  {new_dir}/")
        print(f"  {new_dir}/chunk_ids.json")
        print(f"  {new_dir}/*.npy (bm25s index files)")
        print()
        print("To perform migration, run without --dry-run")
        return 0

    # Build new index
    print("Building new bm25s index...")
    index = BM25Index()

    if documents:
        index.build_index(chunk_ids, documents)
    elif tokenized:
        # Reconstruct from tokens (lossy)
        print("  WARNING: No documents found, reconstructing from tokens")
        fake_docs = [" ".join(tokens) for tokens in tokenized]
        index.build_index(chunk_ids, fake_docs)
    else:
        print("ERROR: No documents or tokenized corpus found")
        return 1

    # Save new format
    print(f"Saving new index to {new_dir}/...")
    index.save(old_path)

    print()
    print("Migration complete!")
    print()
    print(f"New index saved to: {new_dir}/")
    print(f"Old pickle file: {old_path}")
    print()
    print("You can safely delete the old .pkl file after verifying the new index works:")
    print(f"  rm {old_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
