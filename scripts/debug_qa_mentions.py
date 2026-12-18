"""Debug script to find all chunks mentioning 'sanjuni' in text."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import RAG_VECTOR_STORE_DIR
from strofkabot.rag.vector_store import VectorStore


def find_mentions(search_term: str):
    """Find all chunks that mention a term in their text."""
    print(f"\n{'='*60}")
    print(f"Searching for chunks containing: '{search_term}'")
    print(f"{'='*60}\n")

    vs = VectorStore(persist_dir=RAG_VECTOR_STORE_DIR)

    print(f"Total chunks in vector store: {vs.count()}")

    # Get all documents and search for the term
    print(f"\nScanning all documents for '{search_term}'...")
    docs = vs.get_all_documents()

    matches = []
    for chunk_id, document in docs:
        if search_term.lower() in document.lower():
            matches.append((chunk_id, document))

    print(f"\nFound {len(matches)} chunks containing '{search_term}'\n")

    # Show first 10 matches
    for i, (chunk_id, doc) in enumerate(matches[:10], 1):
        # Find the context around the mention
        doc_lower = doc.lower()
        idx = doc_lower.find(search_term.lower())
        start = max(0, idx - 100)
        end = min(len(doc), idx + len(search_term) + 200)
        context = doc[start:end]

        print(f"[Match {i}] chunk_id: {chunk_id}")
        print(f"  Context: ...{context}...")
        print()

    if len(matches) > 10:
        print(f"... and {len(matches) - 10} more matches")

    return matches


if __name__ == "__main__":
    term = sys.argv[1] if len(sys.argv) > 1 else "sanjuni"
    find_mentions(term)
