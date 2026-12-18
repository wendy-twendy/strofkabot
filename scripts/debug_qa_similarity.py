"""Debug script to check similarity scores of all sanjuni-containing chunks."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import RAG_VECTOR_STORE_DIR
from strofkabot.rag.embeddings import OpenRouterEmbeddingClient
from strofkabot.rag.vector_store import VectorStore


async def check_similarities(search_term: str, query: str):
    """Check similarity scores of chunks containing a term."""
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print(f"Finding chunks containing: '{search_term}'")
    print(f"{'='*60}\n")

    vs = VectorStore(persist_dir=RAG_VECTOR_STORE_DIR)
    embedding_client = OpenRouterEmbeddingClient()

    # Get query embedding
    print("Generating query embedding...")
    query_embedding = await embedding_client.embed_query(query)

    # Find all chunks containing the term
    docs = vs.get_all_documents()
    matching_chunks = []
    for chunk_id, document in docs:
        if search_term.lower() in document.lower():
            matching_chunks.append(chunk_id)

    print(f"Found {len(matching_chunks)} chunks containing '{search_term}'")

    # Get embeddings and calculate similarities for matching chunks
    print("\nCalculating similarities for matching chunks...")

    # Use vector store search with high k to get all results
    results = vs.search(query_embedding=query_embedding, k=100)

    # Filter to only matching chunks and show their scores
    matching_results = [(r.chunk_id, r.similarity, r.document) for r in results if r.chunk_id in matching_chunks]

    print(f"\n{len(matching_results)} of {len(matching_chunks)} sanjuni-chunks appeared in top 100 results:\n")

    for i, (chunk_id, sim, doc) in enumerate(sorted(matching_results, key=lambda x: x[1], reverse=True), 1):
        # Get context around the mention
        doc_lower = doc.lower()
        idx = doc_lower.find(search_term.lower())
        start = max(0, idx - 50)
        end = min(len(doc), idx + len(search_term) + 100)
        context = doc[start:end].replace('\n', ' ')

        print(f"[{i}] Similarity: {sim:.4f}")
        print(f"    ...{context}...")
        print()

    # Check which matching chunks are NOT in top 100
    result_chunk_ids = {r.chunk_id for r in results}
    missing = [cid for cid in matching_chunks if cid not in result_chunk_ids]
    if missing:
        print(f"\n{len(missing)} sanjuni-chunks NOT in top 100 results:")
        for cid in missing[:5]:
            chunk = vs.get_chunk(cid)
            if chunk:
                doc_lower = chunk['document'].lower()
                idx = doc_lower.find(search_term.lower())
                start = max(0, idx - 50)
                end = min(len(chunk['document']), idx + len(search_term) + 100)
                context = chunk['document'][start:end].replace('\n', ' ')
                print(f"  - {cid}: ...{context}...")


if __name__ == "__main__":
    term = "sanjuni"
    query = sys.argv[1] if len(sys.argv) > 1 else "What do you know about sanjuni"
    asyncio.run(check_similarities(term, query))
