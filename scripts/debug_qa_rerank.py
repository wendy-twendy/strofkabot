"""Test if larger retrieval + reranking helps find mention chunks."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import RAG_VECTOR_STORE_DIR
from strofkabot.rag.embeddings import OpenRouterEmbeddingClient
from strofkabot.rag.reranker import SimpleReranker
from strofkabot.rag.vector_store import VectorStore


async def test_rerank_approach(search_term: str, query: str):
    """Test large retrieval + reranking approach."""
    print(f"\n{'='*60}")
    print(f"Query: '{query}'")
    print(f"Search term: '{search_term}'")
    print(f"{'='*60}\n")

    vs = VectorStore(persist_dir=RAG_VECTOR_STORE_DIR)
    embedding_client = OpenRouterEmbeddingClient()
    reranker = SimpleReranker()

    # Get query embedding
    print("Generating query embedding...")
    query_embedding = await embedding_client.embed_query(query)

    # Find all chunks containing the term (ground truth)
    docs = vs.get_all_documents()
    target_chunks = set()
    for chunk_id, document in docs:
        if search_term.lower() in document.lower():
            target_chunks.add(chunk_id)
    print(f"Ground truth: {len(target_chunks)} chunks contain '{search_term}'")

    # Test different retrieval sizes
    for initial_k in [100, 300, 500, 1000]:
        print(f"\n--- Retrieve top {initial_k}, then rerank to top 10 ---")

        # Get candidates
        results = vs.search(query_embedding=query_embedding, k=initial_k)

        # Count how many target chunks are in candidates
        candidate_ids = {r.chunk_id for r in results}
        found_in_candidates = len(target_chunks & candidate_ids)
        print(f"Target chunks in top {initial_k} candidates: {found_in_candidates}/{len(target_chunks)}")

        # Apply SimpleReranker (keyword boosting)
        reranked = await reranker.rerank(query, results, top_k=10)

        # Count target chunks in top 10 after reranking
        top10_ids = {r.chunk_id for r in reranked}
        found_in_top10 = len(target_chunks & top10_ids)
        print(f"Target chunks in top 10 after rerank: {found_in_top10}/{len(target_chunks)}")

        # Show top 10 results
        print("\nTop 10 after reranking:")
        for i, r in enumerate(reranked, 1):
            has_term = "✓" if search_term.lower() in r.document.lower() else "✗"
            preview = r.document[:80].replace('\n', ' ')
            print(f"  {i}. [{has_term}] sim={r.similarity:.3f} {preview}...")


if __name__ == "__main__":
    term = "sanjuni"
    query = sys.argv[1] if len(sys.argv) > 1 else "What do you know about sanjuni"
    asyncio.run(test_rerank_approach(term, query))
