"""Debug script to test !qa with verbose output."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import NICKNAMES_FILE, RAG_LLM_MODEL, RAG_VECTOR_STORE_DIR
from strofkabot.openrouter import OpenRouterClient
from strofkabot.rag.embeddings import OpenRouterEmbeddingClient
from strofkabot.rag.llm_client import RAGLLMClient
from strofkabot.rag.pipeline import RAGPipeline
from strofkabot.rag.query_rewriter import MemberInfo, rewrite_query
from strofkabot.utils.nickname_loader import load_nicknames


async def debug_qa(question: str):
    """Run QA query with verbose debug output."""
    print(f"\n{'='*60}")
    print(f"QUERY: {question}")
    print(f"{'='*60}\n")

    # Initialize pipeline
    embedding_client = OpenRouterEmbeddingClient()
    llm_client = RAGLLMClient(model=RAG_LLM_MODEL)
    nicknames = load_nicknames(NICKNAMES_FILE)

    pipeline = RAGPipeline(
        vector_store_dir=RAG_VECTOR_STORE_DIR,
        embedding_client=embedding_client,
        nicknames=nicknames,
        llm_client=llm_client,
    )

    print(f"Vector store chunks: {pipeline.vector_store.count()}")
    print(f"Nicknames loaded: {len(nicknames)}")

    # Check if query contains known nicknames
    print(f"\n--- NICKNAME RESOLUTION ---")
    found = pipeline.find_nicknames_in_text(question)
    print(f"Nicknames found in query: {found}")

    # Query rewriting
    print(f"\n--- QUERY REWRITING ---")
    openrouter = OpenRouterClient()
    members = [
        MemberInfo(
            author_id=author_id,
            display_name=nicks[0] if nicks else str(author_id),
            username=nicks[0] if nicks else str(author_id),
            nicknames=nicks,
        )
        for author_id, nicks in nicknames.items()
    ]

    rewritten = await rewrite_query(
        client=openrouter._client,
        question=question,
        members=members,
    )

    print(f"RAG queries: {rewritten.rag_queries}")
    print(f"Detected entities: {rewritten.detected_entities}")
    print(f"Resolved entity IDs: {rewritten.resolved_entity_ids}")
    print(f"Unresolved entities: {rewritten.unresolved_entities}")
    print(f"Retrieval strategy: {rewritten.retrieval_strategy}")

    # Search based on rewriting results
    print(f"\n--- SEARCH RESULTS ---")

    if rewritten.unresolved_entities:
        print(f"Using KEYWORD FILTER for: {rewritten.unresolved_entities}")
        results = await pipeline.keyword_filtered_search(
            query=rewritten.resolved_query or question,
            keywords=rewritten.unresolved_entities,
            k=5,
        )
    else:
        print("Using standard semantic search")
        results = await pipeline.semantic_search(question, k=5, auto_filter_participants=True)

    if not results:
        print("No results found!")
    else:
        for i, r in enumerate(results, 1):
            print(f"\n[Result {i}] Similarity: {r.similarity:.4f}")
            print(f"  Channel: {r.metadata.get('channel_name', '?')}")
            print(f"  Participants: {r.metadata.get('participant_ids', [])}")
            print(f"  Text preview: {r.document[:300]}...")

    # Generate answer
    print(f"\n{'='*60}")
    print("QA ANSWER")
    print(f"{'='*60}")

    if results:
        context = pipeline._build_context(results)
        answer, success, error = await pipeline._generate_answer(
            rewritten.resolved_query or question,
            context
        )
        print(f"\nSuccess: {success}")
        print(f"\nAnswer:\n{answer}")
    else:
        print("No results to generate answer from.")


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "What do you know about sanjuni"
    asyncio.run(debug_qa(question))
