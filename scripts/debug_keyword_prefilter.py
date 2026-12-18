"""Test keyword pre-filter approach for RAG search."""
import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import NICKNAMES_FILE, RAG_LLM_MODEL, RAG_VECTOR_STORE_DIR
from strofkabot.rag.embeddings import OpenRouterEmbeddingClient
from strofkabot.rag.llm_client import RAGLLMClient
from strofkabot.rag.pipeline import RAGPipeline
from strofkabot.rag.vector_store import SearchResult, VectorStore
from strofkabot.utils.nickname_loader import load_nicknames


def cosine_similarity(a, b) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


async def keyword_prefilter_search(keyword: str, question: str, top_k: int = 5):
    """Keyword pre-filter approach."""
    print(f"\n{'='*60}")
    print(f"KEYWORD PRE-FILTER APPROACH")
    print(f"Keyword: '{keyword}'")
    print(f"Question: '{question}'")
    print(f"{'='*60}\n")

    vs = VectorStore(persist_dir=RAG_VECTOR_STORE_DIR)
    embedding_client = OpenRouterEmbeddingClient()

    # Step 1: Find all chunks containing the keyword
    print("Step 1: Text search for keyword...")
    df = vs._table.to_pandas()
    mask = df["document"].str.lower().str.contains(keyword.lower(), regex=False)
    matching_df = df[mask]

    print(f"Found {len(matching_df)} chunks containing '{keyword}'")

    # Step 2: Get query embedding
    print("\nStep 2: Embedding question...")
    query_embedding = await embedding_client.embed_query(question)

    # Step 3: Compute similarities
    print("Step 3: Computing similarities...")

    results = []
    for _, row in matching_df.iterrows():
        chunk_embedding = row["vector"]
        similarity = cosine_similarity(query_embedding, chunk_embedding)
        metadata = {k: v for k, v in row.items() if k not in ("id", "vector", "document")}
        results.append(
            SearchResult(
                chunk_id=row["id"],
                document=row["document"],
                metadata=metadata,
                distance=1 - similarity,
            )
        )

    results.sort(key=lambda x: x.similarity, reverse=True)

    # Show ALL results to see where mentions rank
    print(f"\n{'='*60}")
    print(f"ALL {len(results)} RESULTS RANKED")
    print(f"{'='*60}")

    for i, r in enumerate(results, 1):
        doc_lower = r.document.lower()
        idx = doc_lower.find(keyword.lower())
        start = max(0, idx - 30)
        end = min(len(r.document), idx + len(keyword) + 80)
        context = r.document[start:end].replace('\n', ' ')

        # Check if this is a "mention" (sanjuni not in participants) vs "participant"
        is_participant = keyword.lower() in r.metadata.get('participant_ids', '').lower() or \
                        any(keyword.lower() in p.lower() for p in str(r.metadata.get('participant_ids', '')).split(','))

        # Actually check the participant names in the header
        header_end = r.document.find('\n\n')
        header = r.document[:header_end] if header_end > 0 else r.document[:200]
        is_participant = 'sanjuni' in header.lower()

        marker = "👤" if is_participant else "💬"  # participant vs mention

        print(f"{i:2}. [{marker}] sim={r.similarity:.4f} | {context}...")

    # Generate answer
    print(f"\n{'='*60}")
    print("ANSWER FROM TOP 5")
    print(f"{'='*60}")

    nicknames = load_nicknames(NICKNAMES_FILE)
    llm_client = RAGLLMClient(model=RAG_LLM_MODEL)
    pipeline = RAGPipeline(
        vector_store_dir=RAG_VECTOR_STORE_DIR,
        embedding_client=embedding_client,
        nicknames=nicknames,
        llm_client=llm_client,
    )

    context = pipeline._build_context(results[:top_k])
    answer, success, error = await pipeline._generate_answer(question, context)

    print(f"\n{answer}")


if __name__ == "__main__":
    keyword = sys.argv[1] if len(sys.argv) > 1 else "sanjuni"
    question = sys.argv[2] if len(sys.argv) > 2 else "What do you know about sanjuni"
    asyncio.run(keyword_prefilter_search(keyword, question))
