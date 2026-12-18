"""Test query rewriter entity detection."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from strofkabot.config import NICKNAMES_FILE
from strofkabot.openrouter import OpenRouterClient
from strofkabot.rag.query_rewriter import MemberInfo, rewrite_query
from strofkabot.utils.nickname_loader import load_nicknames


async def test_rewrite(question: str):
    """Test query rewriting for a question."""
    print(f"\nQuery: '{question}'\n")

    client = OpenRouterClient()
    nicknames = load_nicknames(NICKNAMES_FILE)

    # Build member list from nicknames
    members = [
        MemberInfo(
            author_id=author_id,
            display_name=nicks[0] if nicks else str(author_id),
            username=nicks[0] if nicks else str(author_id),
            nicknames=nicks,
        )
        for author_id, nicks in nicknames.items()
    ]

    result = await rewrite_query(
        client=client._client,
        question=question,
        members=members,
    )

    print(f"Original query: {result.original_query}")
    print(f"Resolved query: {result.resolved_query}")
    print(f"RAG queries: {result.rag_queries}")
    print(f"Detected entities: {result.detected_entities}")
    print(f"Resolved entity IDs: {result.resolved_entity_ids}")
    print(f"Unresolved entities: {result.unresolved_entities}")
    print(f"Retrieval strategy: {result.retrieval_strategy}")
    print(f"Excluded entities: {result.excluded_entities}")
    print(f"Temporal filter: {result.temporal_filter}")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What do you know about sanjuni"
    asyncio.run(test_rewrite(q))
