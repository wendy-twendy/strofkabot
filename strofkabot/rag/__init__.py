"""Search over the server's message history.

- chunking/: groups messages into conversations and formats them as documents
- embeddings.py: OpenRouter embeddings (google/gemini-embedding-001, 3072 dims)
- ingestion.py: builds and incrementally updates the LanceDB table
- vector_store.py: writes rows and keeps the search indexes up to date
- search.py: hybrid (meaning + exact words) search with people/date/channel filters
"""

import os

# LanceDB's Rust layer logs warnings (deprecations, old file-format notes) on every
# query and index update. Keep only errors in the bot's journal. Must be set before
# lancedb is first imported; every lancedb import in the bot goes through this package.
os.environ.setdefault("LANCEDB_LOG", "error")
