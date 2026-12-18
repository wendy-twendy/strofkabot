"""Search over the server's message history.

- chunking/: groups messages into conversations and formats them as documents
- embeddings.py: OpenRouter embeddings (google/gemini-embedding-001, 3072 dims)
- ingestion.py: builds and incrementally updates the LanceDB table
- vector_store.py: writes rows and keeps the search indexes up to date
- search.py: hybrid (meaning + exact words) search with people/date/channel filters
"""
