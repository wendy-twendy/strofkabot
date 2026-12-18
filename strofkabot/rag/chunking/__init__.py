# Conversation-aware chunking module

"""Chunking module for conversation-aware message grouping.

Groups messages into conversations (reply chains + time windows) and formats
them as documents; very large conversations are split by size.
"""

from .conversation_grouper import ConversationGroup, ConversationGrouper

__all__ = [
    "ConversationGroup",
    "ConversationGrouper",
]

# Optional imports - add as they're implemented
try:
    from .chunk_formatter import ChunkFormatter, FormattedChunk

    __all__.extend(["ChunkFormatter", "FormattedChunk"])
except ImportError:
    pass
