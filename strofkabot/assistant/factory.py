"""Build Llumi's assistant, history search and usage log from config."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI

from strofkabot.assistant.core import Assistant
from strofkabot.assistant.style import load_examples
from strofkabot.assistant.usage import UsageLog
from strofkabot.config import (
    ASSISTANT_MAX_TOKENS,
    ASSISTANT_MAX_TOOL_ROUNDS,
    ASSISTANT_MODEL,
    ASSISTANT_REASONING_EFFORT,
    ASSISTANT_TIMEOUT_SECONDS,
    ASSISTANT_TOOL_TIMEOUT_SECONDS,
    HISTORY_SEARCH_K,
    HISTORY_SEARCH_MODE,
    HISTORY_SNIPPET_CHARS,
    OPENROUTER_BASE_URL,
    VOICE_EXAMPLES_FILE,
    VOICE_EXAMPLES_PER_REQUEST,
    WEB_SEARCH_ENGINE,
    WEB_SEARCH_MAX_USES,
    WEB_SEARCH_MODE,
)
from strofkabot.rag.embeddings import OpenRouterEmbeddingClient
from strofkabot.rag.search import HistorySearch


@dataclass
class AIParts:
    assistant: Assistant | None
    usage: UsageLog | None
    history: HistorySearch | None


def build_ai(db_path: Path, store_dir: Path, logger: logging.Logger) -> AIParts:
    """Wire the assistant from config and environment. No network calls here."""
    usage = UsageLog(db_path)
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        logger.warning("OPENROUTER_API_KEY not set: Llumi's AI is off")
        return AIParts(assistant=None, usage=usage, history=None)

    client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        timeout=ASSISTANT_TIMEOUT_SECONDS,
        max_retries=1,
        default_headers={"X-Title": "Llumi (Strofka Discord bot)"},
    )
    history = None
    if store_dir.exists():
        history = HistorySearch(
            store_dir, OpenRouterEmbeddingClient(api_key=key, on_usage=usage.add)
        )
    else:
        logger.warning("No history index at %s: server_history tool is off", store_dir)

    style_examples = load_examples(VOICE_EXAMPLES_FILE) if VOICE_EXAMPLES_PER_REQUEST > 0 else []
    assistant = Assistant(
        client=client,
        model=ASSISTANT_MODEL,
        history=history,
        on_usage=usage.add,
        reasoning_effort=ASSISTANT_REASONING_EFFORT,
        max_tokens=ASSISTANT_MAX_TOKENS,
        max_tool_rounds=ASSISTANT_MAX_TOOL_ROUNDS,
        timeout=ASSISTANT_TIMEOUT_SECONDS,
        tool_timeout=ASSISTANT_TOOL_TIMEOUT_SECONDS,
        web_mode=WEB_SEARCH_MODE,
        web_engine=WEB_SEARCH_ENGINE,
        web_max_uses=WEB_SEARCH_MAX_USES,
        history_k=HISTORY_SEARCH_K,
        history_mode=HISTORY_SEARCH_MODE,
        snippet_chars=HISTORY_SNIPPET_CHARS,
        style_examples=style_examples,
        style_examples_per_request=VOICE_EXAMPLES_PER_REQUEST,
    )
    logger.info(
        "AI assistant ready: model=%s effort=%s web=%s history=%s voice_examples=%d",
        ASSISTANT_MODEL,
        ASSISTANT_REASONING_EFFORT,
        WEB_SEARCH_MODE,
        HISTORY_SEARCH_MODE if history is not None else "off",
        len(style_examples),
    )
    return AIParts(assistant=assistant, usage=usage, history=history)
