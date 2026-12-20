"""Build Llumi's assistant, history search and usage log from config."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI

from strofkabot.assistant.core import Assistant
from strofkabot.assistant.history import HistorySearch
from strofkabot.assistant.usage import UsageLog
from strofkabot.config import (
    ASSISTANT_MAX_TOKENS,
    ASSISTANT_MAX_TOOL_ROUNDS,
    ASSISTANT_MODEL,
    ASSISTANT_REASONING_EFFORT,
    ASSISTANT_TIMEOUT_SECONDS,
    ASSISTANT_TOOL_TIMEOUT_SECONDS,
    HISTORY_SEARCH_K,
    HISTORY_SNIPPET_CHARS,
    OPENROUTER_BASE_URL,
    WEB_SEARCH_ENGINE,
    WEB_SEARCH_MAX_USES,
    WEB_SEARCH_MODE,
)


@dataclass
class AIParts:
    assistant: Assistant | None
    usage: UsageLog | None
    history: HistorySearch | None


def build_ai(db_path: Path, index_path: Path, logger: logging.Logger) -> AIParts:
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
    history = (
        HistorySearch(index_path, db_path) if (index_path.exists() or db_path.exists()) else None
    )
    if history is None:
        logger.warning("No history database at %s: server history tools are off", index_path)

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
        snippet_chars=HISTORY_SNIPPET_CHARS,
    )
    logger.info(
        "AI assistant ready: model=%s effort=%s web=%s history=%s",
        ASSISTANT_MODEL,
        ASSISTANT_REASONING_EFFORT,
        WEB_SEARCH_MODE,
        "fts5" if history is not None and history.available() else "pending",
    )
    return AIParts(assistant=assistant, usage=usage, history=history)
