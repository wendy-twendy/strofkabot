"""Configuration constants for the Strofkabot Discord bot."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Settings in .env (keys, LLUMI_MODEL) must be visible before the values below are read.
load_dotenv()

# Discord configuration
GUILD_ID = 413619835096924160
PREDICTIONS_CHANNEL_ID = 1458523811824537621

# File paths
DATABASE_FILE_LOCATION = Path(__file__).parent.parent / "data" / "db.sqlite3"
ARTAN_QUOTES_PATH = Path(__file__).parent.parent / "data" / "artan_quotes.yaml"
NICKNAMES_FILE = Path(__file__).parent.parent / "data" / "nicknames.yaml"
ATTACHMENTS_DIR = Path(__file__).parent.parent / "data" / "attachments"

# Message filtering
REACT_COUNT_THRESHOLD = 4

# Image processing settings
IMAGE_MAX_SIZE_BYTES = 1024 * 1024  # 1 MB
IMAGE_QUALITY_START = 80
IMAGE_QUALITY_MIN = 30

DISCORD_MAX_MESSAGE_LENGTH = 2000

# ---------------------------------------------------------------------------
# AI assistant (Llumi). Design: one model call with tools; see
# strofkabot/assistant/. All models go through OpenRouter.
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Main model: Gemini Helium (owner's choice 2026-12-18; half Neon's price). Also tested
# 2026-12: google/gemini-4-neon, x-ai/grok-4.7.
# LLUMI_MODEL in .env overrides it, so switching needs only a restart.
ASSISTANT_MODEL = os.getenv("LLUMI_MODEL") or "google/gemini-helium"
# Both candidates always think; "low" is their minimum and keeps banter fast.
ASSISTANT_REASONING_EFFORT = "medium"  # low gave flat, generic jokes
ASSISTANT_MAX_TOKENS = 4000  # includes thinking tokens on most providers
ASSISTANT_MAX_TOOL_ROUNDS = 4
ASSISTANT_TIMEOUT_SECONDS = 60
ASSISTANT_TOOL_TIMEOUT_SECONDS = 25
# Web search: "server_tool" = OpenRouter's openrouter:web_search tool (model decides,
# provider-native engine); "plugin" = our own web_search tool that makes one search
# call with OpenRouter's web plugin.
WEB_SEARCH_MODE = os.getenv("LLUMI_WEB_SEARCH") or "server_tool"
WEB_SEARCH_ENGINE = "native"
WEB_SEARCH_MAX_USES = 3

# What the assistant sees of the channel.
CONTEXT_WINDOW_MINUTES = 120  # recent chat older than this is not shown
CONTEXT_MAX_MESSAGES = 20
CONTEXT_GAP_MINUTES = 30  # stop at a pause longer than this
REPLY_CHAIN_DEPTH = 3  # how far up a reply chain to follow (any age)
MAX_IMAGES_PER_QUESTION = 4
QUESTION_MAX_CHARS = 20000

# Top past Llumi replies people loved, a different few per request as tone examples.
# Private file on the server only (server chat content); without it there are none.
VOICE_EXAMPLES_FILE = Path(__file__).parent.parent / "data" / "voice_examples.jsonl"
VOICE_EXAMPLES_PER_REQUEST = 4

# Warnings (out of credits etc.) go to this channel, at most once a day.
ALERT_CHANNEL_NAME = "strofka-bot"

# ---------------------------------------------------------------------------
# Server-history search (strofkabot/rag/)
# ---------------------------------------------------------------------------
RAG_VECTOR_STORE_DIR = Path(__file__).parent.parent / "data" / "vector_store"
RAG_EMBEDDING_MODEL = "google/gemini-embedding-001"
HISTORY_SEARCH_K = 8  # conversations returned to the model per search
# Long conversations are trimmed to their best part: the top 3 results get this many
# characters, the rest half; read_conversation shows the whole piece.
HISTORY_SNIPPET_CHARS = 1200
# "text": word search, and the model retries with other words itself. "hybrid" adds
# meaning (embedding) search at half weight. In the 2026-12-18 search check, with the
# model doing its own retries, text found the right conversation for 78% of questions
# in 8 s on average, hybrid for 72% in 12.6 s. New history still gets embeddings, so
# LLUMI_HISTORY_SEARCH=hybrid in .env switches back with a restart.
HISTORY_SEARCH_MODE = os.getenv("LLUMI_HISTORY_SEARCH") or "text"
HISTORY_INDEX_INTERVAL_MINUTES = 60
HISTORY_INDEX_SETTLE_MINUTES = 60  # conversations younger than this wait for the next run
VECTOR_INDEX_TYPE = "IVF_PQ"
