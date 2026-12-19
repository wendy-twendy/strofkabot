"""Real server lines people laughed at, shown a few at a time as tone examples.

The pool lives in a private file on the server (data/voice_examples.jsonl, one
{"context": ..., "reply": ...} per line) and never in the repository: these are
members' real messages. Each request shows a different handful, so Llumi picks up
the attitude without leaning on, or repeating, any one line.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path

from strofkabot.rag.search import fold

logger = logging.getLogger(__name__)

CONTEXT_CHARS = 140
_CUSTOM_EMOJI_RE = re.compile(r":[a-zA-Z0-9_+-]{2,32}:")
_UNICODE_EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")
_SPOILER_RE = re.compile(r"\|\|")
_WORD_RE = re.compile(r"[a-z0-9]{4,}")
_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "being",
        "could",
        "does",
        "dont",
        "even",
        "from",
        "have",
        "here",
        "just",
        "know",
        "like",
        "make",
        "more",
        "much",
        "need",
        "only",
        "other",
        "over",
        "people",
        "really",
        "said",
        "same",
        "should",
        "some",
        "still",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "think",
        "this",
        "time",
        "very",
        "want",
        "were",
        "what",
        "when",
        "where",
        "which",
        "will",
        "with",
        "would",
        "your",
        "asnje",
        "atje",
        "bere",
        "cfare",
        "cila",
        "cili",
        "dhe",
        "dicka",
        "dikush",
        "duhet",
        "edhe",
        "eshte",
        "fare",
        "gjithe",
        "ishte",
        "jane",
        "jemi",
        "jeni",
        "kane",
        "kemi",
        "keni",
        "kete",
        "keto",
        "ketu",
        "kush",
        "mendoj",
        "mendon",
        "mire",
        "mund",
        "nese",
        "njeri",
        "njeriu",
        "pastaj",
        "prap",
        "prape",
        "sepse",
        "shume",
        "sikur",
        "tani",
        "tjeter",
        "vetem",
    }
)


@dataclass(frozen=True)
class StyleExample:
    context: str  # the message that was answered ("" if unknown)
    reply: str  # the line people laughed at


def load_examples(path: Path) -> list[StyleExample]:
    """The example pool, or [] if the file is missing or unreadable."""
    if not path.exists():
        return []
    examples = []
    try:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                reply = str(row["reply"]).strip()
            except (ValueError, KeyError, TypeError):
                logger.warning("voice example line %d in %s is not valid; skipped", number, path)
                continue
            if reply:
                examples.append(StyleExample(str(row.get("context") or "").strip(), reply))
    except OSError as exc:
        logger.warning("voice examples not read from %s: %s", path, exc)
        return []
    return examples


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(fold(text)) if w not in _STOPWORDS}


def pick(
    examples: list[StyleExample], k: int, seed: str, *, avoid_text: str = ""
) -> list[StyleExample]:
    """k examples chosen by the request id, preferring topics disjoint from avoid_text."""
    if k <= 0 or not examples:
        return []
    n = min(k, len(examples))
    rng = random.Random(seed)
    avoid = _content_words(avoid_text) if avoid_text else set()
    if not avoid:
        return rng.sample(examples, n)
    disjoint = [ex for ex in examples if not (_content_words(f"{ex.context} {ex.reply}") & avoid)]
    if len(disjoint) >= n:
        return rng.sample(disjoint, n)
    overlapping = [ex for ex in examples if ex not in set(disjoint)]
    return rng.sample(disjoint, len(disjoint)) + rng.sample(overlapping, n - len(disjoint))


def _clean_example_text(text: str) -> str:
    text = _CUSTOM_EMOJI_RE.sub("", text)
    text = _UNICODE_EMOJI_RE.sub("", text)
    text = _SPOILER_RE.sub("", text)
    return " ".join(text.split())


def render_examples(examples: list[StyleExample]) -> str:
    lines = []
    for ex in examples:
        context = _clean_example_text(ex.context)
        if len(context) > CONTEXT_CHARS:
            context = context[: CONTEXT_CHARS - 1] + "…"
        reply_parts = [
            cleaned for part in ex.reply.splitlines() if (cleaned := _clean_example_text(part))
        ]
        reply = " / ".join(reply_parts)
        if not reply:
            continue
        lines.append(f'- to "{context}": {reply}' if context else f"- {reply}")
    return "\n".join(lines)
