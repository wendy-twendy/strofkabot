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
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CONTEXT_CHARS = 140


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


def pick(examples: list[StyleExample], k: int, seed: str) -> list[StyleExample]:
    """k examples chosen by the request id: different requests see different ones."""
    if k <= 0 or not examples:
        return []
    return random.Random(seed).sample(examples, min(k, len(examples)))


def render_examples(examples: list[StyleExample]) -> str:
    lines = []
    for ex in examples:
        context = " ".join(ex.context.split())
        if len(context) > CONTEXT_CHARS:
            context = context[: CONTEXT_CHARS - 1] + "…"
        reply = " / ".join(part.strip() for part in ex.reply.splitlines() if part.strip())
        lines.append(f'- to "{context}": {reply}' if context else f"- {reply}")
    return "\n".join(lines)
