"""Record every AI call (model, tokens, cost, seconds) in the bot's SQLite database.

One row per API call in table `ai_calls`. Rows never contain message text: only
counts, ids, model names and short error kinds.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    ok INTEGER NOT NULL,
    seconds REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    web_searches INTEGER NOT NULL DEFAULT 0,
    tools TEXT NOT NULL DEFAULT '',
    trigger TEXT NOT NULL DEFAULT '',
    channel_id INTEGER,
    request_id TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_ai_calls_at ON ai_calls(at);
CREATE TABLE IF NOT EXISTS bot_alerts (
    kind TEXT PRIMARY KEY,
    last_sent TEXT NOT NULL
);
"""


@dataclass
class CallRecord:
    """One AI API call.

    kind: "question" (one row per answered message: total seconds, tools, outcome;
        no cost, so costs are never double counted), "answer" (one model round),
        "query_embedding" (history search), "index_embedding" (indexing new history),
        "web_search" (fallback search call). Calls made for one question share
        request_id with its "question" row.
    """

    kind: str
    model: str
    ok: bool
    seconds: float
    prompt_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    web_searches: int = 0
    tools: str = ""
    trigger: str = ""
    channel_id: int | None = None
    request_id: str | None = None
    error: str | None = None
    at: str = field(default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat())


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    value = getattr(obj, name, None)
    if value is None:
        extra = getattr(obj, "model_extra", None) or {}
        value = extra.get(name, default)
    return default if value is None else value


def usage_fields(usage: Any) -> dict:
    """Pull token counts and cost out of an OpenRouter `usage` object.

    OpenRouter always returns usage; `cost` is in credits (1 credit = 1 USD).
    """
    prompt_details = _get(usage, "prompt_tokens_details")
    completion_details = _get(usage, "completion_tokens_details")
    server_tools = _get(usage, "server_tool_use_details") or _get(usage, "server_tool_use")
    cost = _get(usage, "cost")
    return {
        "prompt_tokens": int(_get(usage, "prompt_tokens", 0) or 0),
        "cached_tokens": int(_get(prompt_details, "cached_tokens", 0) or 0),
        "reasoning_tokens": int(_get(completion_details, "reasoning_tokens", 0) or 0),
        "completion_tokens": int(_get(usage, "completion_tokens", 0) or 0),
        "cost_usd": float(cost) if cost is not None else None,
        "web_searches": int(_get(server_tools, "web_search_requests", 0) or 0),
    }


class UsageLog:
    """Async writer/reader for the `ai_calls` table."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._ready = False
        self._lock = asyncio.Lock()
        self._pending: set[asyncio.Task] = set()

    @contextlib.asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        async with aiosqlite.connect(self.db_path, timeout=30) as conn:
            await conn.execute("PRAGMA busy_timeout=30000")
            yield conn

    async def initialize(self) -> None:
        async with self._lock:
            if self._ready:
                return
            async with self._connect() as conn:
                await conn.executescript(_SCHEMA)
                await conn.commit()
            self._ready = True

    async def write(self, record: CallRecord) -> None:
        await self.initialize()
        row = asdict(record)
        row["ok"] = int(record.ok)
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        async with self._connect() as conn:
            await conn.execute(
                f"INSERT INTO ai_calls ({cols}) VALUES ({marks})", list(row.values())
            )
            await conn.commit()

    def add(self, record: CallRecord) -> None:
        """Fire-and-forget write; failures are logged, never raised to the caller."""
        task = asyncio.create_task(self._safe_write(record))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _safe_write(self, record: CallRecord) -> None:
        try:
            await self.write(record)
        except Exception:
            logger.exception("could not record AI call kind=%s model=%s", record.kind, record.model)

    async def flush(self) -> None:
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    async def claim_alert(self, kind: str, every: datetime.timedelta) -> bool:
        """True (and remember now) if alert `kind` was not sent within `every`.

        Stored in the database so restarts don't re-send the same warning.
        """
        await self.initialize()
        now = datetime.datetime.now(datetime.UTC)
        threshold = (now - every).isoformat()
        async with self._connect() as conn:
            cursor = await conn.execute(
                """INSERT INTO bot_alerts (kind, last_sent) VALUES (?, ?)
                   ON CONFLICT(kind) DO UPDATE SET last_sent = excluded.last_sent
                   WHERE bot_alerts.last_sent < ?""",
                (kind, now.isoformat(), threshold),
            )
            await conn.commit()
            return cursor.rowcount > 0

    async def summary(self, since: datetime.datetime) -> dict:
        """Totals since a moment, overall and per kind/model."""
        await self.initialize()
        since_s = since.isoformat()
        async with self._connect() as conn:
            conn.row_factory = aiosqlite.Row
            total = await (
                await conn.execute(
                    """SELECT SUM(kind != 'question') AS calls,
                              SUM(kind != 'question' AND ok = 0) AS failures,
                              COALESCE(SUM(cost_usd), 0) AS cost,
                              COALESCE(SUM(web_searches), 0) AS web_searches
                       FROM ai_calls WHERE at >= ?""",
                    (since_s,),
                )
            ).fetchone()
            questions = await (
                await conn.execute(
                    """SELECT COUNT(*) AS n, SUM(ok = 0) AS failed,
                              AVG(seconds) AS avg_seconds
                       FROM ai_calls WHERE at >= ? AND kind = 'question'""",
                    (since_s,),
                )
            ).fetchone()
            per_model = await (
                await conn.execute(
                    """SELECT kind, model, COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS cost,
                              SUM(ok = 0) AS failures
                       FROM ai_calls WHERE at >= ? AND kind != 'question'
                       GROUP BY kind, model ORDER BY cost DESC""",
                    (since_s,),
                )
            ).fetchall()
            tools = await (
                await conn.execute(
                    """SELECT tools FROM ai_calls
                       WHERE at >= ? AND kind = 'question' AND tools != ''""",
                    (since_s,),
                )
            ).fetchall()
            errors = await (
                await conn.execute(
                    """SELECT error, COUNT(*) AS n FROM ai_calls
                       WHERE at >= ? AND ok = 0 GROUP BY error ORDER BY n DESC LIMIT 5""",
                    (since_s,),
                )
            ).fetchall()
        tool_counts: dict[str, int] = {}
        for row in tools:
            for name in row["tools"].split(","):
                if name:
                    tool_counts[name] = tool_counts.get(name, 0) + 1
        return {
            "calls": total["calls"] or 0,
            "failures": total["failures"] or 0,
            "cost_usd": float(total["cost"] or 0),
            "web_searches": total["web_searches"] or 0,
            "questions": questions["n"] or 0,
            "failed_questions": questions["failed"] or 0,
            "avg_question_seconds": float(questions["avg_seconds"] or 0),
            "per_model": [dict(r) for r in per_model],
            "tools": tool_counts,
            "errors": [dict(r) for r in errors],
        }
