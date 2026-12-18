"""Tools the assistant can call: server_history, read_link, web_search."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import re
import time
from collections.abc import Callable

from openai import AsyncOpenAI

from strofkabot.assistant.members import MemberDirectory
from strofkabot.assistant.usage import CallRecord, usage_fields
from strofkabot.rag.search import HistoryHit, HistorySearch, SearchFilters, focus_snippet
from strofkabot.url_extractor import LinkError, fetch_page_text

logger = logging.getLogger(__name__)

READ_LINK_MAX_CHARS = 6000
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

SERVER_HISTORY_SPEC = {
    "type": "function",
    "function": {
        "name": "server_history",
        "description": (
            "Search the Strofka server's message history, from 2018 until a day or two ago. "
            "It matches words, names and nicknames (accents and case don't matter), not "
            "meaning: search with the words people would actually have typed, and if a "
            "search misses, try other words, spellings or slang. Use for: who said what, "
            "when something happened, what a member thinks about something, old jokes and "
            "events on the server."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 3,
                    "description": (
                        "1-3 short searches in the words people would have typed, e.g. one "
                        "Albanian and one English, or a topic plus key slang."
                    ),
                },
                "people": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Names or nicknames of members the question is about. Results are "
                        "limited to conversations they took part in or were mentioned in."
                    ),
                },
                "after": {"type": "string", "description": "Only after this date, YYYY-MM-DD."},
                "before": {"type": "string", "description": "Only before this date, YYYY-MM-DD."},
                "channel": {"type": "string", "description": "Part of a channel name, optional."},
            },
            "required": ["queries"],
        },
    },
}

READ_LINK_SPEC = {
    "type": "function",
    "function": {
        "name": "read_link",
        "description": "Fetch a web page and return its main text.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Full http(s) URL."}},
            "required": ["url"],
        },
    },
}

WEB_SEARCH_FUNCTION_SPEC = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for current or checkable facts (news, prices, sports, people, "
            "releases). Returns key findings with dates and source links."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for."}},
            "required": ["query"],
        },
    },
}


def web_search_server_tool(engine: str, max_uses: int) -> dict:
    """OpenRouter server-side search: the model decides when to search, OpenRouter runs it."""
    return {
        "type": "openrouter:web_search",
        "parameters": {"engine": engine, "max_uses": max_uses},
    }


def tool_specs(
    web_mode: str, web_engine: str, web_max_uses: int, history_available: bool
) -> list[dict]:
    specs: list[dict] = []
    if history_available:
        specs.append(SERVER_HISTORY_SPEC)
    specs.append(READ_LINK_SPEC)
    if web_mode == "server_tool":
        specs.append(web_search_server_tool(web_engine, web_max_uses))
    elif web_mode == "plugin":
        specs.append(WEB_SEARCH_FUNCTION_SPEC)
    return specs


def _parse_date(value: str | None) -> datetime.date | None:
    if not value:
        return None
    value = value.strip()
    for fmt, size in (("%Y-%m-%d", 10), ("%Y-%m", 7), ("%Y", 4)):
        try:
            return datetime.datetime.strptime(value[:size], fmt).date()
        except ValueError:
            continue
    return None


def format_hits(
    hits: list[HistoryHit], members: MemberDirectory, terms: list[str], snippet_chars: int
) -> str:
    blocks = []
    for i, hit in enumerate(hits, 1):
        try:
            start = datetime.datetime.fromisoformat(hit.start_time)
            when = start.strftime("%Y-%m-%d %H:%M")
        except ValueError:
            when = hit.start_time[:16]
        people = ", ".join(members.name_of(pid) for pid in hit.participant_ids[:8])
        body_lines = [
            line
            for line in hit.document.split("\n")
            if not line.startswith("[Channel:") and not line.startswith("[Participants:")
        ]
        body = members.readable("\n".join(body_lines).strip())
        body = focus_snippet(body, terms, max_chars=snippet_chars)
        block = [f"[{i}] {when} UTC · #{hit.channel_name} · {people}"]
        if hit.previous_context:
            block.append(
                "(just before: " + members.readable(hit.previous_context).replace("\n", " / ") + ")"
            )
        block.append(body)
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


class ToolRunner:
    """Executes tool calls for one question."""

    def __init__(
        self,
        *,
        history: HistorySearch | None,
        members: MemberDirectory,
        client: AsyncOpenAI,
        model: str,
        on_usage: Callable[[CallRecord], None] | None,
        request_id: str,
        history_k: int,
        snippet_chars: int,
        web_engine: str,
        timeout: float,
        history_mode: str = "text",
    ):
        self.history = history
        self.members = members
        self.client = client
        self.model = model
        self.on_usage = on_usage
        self.request_id = request_id
        self.history_k = history_k
        self.history_mode = history_mode
        self.snippet_chars = snippet_chars
        self.web_engine = web_engine
        self.timeout = timeout
        self.used: list[str] = []

    async def run(self, name: str, arguments: str) -> str:
        self.used.append(name)
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            return f"Tool error: could not read arguments ({exc})."
        handler = {
            "server_history": self.server_history,
            "read_link": self.read_link,
            "web_search": self.web_search,
        }.get(name)
        if handler is None:
            return f"Tool error: unknown tool {name!r}."
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(handler(**args), timeout=self.timeout)
        except TypeError as exc:
            return f"Tool error: bad arguments for {name} ({exc})."
        except TimeoutError:
            logger.warning(
                "tool %s timed out after %.0fs (request %s)", name, self.timeout, self.request_id
            )
            return f"Tool error: {name} took too long."
        except Exception as exc:
            logger.exception("tool %s failed (request %s)", name, self.request_id)
            return f"Tool error: {name} failed ({type(exc).__name__})."
        logger.info(
            "tool %s done in %.2fs (%d chars, request %s)",
            name,
            time.monotonic() - started,
            len(result),
            self.request_id,
        )
        return result

    async def server_history(
        self,
        queries: list[str] | str,
        people: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        channel: str | None = None,
    ) -> str:
        if self.history is None:
            return "Server history is not available right now."
        if isinstance(queries, str):
            queries = [queries]
        queries = [q for q in queries if isinstance(q, str) and q.strip()][:3]
        notes: list[str] = []
        ids: list[int] = []
        text_people: list[str] = []
        for name in people or []:
            found = self.members.resolve(name)
            if len(found) == 1:
                ids.append(found[0])
            else:
                text_people.append(name)
                notes.append(
                    f"'{name}' is not a unique member name, so it was matched as text."
                    if found
                    else f"No member called '{name}'; it was matched as text."
                )
        if text_people:
            queries = (queries or [""])[:2] + [" ".join(text_people)]
            queries = [q for q in queries if q.strip()]
        if not queries:
            return "Tool error: give at least one query."
        filters = SearchFilters(
            people=ids, after=_parse_date(after), before=_parse_date(before), channel=channel
        )
        hits = await self.history.search(
            queries, filters, k=self.history_k, mode=self.history_mode, request_id=self.request_id
        )
        if not hits and (ids or filters.after or filters.before or filters.channel):
            notes.append("Nothing matched with those filters; these results ignore them.")
            names = [self.members.name_of(i) for i in ids]
            hits = await self.history.search(
                queries + ([" ".join(names)] if names else []),
                None,
                k=self.history_k,
                mode=self.history_mode,
                request_id=self.request_id,
            )
        if not hits:
            return " ".join(notes + ["No matching conversations found."])
        terms = queries + [self.members.name_of(i) for i in ids]
        header = f"{len(hits)} conversations, best match first."
        return "\n".join(
            [header, *notes, "", format_hits(hits, self.members, terms, self.snippet_chars)]
        )

    async def read_link(self, url: str) -> str:
        if not _URL_RE.match(url or ""):
            return "Tool error: not an http(s) URL."
        try:
            return await fetch_page_text(url, max_chars=READ_LINK_MAX_CHARS)
        except LinkError as exc:
            return f"Could not read {url}: {exc}."

    async def web_search(self, query: str) -> str:
        """Fallback search (WEB_SEARCH_MODE="plugin"): one call with the web plugin."""
        started = time.monotonic()
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Search the web for: {query}\n"
                            "Reply with the key facts only, each with its date and source URL. "
                            "No commentary."
                        ),
                    }
                ],
                max_tokens=1500,
                extra_body={
                    "plugins": [{"id": "web", "engine": self.web_engine, "max_results": 5}],
                    "reasoning": {"effort": "low"},
                },
            )
        except Exception as exc:
            self._report(started, False, error=type(exc).__name__)
            raise
        self._report(started, True, usage=response.usage)
        message = response.choices[0].message if response.choices else None
        return (message.content or "").strip() if message else "No results."

    def _report(self, started: float, ok: bool, usage=None, error: str | None = None) -> None:
        if self.on_usage is None:
            return
        self.on_usage(
            CallRecord(
                kind="web_search",
                model=self.model,
                ok=ok,
                seconds=round(time.monotonic() - started, 3),
                request_id=self.request_id,
                error=error,
                **(usage_fields(usage) if usage is not None else {}),
            )
        )
