"""Tools the assistant can call: server_history, read_conversation, read_link, web_search."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import re
import time
from collections.abc import Callable

from openai import AsyncOpenAI

from strofkabot.assistant.history import (
    Highlight,
    HistoryHit,
    HistorySearch,
    SearchFilters,
    fold,
    stem_prefix,
)
from strofkabot.assistant.members import MemberDirectory
from strofkabot.assistant.usage import CallRecord, usage_fields
from strofkabot.url_extractor import LinkError, fetch_page_text

logger = logging.getLogger(__name__)

READ_LINK_MAX_CHARS = 6000
READ_CONVERSATION_MAX_CHARS = 6000
NEIGHBOUR_CHARS = 1500
_CHANNEL_HEADER_RE = re.compile(r"^\[Channel: [^|\]]*\|\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2})")
_DIVIDER = "── "
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

SERVER_HISTORY_SPEC = {
    "type": "function",
    "function": {
        "name": "server_history",
        "description": (
            "Search the Strofka server's message history, from 2018 up to about 30 minutes ago. "
            "It matches words, names, nicknames, and common Albanian/English word endings "
            "(accents and case don't matter), not meaning. Many conversations are in English, "
            "many in Albanian without ë/ç, so search with the distinctive words people would have "
            "typed back then, in both languages, not the wording of the question. If a search "
            "misses, try other words, spellings or slang. Each result has a ref (c1, c2...) for "
            "read_conversation. Use for: who said what, when something happened, what a member "
            "thinks about something, old jokes and events on the server."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 0,
                    "maxItems": 3,
                    "description": (
                        "1-3 short searches (1-3 words each) that use DIFFERENT words: e.g. "
                        "one English, one Albanian, one with only the rarest word (a name, "
                        "number, brand or odd word). Not the same word in other spellings, "
                        "and no common words (te, me, dhe, do, kur, the, to, want, go). May be "
                        "empty ([]) only when sort is oldest, newest, or top with at least one "
                        "filter (people, after/before, or channel)."
                    ),
                },
                "people": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Members the conversation must include (they wrote in it or were "
                        "@-mentioned); several names must ALL match. To find what others said "
                        "ABOUT someone, put their name in queries instead."
                    ),
                },
                "after": {"type": "string", "description": "Only after this date, YYYY-MM-DD."},
                "before": {"type": "string", "description": "Only before this date, YYYY-MM-DD."},
                "channel": {"type": "string", "description": "Part of a channel name, optional."},
                "sort": {
                    "type": "string",
                    "enum": ["relevance", "oldest", "newest", "top"],
                    "description": (
                        "relevance (default); oldest for 'first time', newest for 'last time', "
                        "top for highest-reacted conversations."
                    ),
                },
            },
        },
    },
}

SERVER_HIGHLIGHTS_SPEC = {
    "type": "function",
    "function": {
        "name": "server_highlights",
        "description": (
            "Look up the server's most-reacted messages and lore (4+ reactions), ranked by "
            "reaction count. Best for broad questions like 'who is X and what makes them "
            "special?', 'roast X', 'what happened in 2020?', or iconic server moments."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "person": {
                    "type": "string",
                    "description": (
                        "Optional member name/nickname to get their most-reacted messages "
                        "and top-reacted messages about them."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": "Optional 1-3 keywords to match inside top-reacted messages.",
                },
                "year": {
                    "type": "integer",
                    "description": "Optional year (e.g. 2020) for that year's biggest moments.",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many highlights to return (default 10, max 15).",
                },
            },
        },
    },
}

READ_CONVERSATION_SPEC = {
    "type": "function",
    "function": {
        "name": "read_conversation",
        "description": (
            "Read a whole conversation found by server_history (results are cut to their "
            "best part), optionally with what was said just before and after it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "A result ref such as c3."},
                "around": {
                    "type": "boolean",
                    "description": "Also show the conversations just before and after.",
                },
            },
            "required": ["ref"],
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
        specs += [SERVER_HIGHLIGHTS_SPEC, SERVER_HISTORY_SPEC, READ_CONVERSATION_SPEC]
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


def conversation_lines(document: str, members: MemberDirectory) -> list[str]:
    """A stored conversation piece as display lines.

    A piece can hold several short conversations, each opened by a [Channel: ... | time]
    line and a [Participants: Display Name (nicknames), ...] line. Each pair becomes one
    divider "── 2023-05-28 23:10 · Display Name (nicknames), ..." so the model keeps the
    time of each part and can tell who a historical display name is.
    """
    out: list[str] = []
    for line in document.split("\n"):
        if line.startswith("[Channel:"):
            match = _CHANNEL_HEADER_RE.match(line)
            out.append(_DIVIDER + (match.group(1) if match else "?"))
        elif line.startswith("[Participants:"):
            people = line[len("[Participants:") :].rstrip("]").strip()
            if out and out[-1].startswith(_DIVIDER):
                out[-1] += f" · {people}"
            else:
                out.append(f"{_DIVIDER}{people}")
        elif line.strip():
            out.append(members.readable(line))
    return out


def focus_lines(lines: list[str], terms: list[str], max_chars: int) -> tuple[list[str], bool]:
    """The window of lines with most term hits that fits max_chars; True if cut.

    A window that starts inside a part gets that part's divider line in front.
    """
    if sum(len(line) + 1 for line in lines) <= max_chars:
        return lines, False
    words = {w for t in terms for w in _WORD_RE.findall(fold(t)) if len(w) > 2}
    stems = {stem_prefix(w) for w in words if len(w) >= 4 and not w.isdigit()}

    def _line_hits(line: str) -> int:
        if line.startswith(_DIVIDER):
            return 0
        count = 0
        for tok in _WORD_RE.findall(fold(line)):
            if tok in words or (stems and any(tok.startswith(s) for s in stems)):
                count += 1
        return count

    weights = [_line_hits(line) for line in lines]
    best = (0, 0, -1)
    start = used = score = 0
    for end, line in enumerate(lines):
        used += len(line) + 1
        score += weights[end]
        while used > max_chars and start <= end:
            used -= len(lines[start]) + 1
            score -= weights[start]
            start += 1
        if score > best[2]:
            best = (start, end + 1, score)
    begin, finish, _ = best
    window = lines[begin:finish]
    if window and not window[0].startswith(_DIVIDER):
        divider = next(
            (lines[i] for i in range(begin - 1, -1, -1) if lines[i].startswith(_DIVIDER)), None
        )
        if divider:
            window = [divider, "…", *window]
    return window, True


def _tail(lines: list[str], n: int) -> list[str]:
    """The last n lines, led by the divider of the part they belong to."""
    if len(lines) <= n:
        return lines
    tail = lines[-n:]
    if not tail[0].startswith(_DIVIDER):
        start = len(lines) - n
        divider = next(
            (lines[i] for i in range(start - 1, -1, -1) if lines[i].startswith(_DIVIDER)), None
        )
        if divider:
            tail = [divider, "…", *tail]
    return tail


def format_hits(
    hits: list[HistoryHit],
    refs: list[str],
    members: MemberDirectory,
    terms: list[str],
    snippet_chars: int,
) -> str:
    """Search results for the model: the top 3 get snippet_chars, the rest half."""
    blocks = []
    for i, (hit, ref) in enumerate(zip(hits, refs, strict=True)):
        try:
            when = datetime.datetime.fromisoformat(hit.start_time).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            when = hit.start_time[:16]
        lines = conversation_lines(hit.document, members)
        budget = snippet_chars if i < 3 else snippet_chars // 2
        shown, cut = focus_lines(lines, terms, budget)
        block = [f"[{ref}] {when} UTC · #{hit.channel_name}"]
        if not any(line.startswith(_DIVIDER) for line in lines):
            # No [Participants] lines stored: name the people from their ids instead.
            block[0] += " · " + ", ".join(members.name_of(pid) for pid in hit.participant_ids)
        if hit.previous_context:
            block.append(
                "(just before: " + members.readable(hit.previous_context).replace("\n", " / ") + ")"
            )
        block += shown
        if cut:
            block.append(
                f"(cut: {len(shown)} of {len(lines)} lines; read_conversation {ref} for all)"
            )
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def format_highlights(items: list[Highlight], members: MemberDirectory) -> str:
    lines = []
    for h in items:
        when = h.timestamp[:10] if h.timestamp else "?"
        author = members.name_of(h.author_id)
        body = members.readable(" ".join(h.content.split()))
        reply = f" (reply to {h.reply_to_author})" if h.reply_to_author else ""
        lines.append(f"[{when} · {h.reaction_count} reacts] {author}{reply}: {body}")
    return "\n".join(lines)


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
    ):
        self.history = history
        self.members = members
        self.client = client
        self.model = model
        self.on_usage = on_usage
        self.request_id = request_id
        self.history_k = history_k
        self.snippet_chars = snippet_chars
        self.web_engine = web_engine
        self.timeout = timeout
        self.used: list[str] = []
        # Result refs (c1, c2...) handed to the model, shared across searches.
        self.refs: dict[str, HistoryHit] = {}
        self._ref_of: dict[str, str] = {}

    async def run(self, name: str, arguments: str) -> str:
        self.used.append(name)
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            return f"Tool error: could not read arguments ({exc})."
        handler = {
            "server_highlights": self.server_highlights,
            "server_history": self.server_history,
            "read_conversation": self.read_conversation,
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

    def _ref(self, hit: HistoryHit) -> str:
        ref = self._ref_of.get(hit.chunk_id)
        if ref is None:
            ref = f"c{len(self._ref_of) + 1}"
            self._ref_of[hit.chunk_id] = ref
        self.refs[ref] = hit
        return ref

    async def server_highlights(
        self,
        person: str | None = None,
        query: str | None = None,
        year: int | None = None,
        limit: int = 10,
    ) -> str:
        if self.history is None:
            return "Server history is not available right now."
        notes: list[str] = []
        person_ids: list[int] = []
        person_names: list[str] = []
        if person:
            found = self.members.resolve(person)
            if len(found) == 1:
                person_ids = found
                person_names = self.members.names_of(found[0])
            else:
                notes.append(
                    f"'{person}' is not a unique member name; matching it as text."
                    if found
                    else f"No member called '{person}'; matching it as text."
                )
                query = f"{query} {person}".strip() if query else person
        items = await self.history.highlights(
            person_ids=person_ids or None,
            person_names=person_names or None,
            query=query,
            year=year,
            limit=limit,
        )
        if not items:
            return " ".join(notes + ["No matching highlights found."])
        header = f"{len(items)} top-reacted highlights (highest reactions first)."
        return "\n".join([header, *notes, "", format_highlights(items, self.members)])

    async def server_history(
        self,
        queries: list[str] | str = (),
        people: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        channel: str | None = None,
        sort: str | None = None,
    ) -> str:
        if self.history is None:
            return "Server history is not available right now."
        if isinstance(queries, str):
            queries = [queries]
        queries = [q for q in queries if isinstance(q, str) and q.strip()][:3]
        sort = sort if sort in ("oldest", "newest", "top") else "relevance"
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
        channel_names: list[str] = []
        if channel:
            channel_names = await asyncio.to_thread(self.history.match_channels, channel)
            if not channel_names:
                notes.append(f"No channel matches '{channel}'; searched all channels.")
        filters = SearchFilters(
            people=ids,
            after=_parse_date(after),
            before=_parse_date(before),
            channel_names=channel_names,
        )
        has_filter = bool(
            filters.people or filters.after or filters.before or filters.channel_names
        )
        if not queries and (sort not in ("top", "oldest", "newest") or not has_filter):
            return "Tool error: give at least one query (or a filter with sort oldest/newest/top)."

        async def run(qs: list[str], f: SearchFilters | None) -> list[HistoryHit]:
            return await self.history.search(
                qs,
                f,
                k=self.history_k,
                sort=sort,
            )

        hits = await run(queries, filters)
        if not hits and (filters.after or filters.before or filters.channel_names):
            # Loosen dates and channel first; who it was about matters more.
            if queries or ids:
                hits = await run(queries, SearchFilters(people=ids))
                if hits:
                    notes.append(
                        "Nothing matched the dates/channel given; these results ignore them."
                    )
        if not hits and ids:
            names = " ".join(self.members.name_of(i) for i in ids)
            hits = await run([*queries[:2], names], None)
            if hits:
                notes.append(
                    "Nothing matched with those people taking part; these results only "
                    "match the words and names, so check who actually said what."
                )
        if not hits:
            return " ".join(notes + ["No matching conversations found."])
        refs = [self._ref(hit) for hit in hits]
        terms = queries + [a for i in ids for a in self.members.names_of(i)]
        order = {
            "oldest": ", oldest first",
            "newest": ", newest first",
            "top": ", highest reacted first",
        }.get(sort, ", best match first")
        header = f"{len(hits)} conversations{order}."
        return "\n".join(
            [header, *notes, "", format_hits(hits, refs, self.members, terms, self.snippet_chars)]
        )

    async def read_conversation(self, ref: str, around: bool = False) -> str:
        hit = self.refs.get(str(ref).strip())
        if hit is None:
            known = ", ".join(self.refs) or "none yet"
            return (
                f"Tool error: unknown ref {ref!r} (known: {known}). Use refs from server_history."
            )
        lines = conversation_lines(hit.document, self.members)
        shown, cut = focus_lines(lines, [], READ_CONVERSATION_MAX_CHARS)
        parts = [f"[{ref}] #{hit.channel_name}", *shown]
        if cut:
            parts.append(f"(first {len(shown)} of {len(lines)} lines)")
        if around:
            before, after = await asyncio.to_thread(self.history.neighbours, hit)
            for label, other in (("just before", before), ("just after", after)):
                if other is None:
                    parts.append(f"\n({label}: nothing within 3 days in this channel)")
                    continue
                other_lines = conversation_lines(other.document, self.members)
                if label == "just before":
                    other_lines = _tail(other_lines, 12)
                text, _ = focus_lines(other_lines, [], NEIGHBOUR_CHARS)
                parts += [f"\n({label}, [{self._ref(other)}]):", *text]
        return "\n".join(parts)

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
