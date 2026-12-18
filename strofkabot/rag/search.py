"""Server-history search: meaning (vector) and exact words (full-text), fused.

Every query runs two searches over the same LanceDB table:
- a vector search on the conversation embedding (finds the same meaning in other words);
- a full-text search on the stored conversation text (finds exact names, nicknames,
  slang and rare words that meaning-search misses).
The ranked lists from all queries are merged with reciprocal rank fusion (RRF).

All LanceDB work is synchronous, so it runs in a worker thread: a search never
blocks the bot's event loop.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import lancedb
from lancedb.query import MatchQuery

logger = logging.getLogger(__name__)

TABLE_NAME = "strofka_messages"
SELECT_COLUMNS = [
    "id",
    "document",
    "channel_id",
    "channel_name",
    "start_time",
    "end_time",
    "participant_ids",
]
RRF_K = 60
# Meaning (vector) lists count half in the fusion. At equal weight they pulled good
# word matches down: on the 150-question check, top-8 found was 60.7% at weight 1,
# 70.7% at 0.5 and 68.0% for words alone (both phrasings, 2026-12-18).
SOURCE_WEIGHTS = {"vector": 0.5}
# How many candidates each single search contributes before fusion.
CANDIDATES_PER_LIST = 40
# Vector index search settings (only used once a vector index exists). Measured on
# the server's 150-question search check (2026-12-18): 40/5 found the right
# conversation in the top 8 for 60% of questions, 150/30 for 62.7% at ~0.15 s;
# probing every partition gained nothing more.
NPROBES = 150
REFINE_FACTOR = 30
# A conversation that starts within this many minutes of the previous one in the
# same channel is treated as its continuation (the grouper splits at 10 min gaps).
CONTINUATION_GAP = datetime.timedelta(minutes=15)

MENTION_RE = re.compile(r"<@!?(\d{15,21})>")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

SEARCH_MODES = ("hybrid", "vector", "text")
SORT_ORDERS = ("relevance", "oldest", "newest")
# Word matches considered per query when results are sorted by date (ids and dates
# only, ~30 ms for 5,000), so "first / last time" reaches matches that rank low on
# relevance: the first "chatgpt" is #611 of 611 by score.
SORTED_CANDIDATES = 5000
# How far apart (same channel) two stored pieces can be and still count as neighbours.
NEIGHBOUR_WINDOW = datetime.timedelta(days=3)


class QueryEmbedder(Protocol):
    async def embed_queries(
        self, texts: list[str], *, request_id: str | None = None
    ) -> list[list[float]]: ...


@dataclass
class SearchFilters:
    """Restrictions applied before ranking.

    people: member ids; a conversation matches if the member took part in it OR was
        @mentioned in it. Several people must all match.
    after / before: dates on the conversation start (before is exclusive).
    channel: case-insensitive part of the channel name (ignored if channel_names is set).
    channel_names: exact channel names (see HistorySearch.match_channels).
    """

    people: list[int] = field(default_factory=list)
    after: datetime.date | None = None
    before: datetime.date | None = None
    channel: str | None = None
    channel_names: list[str] = field(default_factory=list)


@dataclass
class HistoryHit:
    chunk_id: str
    document: str
    channel_id: int
    channel_name: str
    start_time: str
    end_time: str
    participant_ids: list[int]
    score: float
    matched_by: set[str] = field(default_factory=set)
    previous_context: str | None = None


def fold(text: str) -> str:
    """Lower-case and strip accents (ë→e, ç→c) for matching."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _sql_quote(value: str) -> str:
    return value.replace("'", "''")


def build_where(filters: SearchFilters | None) -> str | None:
    """Translate filters into a LanceDB SQL predicate."""
    if filters is None:
        return None
    clauses: list[str] = []
    for person in filters.people:
        pid = int(person)
        clauses.append(
            f"((',' || participant_ids || ',') LIKE '%,{pid},%'"
            f" OR document LIKE '%<@{pid}>%' OR document LIKE '%<@!{pid}>%')"
        )
    if filters.after:
        clauses.append(f"start_time >= '{filters.after.isoformat()}'")
    if filters.before:
        clauses.append(f"start_time < '{filters.before.isoformat()}'")
    if filters.channel_names:
        names = ", ".join(f"'{_sql_quote(n)}'" for n in filters.channel_names)
        clauses.append(f"channel_name IN ({names})")
    elif filters.channel:
        clauses.append(f"lower(channel_name) LIKE '%{_sql_quote(filters.channel.lower())}%'")
    return " AND ".join(clauses) or None


def rrf_fuse(ranked_lists: list[tuple[str, list[dict]]], k: int = RRF_K) -> list[HistoryHit]:
    """Merge ranked result lists with reciprocal rank fusion.

    Args:
        ranked_lists: (source name, rows best-first) pairs, e.g. ("vector", rows).
    """
    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    sources: dict[str, set[str]] = {}
    for source, result in ranked_lists:
        for rank, row in enumerate(result):
            cid = row["id"]
            weight = SOURCE_WEIGHTS.get(source, 1.0)
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank + 1)
            rows.setdefault(cid, row)
            sources.setdefault(cid, set()).add(source)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [_to_hit(rows[cid], scores[cid], sources[cid]) for cid in ordered]


def _to_hit(row: dict, score: float, matched_by: set[str]) -> HistoryHit:
    ids = [int(p) for p in str(row.get("participant_ids") or "").split(",") if p.strip()]
    return HistoryHit(
        chunk_id=row["id"],
        document=row.get("document") or "",
        channel_id=int(row.get("channel_id") or 0),
        channel_name=row.get("channel_name") or "",
        start_time=row.get("start_time") or "",
        end_time=row.get("end_time") or "",
        participant_ids=ids,
        score=score,
        matched_by=set(matched_by),
    )


def focus_snippet(document: str, terms: list[str], max_chars: int = 1800) -> str:
    """Trim a long conversation to the part that best matches the search terms.

    Keeps the header lines (starting with "[") and the window of consecutive message
    lines with the most term hits that fits in max_chars.
    """
    if len(document) <= max_chars:
        return document
    lines = document.split("\n")
    header: list[str] = []
    while lines and (lines[0].startswith("[") or not lines[0].strip()):
        header.append(lines.pop(0))
    budget = max_chars - sum(len(h) + 1 for h in header) - 4
    folded_terms = {w for t in terms for w in _WORD_RE.findall(fold(t)) if len(w) > 2}
    weights = [sum(1 for w in _WORD_RE.findall(fold(line)) if w in folded_terms) for line in lines]

    best_start, best_end, best_score = 0, 0, -1
    start, used, score = 0, 0, 0
    for end, line in enumerate(lines):
        used += len(line) + 1
        score += weights[end]
        while used > budget and start <= end:
            used -= len(lines[start]) + 1
            score -= weights[start]
            start += 1
        if score > best_score:
            best_start, best_end, best_score = start, end + 1, score
    window = lines[best_start:best_end]
    out = [h for h in header if h.strip()]
    if best_start > 0:
        out.append("…")
    out.extend(window)
    if best_end < len(lines):
        out.append("…")
    return "\n".join(out)


class HistorySearch:
    """Hybrid search over the conversation-chunk table."""

    def __init__(self, store_dir: Path, embedder: QueryEmbedder, table_name: str = TABLE_NAME):
        self.store_dir = Path(store_dir)
        self.embedder = embedder
        self.table_name = table_name
        self._table = None
        self._has_vector_index = False
        self._channel_names: list[str] | None = None
        self._lock = threading.Lock()

    # ---- table handling -------------------------------------------------

    def _open(self):
        with self._lock:
            if self._table is None:
                if not self.store_dir.exists():
                    return None
                db = lancedb.connect(str(self.store_dir))
                try:
                    self._table = db.open_table(self.table_name)
                except (FileNotFoundError, ValueError):
                    return None
                self._has_vector_index = _has_index_on(self._table, "vector")
            return self._table

    def refresh(self) -> None:
        """Pick up rows and indexes written since the table was opened."""
        with self._lock:
            if self._table is not None:
                self._table.checkout_latest()
                self._has_vector_index = _has_index_on(self._table, "vector")
            self._channel_names = None

    def available(self) -> bool:
        return self._open() is not None

    # ---- search -----------------------------------------------------------

    async def search(
        self,
        queries: list[str],
        filters: SearchFilters | None = None,
        k: int = 8,
        mode: str = "hybrid",
        expand: bool = True,
        request_id: str | None = None,
        sort: str = "relevance",
    ) -> list[HistoryHit]:
        """Search the history with 1-3 phrasings of the same need.

        Raises:
            RuntimeError: if the history store is missing.
            Exception: embedding API errors are passed through to the caller.
        """
        queries = [q.strip() for q in queries if q and q.strip()][:3]
        if not queries:
            return []
        vectors: list[list[float]] = []
        if mode in ("hybrid", "vector") and sort == "relevance":
            vectors = await self.embedder.embed_queries(queries, request_id=request_id)
        return await asyncio.to_thread(
            self.search_with_vectors, queries, vectors, filters, k, mode, expand, False, sort
        )

    def search_with_vectors(
        self,
        queries: list[str],
        vectors: list[list[float]],
        filters: SearchFilters | None = None,
        k: int = 8,
        mode: str = "hybrid",
        expand: bool = True,
        exact_vectors: bool = False,
        sort: str = "relevance",
    ) -> list[HistoryHit]:
        """Synchronous search with precomputed query vectors (used by evals too).

        sort="oldest"/"newest" ranks word matches by date instead of relevance (meaning
        search is skipped: its nearest neighbours always exist, matching or not).
        """
        if mode not in SEARCH_MODES:
            raise ValueError(f"unknown search mode {mode!r}")
        if sort not in SORT_ORDERS:
            raise ValueError(f"unknown sort {sort!r}")
        table = self._open()
        if table is None:
            raise RuntimeError(f"history store not found in {self.store_dir}")
        where = build_where(filters)
        started = time.monotonic()
        ranked: list[tuple[str, list[dict]]] = []
        if sort != "relevance":
            starts: dict[str, str] = {}
            for query in queries:
                # every word must match: "skibidi toilet" must not date the first "toilet"
                for row in self._text_rows(
                    table,
                    query,
                    where,
                    SORTED_CANDIDATES,
                    columns=["id", "start_time"],
                    operator="AND",
                ):
                    starts[row["id"]] = row["start_time"]
            chosen = sorted(starts, key=starts.get, reverse=(sort == "newest"))[:k]
            hits = self._hits_by_id(table, chosen)
        else:
            if mode in ("hybrid", "vector"):
                for vector in vectors:
                    ranked.append(
                        ("vector", self._vector_rows(table, vector, where, exact_vectors))
                    )
            if mode in ("hybrid", "text"):
                for query in queries:
                    ranked.append(("text", self._text_rows(table, query, where)))
                    if len(query.split()) > 1:
                        # Pieces with every word: word scores push long pieces down, so a
                        # 4,500-character chat with "sourdough" and "psyop" came 8th behind
                        # short ones with just "sourdough". +3 of 46 real bot searches found
                        # the right chat; no change on the 150 generated questions.
                        ranked.append(
                            ("text", self._text_rows(table, query, where, operator="AND"))
                        )
            hits = rrf_fuse(ranked)[:k]
        if expand:
            for hit in hits[:3]:
                hit.previous_context = self._previous_context(table, hit)
        logger.debug(
            "history search mode=%s queries=%d filters=%s hits=%d in %.2fs",
            mode,
            len(queries),
            where,
            len(hits),
            time.monotonic() - started,
        )
        return hits

    def _vector_rows(self, table, vector, where, exact: bool) -> list[dict]:
        query = (
            table.search(vector, vector_column_name="vector")
            .distance_type("cosine")
            .limit(CANDIDATES_PER_LIST)
            .select([*SELECT_COLUMNS, "_distance"])  # naming it avoids a lance warning per query
        )
        if where:
            query = query.where(where, prefilter=True)
        if exact:
            query = query.bypass_vector_index()
        elif self._has_vector_index:
            query = query.nprobes(NPROBES).refine_factor(REFINE_FACTOR)
        return query.to_list()

    def _text_rows(
        self,
        table,
        text: str,
        where,
        limit: int = CANDIDATES_PER_LIST,
        columns: list[str] | None = None,
        operator: str = "OR",
    ) -> list[dict]:
        """Word matches, best first; operator="AND" keeps only pieces with every word."""
        if not _WORD_RE.search(text):
            return []
        query = (
            table.search(MatchQuery(text, "document", operator=operator), query_type="fts")
            .limit(limit)
            .select([*(columns or SELECT_COLUMNS), "_score"])
        )
        if where:
            query = query.where(where, prefilter=True)
        try:
            return query.to_list()
        except Exception as exc:  # no FTS index yet, or a query the parser rejects
            logger.warning("full-text search skipped (%s): %s", type(exc).__name__, exc)
            return []

    def _hits_by_id(self, table, ids: list[str]) -> list[HistoryHit]:
        """Full rows for these ids, in the given order (matched by words)."""
        if not ids:
            return []
        quoted = ", ".join(f"'{_sql_quote(i)}'" for i in ids)
        rows = (
            table.search()
            .where(f"id IN ({quoted})")
            .select(SELECT_COLUMNS)
            .limit(len(ids))
            .to_list()
        )
        by_id = {r["id"]: r for r in rows}
        return [_to_hit(by_id[i], 0.0, {"text"}) for i in ids if i in by_id]

    def match_channels(self, wanted: str) -> list[str]:
        """Channel names containing `wanted`, ignoring case and accents (politike → politikë)."""
        names = self.channel_names()
        key = fold(wanted.strip().lstrip("#"))
        return [n for n in names if key and key in fold(n)]

    def channel_names(self) -> list[str]:
        table = self._open()
        if table is None:
            return []
        with self._lock:
            cached = self._channel_names
        if cached is None:
            rows = table.search().select(["channel_name"]).limit(10_000_000).to_arrow()
            cached = sorted({n for n in rows.column("channel_name").to_pylist() if n})
            with self._lock:
                self._channel_names = cached
        return cached

    def get_hit(self, chunk_id: str) -> HistoryHit | None:
        """One stored conversation piece by id."""
        table = self._open()
        if table is None:
            return None
        rows = (
            table.search()
            .where(f"id = '{_sql_quote(chunk_id)}'")
            .select(SELECT_COLUMNS)
            .limit(1)
            .to_list()
        )
        return _to_hit(rows[0], 0.0, set()) if rows else None

    def neighbours(self, hit: HistoryHit) -> tuple[HistoryHit | None, HistoryHit | None]:
        """The stored pieces just before and just after `hit` in the same channel."""
        table = self._open()
        if table is None:
            return None, None
        try:
            start = datetime.datetime.fromisoformat(hit.start_time)
        except ValueError:
            return None, None
        low = (start - NEIGHBOUR_WINDOW).isoformat()
        high = (start + NEIGHBOUR_WINDOW).isoformat()
        where = (
            f"channel_id = {int(hit.channel_id)} AND start_time >= '{low}'"
            f" AND start_time <= '{high}' AND id != '{_sql_quote(hit.chunk_id)}'"
        )
        rows = table.search().where(where).select(SELECT_COLUMNS).limit(500).to_list()
        before = [r for r in rows if r["start_time"] < hit.start_time]
        after = [r for r in rows if r["start_time"] >= hit.start_time]
        prev = max(before, key=lambda r: r["start_time"]) if before else None
        nxt = min(after, key=lambda r: r["start_time"]) if after else None
        return (
            _to_hit(prev, 0.0, set()) if prev else None,
            _to_hit(nxt, 0.0, set()) if nxt else None,
        )

    def _previous_context(self, table, hit: HistoryHit) -> str | None:
        """Tail of the conversation just before this one, if it ran straight into it."""
        try:
            start = datetime.datetime.fromisoformat(hit.start_time)
        except ValueError:
            return None
        earliest = (start - CONTINUATION_GAP).isoformat()
        where = (
            f"channel_id = {hit.channel_id} AND end_time <= '{hit.start_time}'"
            f" AND end_time >= '{earliest}' AND id != '{_sql_quote(hit.chunk_id)}'"
        )
        try:
            rows = table.search().where(where).select(["document", "end_time"]).limit(5).to_list()
        except Exception as exc:
            logger.warning("previous-context lookup failed for %s: %s", hit.chunk_id, exc)
            return None
        if not rows:
            return None
        doc = max(rows, key=lambda r: r["end_time"])["document"]
        body = [line for line in doc.split("\n") if line and not line.startswith("[")]
        return "\n".join(body[-4:])[-600:] or None


def _has_index_on(table, column: str) -> bool:
    try:
        return any(column in list(idx.columns) for idx in table.list_indices())
    except Exception as exc:
        logger.warning("could not list indexes: %s", exc)
        return False


def ensure_indexes(
    table,
    *,
    vector_index_type: str = "IVF_PQ",
    min_rows_for_vector_index: int = 5000,
) -> list[str]:
    """Create the indexes search relies on, if missing. Returns what was created.

    - full-text index on `document` (simple tokenizer, lower-case, accent folding,
      no stemming: the text is Albanian/English slang);
    - scalar indexes on `channel_id` and `start_time` (filters, previous context);
    - vector index (cosine) once the table is big enough to need one.
    """
    created: list[str] = []
    existing = {tuple(idx.columns) for idx in table.list_indices()}
    if ("document",) not in existing:
        table.create_fts_index(
            "document",
            use_tantivy=False,
            base_tokenizer="simple",
            lower_case=True,
            ascii_folding=True,
            stem=False,
            remove_stop_words=False,
            with_position=False,
            replace=True,
        )
        created.append("fts:document")
    for column in ("channel_id", "start_time"):
        if (column,) not in existing:
            table.create_scalar_index(column, index_type="BTREE", replace=True)
            created.append(f"btree:{column}")
    if ("vector",) not in existing and table.count_rows() >= min_rows_for_vector_index:
        table.create_index(
            metric="cosine",
            vector_column_name="vector",
            index_type=vector_index_type,
            replace=True,
        )
        created.append(f"vector:{vector_index_type}")
    return created
