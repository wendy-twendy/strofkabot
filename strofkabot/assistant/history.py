"""SQLite FTS5 server-history search and top-reacted highlights lookup.

Replaces the LanceDB/embeddings RAG stack with a single stdlib SQLite FTS5 index
(`data/history_search.sqlite3`) built from `db.sqlite3`'s `message_history` table,
plus direct read-only queries against `db.sqlite3`'s high-reaction `messages` table.

Key design point: `chunks_fts` indexes CLEAN message text ONLY (no `[Channel: ...]`
date/channel headers, no `[Participants: ...]` headers, no author prefixes, no
`[no text]` placeholders), so BM25 ranks actual conversation content rather than
short empty chunks matching metadata headers.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

RRF_K = 60
CANDIDATES_PER_LIST = 40
CONTINUATION_GAP = datetime.timedelta(minutes=15)
NEIGHBOUR_WINDOW = datetime.timedelta(days=3)
GROUP_GAP_SECONDS = 10 * 60
REPLY_LINK_GAP_SECONDS = 30 * 60
MERGE_GAP_SECONDS = 60 * 60
MAX_CHUNK_CHARS = 4000
MERGE_TARGET_CHARS = 2500
SCHEMA_VERSION = "1"

SORT_ORDERS = ("relevance", "oldest", "newest", "top")

MENTION_RE = re.compile(r"<@!?(\d{15,21})>")
CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w+):\d{15,21}>")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def fold(text: str) -> str:
    """Lower-case and strip accents (ë→e, ç→c) for matching."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


@dataclass
class SearchFilters:
    """Restrictions applied before ranking."""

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
    previous_context: str | None = None


@dataclass
class Highlight:
    message_id: int
    author_id: int
    content: str
    timestamp: str
    reaction_count: int
    reply_to_author: str | None = None
    reply_to_content: str | None = None


def _fts_query(text: str, operator: str = "AND") -> str:
    """Turn free text into a safe, accent-folded FTS5 MATCH expression."""
    tokens = _WORD_RE.findall(fold(text))
    if not tokens:
        return ""
    quoted = [f'"{t}"' for t in tokens]
    return (" " if operator == "AND" else " OR ").join(quoted)


def _clean_body_text(content: str, nicknames: dict[int, list[str]]) -> str:
    """Clean message content for FTS5 indexing (no headers, no snowflakes, accent-folded)."""
    text = (content or "").strip()
    if not text:
        return ""

    def _replace_mention(match: re.Match) -> str:
        uid = int(match.group(1))
        nicks = nicknames.get(uid)
        return " ".join(nicks) if nicks else ""

    text = MENTION_RE.sub(_replace_mention, text)
    text = CUSTOM_EMOJI_RE.sub(r"\1", text)
    return fold(text).strip()


def _reaction_total(reactions_json: str | None) -> int:
    if not reactions_json or reactions_json in ("[]", "{}"):
        return 0
    try:
        items = json.loads(reactions_json)
    except (ValueError, TypeError):
        return 0
    if isinstance(items, list):
        return sum(int(item.get("count") or 0) for item in items if isinstance(item, dict))
    return 0


def _parse_ts(value: str) -> datetime.datetime:
    dt = datetime.datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.UTC)


def _format_chunk(
    messages: list[tuple], nicknames: dict[int, list[str]]
) -> tuple[str, str, str, list[int], int]:
    """Format a group of raw message tuples into (chunk_id, document, fts_body, pids, reacts).

    Each tuple is:
      (id, channel_id, channel_name, author_id, author_name, content, timestamp,
       reply_to_id, reply_to_author, reply_to_content, reactions)
    """
    first = messages[0]
    channel_name = first[2] or ""
    start_dt = _parse_ts(first[6])
    chunk_id = f"{first[1]}:{first[0]}"

    # Collect participants (authors + @mentioned IDs) for filtering, and display names for header.
    pids: set[int] = set()
    author_display: dict[int, str] = {}
    body_lines: list[str] = []
    doc_lines: list[str] = []
    total_reacts = 0

    for msg in messages:
        _mid, _cid, _ch, author_id, author_name, content, _ts, _rid, r_auth, _r_cont, rx = msg
        pids.add(int(author_id))
        if author_id not in author_display:
            author_display[author_id] = author_name or f"user-{str(author_id)[-4:]}"
        for m in MENTION_RE.finditer(content or ""):
            pids.add(int(m.group(1)))
        total_reacts += _reaction_total(rx)

        cleaned = _clean_body_text(content or "", nicknames)
        if cleaned:
            body_lines.append(cleaned)

        text = (content or "").strip() or "[no text]"
        prefix = f"{author_name} (reply to {r_auth})" if r_auth else author_name
        doc_lines.append(f"{prefix}: {text}")

    participants: list[str] = []
    for aid, display in author_display.items():
        nicks = nicknames.get(aid)
        participants.append(f"{display} ({', '.join(nicks)})" if nicks else display)

    header = (
        f"[Channel: {channel_name} | {start_dt.strftime('%Y-%m-%d %H:%M')}]\n"
        f"[Participants: {', '.join(participants)}]"
    )
    document = header + "\n\n" + "\n".join(doc_lines)
    fts_body = "\n".join(body_lines)
    return chunk_id, document, fts_body, sorted(pids), total_reacts


def _group_channel_messages(rows: list[tuple]) -> list[list[tuple]]:
    """Group time-sorted messages from a single channel into conversation chunks."""
    if not rows:
        return []
    groups: list[list[tuple]] = []
    current: list[tuple] = []
    current_ids: set[int] = set()
    current_chars = 0
    prev_ts: datetime.datetime | None = None

    for row in rows:
        ts = _parse_ts(row[6])
        msg_len = len(row[5] or "") + 20
        reply_to_id = row[7]
        if current and prev_ts is not None:
            gap = (ts - prev_ts).total_seconds()
            linked = reply_to_id is not None and reply_to_id in current_ids
            split_gap = REPLY_LINK_GAP_SECONDS if linked else GROUP_GAP_SECONDS
            if gap > split_gap or (current_chars + msg_len > MAX_CHUNK_CHARS and len(current) >= 2):
                groups.append(current)
                current = []
                current_ids = set()
                current_chars = 0
        current.append(row)
        current_ids.add(row[0])
        current_chars += msg_len
        prev_ts = ts

    if current:
        groups.append(current)

    # Merge tiny adjacent single-message bursts in the same channel within MERGE_GAP_SECONDS.
    merged: list[list[tuple]] = []
    for g in groups:
        g_chars = sum(len(r[5] or "") + 20 for r in g)
        if merged:
            prev = merged[-1]
            prev_chars = sum(len(r[5] or "") + 20 for r in prev)
            gap = (_parse_ts(g[0][6]) - _parse_ts(prev[-1][6])).total_seconds()
            if (
                len(prev) <= 2
                and len(g) <= 2
                and gap <= MERGE_GAP_SECONDS
                and prev_chars + g_chars <= MERGE_TARGET_CHARS
            ):
                prev.extend(g)
                continue
        merged.append(g)
    return merged


def _init_index_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            channel_id INTEGER NOT NULL,
            channel_name TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            participant_ids TEXT NOT NULL,
            message_count INTEGER NOT NULL,
            reaction_count INTEGER NOT NULL,
            document TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_channel_time
            ON chunks(channel_id, start_time);
        CREATE INDEX IF NOT EXISTS idx_chunks_channel_end
            ON chunks(channel_id, end_time);
        CREATE INDEX IF NOT EXISTS idx_chunks_start_time
            ON chunks(start_time);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            body,
            content='',
            tokenize='unicode61'
        );
        """
    )


def _insert_groups(
    conn: sqlite3.Connection, groups: list[list[tuple]], nicknames: dict[int, list[str]]
) -> int:
    added = 0
    cur = conn.cursor()
    for group in groups:
        chunk_id, document, fts_body, pids, reacts = _format_chunk(group, nicknames)
        pid_str = "," + ",".join(str(p) for p in pids) + ","
        cur.execute(
            """
            INSERT OR IGNORE INTO chunks
                (id, channel_id, channel_name, start_time, end_time,
                 participant_ids, message_count, reaction_count, document)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                group[0][1],
                group[0][2] or "",
                group[0][6],
                group[-1][6],
                pid_str,
                len(group),
                reacts,
                document,
            ),
        )
        if cur.rowcount == 0:
            continue
        rowid = cur.lastrowid
        if fts_body:
            cur.execute("INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)", (rowid, fts_body))
        added += 1
    return added


def build_index(
    db_path: Path,
    index_path: Path,
    nicknames: dict[int, list[str]] | None = None,
    *,
    settle_minutes: int = 0,
) -> tuple[int, str | None]:
    """Build the entire FTS5 history index from `db_path` into `index_path` atomically."""
    nicknames = nicknames or {}
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_suffix(".sqlite3.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    started = time.monotonic()
    cutoff = (
        (
            datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=settle_minutes)
        ).isoformat()
        if settle_minutes > 0
        else None
    )

    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(tmp_path))
    total_chunks = 0
    latest_ts: str | None = None
    try:
        _init_index_schema(dst)
        dst.execute("PRAGMA synchronous=OFF")
        channel_ids = [
            r[0] for r in src.execute("SELECT DISTINCT channel_id FROM message_history").fetchall()
        ]
        for cid in channel_ids:
            if cutoff:
                rows = src.execute(
                    """
                    SELECT id, channel_id, channel_name, author_id, author_name,
                           content, timestamp, reply_to_id, reply_to_author,
                           reply_to_content, reactions
                    FROM message_history
                    WHERE channel_id = ? AND timestamp <= ?
                    ORDER BY timestamp, id
                    """,
                    (cid, cutoff),
                ).fetchall()
            else:
                rows = src.execute(
                    """
                    SELECT id, channel_id, channel_name, author_id, author_name,
                           content, timestamp, reply_to_id, reply_to_author,
                           reply_to_content, reactions
                    FROM message_history
                    WHERE channel_id = ?
                    ORDER BY timestamp, id
                    """,
                    (cid,),
                ).fetchall()
            if not rows:
                continue
            if latest_ts is None or rows[-1][6] > latest_ts:
                latest_ts = rows[-1][6]
            groups = _group_channel_messages(rows)
            with dst:
                total_chunks += _insert_groups(dst, groups, nicknames)

        with dst:
            dst.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            if latest_ts:
                dst.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_timestamp', ?)",
                    (latest_ts,),
                )
            dst.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        dst.close()
        src.close()

    os.replace(tmp_path, index_path)
    for suffix in ("-wal", "-shm"):
        leftover = Path(str(tmp_path) + suffix)
        if leftover.exists():
            leftover.unlink()
    logger.info(
        "Built history index: %d chunks up to %s in %.1fs",
        total_chunks,
        latest_ts,
        time.monotonic() - started,
    )
    return total_chunks, latest_ts


def update_index(
    db_path: Path,
    index_path: Path,
    nicknames: dict[int, list[str]] | None = None,
    *,
    settle_minutes: int = 60,
) -> tuple[int, str | None]:
    """Incrementally add settled messages since `last_timestamp` (or build if missing)."""
    index_path = Path(index_path)
    if not index_path.exists():
        return build_index(db_path, index_path, nicknames, settle_minutes=settle_minutes)

    nicknames = nicknames or {}
    cutoff = (
        datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=settle_minutes)
    ).isoformat()

    dst = sqlite3.connect(str(index_path), timeout=30.0)
    src = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        _init_index_schema(dst)
        row = dst.execute("SELECT value FROM meta WHERE key = 'last_timestamp'").fetchone()
        last_ts = row[0] if row else None
        if last_ts:
            rows = src.execute(
                """
                SELECT id, channel_id, channel_name, author_id, author_name,
                       content, timestamp, reply_to_id, reply_to_author,
                       reply_to_content, reactions
                FROM message_history
                WHERE timestamp > ? AND timestamp <= ?
                ORDER BY channel_id, timestamp, id
                """,
                (last_ts, cutoff),
            ).fetchall()
        else:
            rows = src.execute(
                """
                SELECT id, channel_id, channel_name, author_id, author_name,
                       content, timestamp, reply_to_id, reply_to_author,
                       reply_to_content, reactions
                FROM message_history
                WHERE timestamp <= ?
                ORDER BY channel_id, timestamp, id
                """,
                (cutoff,),
            ).fetchall()

        if not rows:
            return 0, None

        by_channel: dict[int, list[tuple]] = {}
        latest_ts = rows[0][6]
        for r in rows:
            by_channel.setdefault(r[1], []).append(r)
            if r[6] > latest_ts:
                latest_ts = r[6]

        added = 0
        with dst:
            for ch_rows in by_channel.values():
                groups = _group_channel_messages(ch_rows)
                added += _insert_groups(dst, groups, nicknames)
            dst.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_timestamp', ?)",
                (latest_ts,),
            )
        return added, latest_ts
    finally:
        dst.close()
        src.close()


def _build_where(filters: SearchFilters | None, alias: str = "c") -> tuple[str, list]:
    if filters is None:
        return "", []
    clauses: list[str] = []
    params: list = []
    for person in filters.people:
        clauses.append(f"{alias}.participant_ids LIKE ?")
        params.append(f"%,{int(person)},%")
    if filters.after:
        clauses.append(f"{alias}.start_time >= ?")
        params.append(filters.after.isoformat())
    if filters.before:
        clauses.append(f"{alias}.start_time < ?")
        params.append(filters.before.isoformat())
    if filters.channel_names:
        placeholders = ", ".join("?" for _ in filters.channel_names)
        clauses.append(f"{alias}.channel_name IN ({placeholders})")
        params.extend(filters.channel_names)
    elif filters.channel:
        clauses.append(f"lower({alias}.channel_name) LIKE ?")
        params.append(f"%{filters.channel.lower()}%")
    return (" AND ".join(clauses), params)


def _row_to_hit(row: tuple, score: float) -> HistoryHit:
    cid, doc, ch_id, ch_name, start, end, pid_str = row
    pids = [int(p) for p in pid_str.strip(",").split(",") if p]
    return HistoryHit(
        chunk_id=cid,
        document=doc,
        channel_id=int(ch_id),
        channel_name=ch_name or "",
        start_time=start or "",
        end_time=end or "",
        participant_ids=pids,
        score=score,
    )


class HistorySearch:
    """SQLite FTS5 conversation search + top-reacted highlights reader."""

    def __init__(self, index_path: Path, db_path: Path | None = None):
        self.index_path = Path(index_path)
        self.db_path = Path(db_path) if db_path is not None else None
        self._channel_names: list[str] | None = None
        self._lock = threading.Lock()

    def _connect_index(self) -> sqlite3.Connection | None:
        if not self.index_path.exists():
            return None
        return sqlite3.connect(f"file:{self.index_path}?mode=ro", uri=True, timeout=15.0)

    def _connect_db(self) -> sqlite3.Connection | None:
        if self.db_path is None or not self.db_path.exists():
            return None
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=15.0)

    def available(self) -> bool:
        return self.index_path.exists()

    def refresh(self) -> None:
        with self._lock:
            self._channel_names = None

    async def search(
        self,
        queries: list[str],
        filters: SearchFilters | None = None,
        k: int = 8,
        sort: str = "relevance",
        expand: bool = True,
    ) -> list[HistoryHit]:
        return await asyncio.to_thread(self.search_sync, queries, filters, k, sort, expand)

    def search_sync(
        self,
        queries: list[str],
        filters: SearchFilters | None = None,
        k: int = 8,
        sort: str = "relevance",
        expand: bool = True,
    ) -> list[HistoryHit]:
        if sort not in SORT_ORDERS:
            raise ValueError(f"unknown sort {sort!r}")
        queries = [q.strip() for q in queries if q and q.strip()][:3]
        conn = self._connect_index()
        if conn is None:
            raise RuntimeError(f"history index not found at {self.index_path}")
        try:
            where_sql, where_params = _build_where(filters)
            extra = f" AND {where_sql}" if where_sql else ""

            if not queries:
                if sort in ("top", "oldest", "newest") and where_sql:
                    order_by = {
                        "top": "c.reaction_count DESC, c.message_count DESC",
                        "oldest": "c.start_time ASC",
                        "newest": "c.start_time DESC",
                    }[sort]
                    diversify = (
                        sort == "top"
                        and filters is not None
                        and not filters.channel
                        and not filters.channel_names
                    )
                    fetch_limit = k * 6 if diversify else k
                    rows = conn.execute(
                        f"""
                        SELECT c.id, c.document, c.channel_id, c.channel_name,
                               c.start_time, c.end_time, c.participant_ids
                        FROM chunks c
                        WHERE {where_sql}
                        ORDER BY {order_by}
                        LIMIT ?
                        """,
                        [*where_params, fetch_limit],
                    ).fetchall()
                    if diversify:
                        picked: list[tuple] = []
                        overflow: list[tuple] = []
                        per_ch: dict[int, int] = {}
                        for r in rows:
                            ch_id = int(r[2])
                            if per_ch.get(ch_id, 0) < 2:
                                picked.append(r)
                                per_ch[ch_id] = per_ch.get(ch_id, 0) + 1
                                if len(picked) >= k:
                                    break
                            elif len(overflow) < k:
                                overflow.append(r)
                        if len(picked) < k:
                            picked.extend(overflow[: k - len(picked)])
                        rows = picked
                    hits = [_row_to_hit(r, 0.0) for r in rows]
                else:
                    return []
            elif sort in ("oldest", "newest"):
                direction = "DESC" if sort == "newest" else "ASC"
                starts: dict[str, tuple[str, int]] = {}
                for q in queries:
                    expr = _fts_query(q, operator="AND")
                    if not expr:
                        continue
                    for cid, start_t, rowid in conn.execute(
                        f"""
                        SELECT c.id, c.start_time, c.rowid
                        FROM chunks_fts
                        JOIN chunks c ON c.rowid = chunks_fts.rowid
                        WHERE chunks_fts MATCH ?{extra}
                        ORDER BY c.start_time {direction}
                        LIMIT ?
                        """,
                        [expr, *where_params, k],
                    ):
                        starts[cid] = (start_t, rowid)
                ordered = sorted(
                    starts.items(), key=lambda kv: kv[1][0], reverse=(sort == "newest")
                )[:k]
                hits = self._hits_by_rowids(conn, [rowid for _, (_, rowid) in ordered])
            elif sort == "top":
                seen: dict[int, tuple] = {}
                for op in ("AND", "OR"):
                    for q in queries:
                        expr = _fts_query(q, operator=op)
                        if not expr:
                            continue
                        for row in conn.execute(
                            f"""
                            SELECT c.rowid, c.reaction_count, bm25(chunks_fts),
                                   c.id, c.document, c.channel_id, c.channel_name,
                                   c.start_time, c.end_time, c.participant_ids
                            FROM chunks_fts
                            JOIN chunks c ON c.rowid = chunks_fts.rowid
                            WHERE chunks_fts MATCH ?{extra}
                            ORDER BY c.reaction_count DESC, bm25(chunks_fts) ASC
                            LIMIT ?
                            """,
                            [expr, *where_params, CANDIDATES_PER_LIST],
                        ):
                            seen.setdefault(row[0], row)
                    if seen:
                        break
                ranked = sorted(seen.values(), key=lambda r: (-r[1], r[2]))[:k]
                hits = [_row_to_hit(r[3:], float(r[1])) for r in ranked]
            else:
                ranked_lists: list[list[tuple]] = []
                for q in queries:
                    for op in ("OR", "AND") if len(q.split()) > 1 else ("OR",):
                        expr = _fts_query(q, operator=op)
                        if not expr:
                            continue
                        rows = conn.execute(
                            f"""
                            SELECT c.id, c.document, c.channel_id, c.channel_name,
                                   c.start_time, c.end_time, c.participant_ids,
                                   bm25(chunks_fts), c.reaction_count
                            FROM chunks_fts
                            JOIN chunks c ON c.rowid = chunks_fts.rowid
                            WHERE chunks_fts MATCH ?{extra}
                            ORDER BY bm25(chunks_fts) ASC
                            LIMIT ?
                            """,
                            [expr, *where_params, CANDIDATES_PER_LIST],
                        ).fetchall()
                        # Gentle reaction boost so reacted discussions edge out 0-react noise.
                        rows.sort(key=lambda r: r[7] * (1.0 + 0.08 * math.log1p(max(0, r[8]))))
                        ranked_lists.append(rows)
                hits = _rrf_fuse(ranked_lists)[:k]

            if expand:
                for hit in hits[:3]:
                    hit.previous_context = self._previous_context(conn, hit)
            return hits
        finally:
            conn.close()

    def _hits_by_rowids(self, conn: sqlite3.Connection, rowids: list[int]) -> list[HistoryHit]:
        if not rowids:
            return []
        placeholders = ", ".join("?" for _ in rowids)
        rows = conn.execute(
            f"""
            SELECT rowid, id, document, channel_id, channel_name,
                   start_time, end_time, participant_ids
            FROM chunks
            WHERE rowid IN ({placeholders})
            """,
            rowids,
        ).fetchall()
        by_rowid = {r[0]: r[1:] for r in rows}
        return [_row_to_hit(by_rowid[rid], 0.0) for rid in rowids if rid in by_rowid]

    def _previous_context(self, conn: sqlite3.Connection, hit: HistoryHit) -> str | None:
        try:
            start = _parse_ts(hit.start_time)
        except ValueError:
            return None
        earliest = (start - CONTINUATION_GAP).isoformat()
        row = conn.execute(
            """
            SELECT document FROM chunks
            WHERE channel_id = ? AND end_time <= ? AND end_time >= ? AND id != ?
            ORDER BY end_time DESC
            LIMIT 1
            """,
            (hit.channel_id, hit.start_time, earliest, hit.chunk_id),
        ).fetchone()
        if not row:
            return None
        body = [line for line in row[0].split("\n") if line and not line.startswith("[")]
        return "\n".join(body[-4:])[-600:] or None

    def match_channels(self, wanted: str) -> list[str]:
        key = fold(wanted.strip().lstrip("#"))
        if not key:
            return []
        return [n for n in self.channel_names() if key in fold(n)]

    def channel_names(self) -> list[str]:
        with self._lock:
            if self._channel_names is not None:
                return self._channel_names
        conn = self._connect_index()
        if conn is None:
            return []
        try:
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT channel_name FROM chunks WHERE channel_name != '' ORDER BY channel_name"
                ).fetchall()
            ]
        finally:
            conn.close()
        with self._lock:
            self._channel_names = names
        return names

    def neighbours(self, hit: HistoryHit) -> tuple[HistoryHit | None, HistoryHit | None]:
        conn = self._connect_index()
        if conn is None:
            return None, None
        try:
            try:
                start = _parse_ts(hit.start_time)
            except ValueError:
                return None, None
            low = (start - NEIGHBOUR_WINDOW).isoformat()
            high = (start + NEIGHBOUR_WINDOW).isoformat()
            prev = conn.execute(
                """
                SELECT id, document, channel_id, channel_name,
                       start_time, end_time, participant_ids
                FROM chunks
                WHERE channel_id = ? AND start_time >= ? AND start_time < ? AND id != ?
                ORDER BY start_time DESC
                LIMIT 1
                """,
                (hit.channel_id, low, hit.start_time, hit.chunk_id),
            ).fetchone()
            nxt = conn.execute(
                """
                SELECT id, document, channel_id, channel_name,
                       start_time, end_time, participant_ids
                FROM chunks
                WHERE channel_id = ? AND start_time >= ? AND start_time <= ? AND id != ?
                ORDER BY start_time ASC
                LIMIT 1
                """,
                (hit.channel_id, hit.start_time, high, hit.chunk_id),
            ).fetchone()
            return (
                _row_to_hit(prev, 0.0) if prev else None,
                _row_to_hit(nxt, 0.0) if nxt else None,
            )
        finally:
            conn.close()

    async def highlights(
        self,
        *,
        person_ids: list[int] | None = None,
        person_names: list[str] | None = None,
        query: str | None = None,
        year: int | None = None,
        limit: int = 10,
    ) -> list[Highlight]:
        return await asyncio.to_thread(
            self.highlights_sync,
            person_ids=person_ids,
            person_names=person_names,
            query=query,
            year=year,
            limit=limit,
        )

    def highlights_sync(
        self,
        *,
        person_ids: list[int] | None = None,
        person_names: list[str] | None = None,
        query: str | None = None,
        year: int | None = None,
        limit: int = 10,
    ) -> list[Highlight]:
        """Query top-reacted messages (`messages` table in db.sqlite3) for server lore."""
        conn = self._connect_db()
        if conn is None:
            return []
        limit = max(1, min(int(limit), 15))
        query_words = _WORD_RE.findall(fold(query or ""))
        name_tokens = [fold(n) for n in (person_names or []) if len(fold(n)) >= 3]
        year_clauses: list[str] = []
        year_params: list = []
        if year:
            year_clauses.append("timestamp >= ? AND timestamp < ?")
            year_params.extend([f"{int(year):04d}-01-01", f"{int(year) + 1:04d}-01-01"])

        def _to_highlight(row: tuple) -> Highlight:
            return Highlight(
                message_id=row[0],
                author_id=row[1],
                content=row[2] or "",
                timestamp=row[3] or "",
                reaction_count=int(row[4] or 0),
                reply_to_author=row[5],
                reply_to_content=row[6],
            )

        def _matches_words(text: str) -> bool:
            if not query_words:
                return True
            folded = fold(text)
            return all(w in folded for w in query_words)

        try:
            # When asked about a specific member with no topic filter, return a mix of
            # their own top-reacted messages AND top-reacted messages about them.
            if person_ids and not query_words:
                by_limit = max(1, (limit + 1) // 2)
                placeholders = ", ".join("?" for _ in person_ids)
                where_by = [f"author_id IN ({placeholders})", *year_clauses]
                by_rows = conn.execute(
                    f"""
                    SELECT id, author_id, content, timestamp, reaction_count,
                           reply_to_author, reply_to_content
                    FROM messages
                    WHERE {" AND ".join(where_by)}
                    ORDER BY reaction_count DESC
                    LIMIT ?
                    """,
                    [*person_ids, *year_params, by_limit],
                ).fetchall()
                results = [_to_highlight(r) for r in by_rows]
                seen_ids = {h.message_id for h in results}

                about_limit = limit - len(results)
                if about_limit > 0 and (name_tokens or person_ids):
                    mention_tags = [f"<@{pid}>" for pid in person_ids] + [
                        f"<@!{pid}>" for pid in person_ids
                    ]
                    where_other = [f"author_id NOT IN ({placeholders})", *year_clauses]
                    cursor = conn.execute(
                        f"""
                        SELECT id, author_id, content, timestamp, reaction_count,
                               reply_to_author, reply_to_content
                        FROM messages
                        WHERE {" AND ".join(where_other)}
                        ORDER BY reaction_count DESC
                        """,
                        [*person_ids, *year_params],
                    )
                    for row in cursor:
                        if row[0] in seen_ids:
                            continue
                        content = row[2] or ""
                        folded = fold(content)
                        if any(tag in content for tag in mention_tags) or any(
                            re.search(rf"\b{re.escape(tok)}", folded) for tok in name_tokens
                        ):
                            results.append(_to_highlight(row))
                            seen_ids.add(row[0])
                            if len(results) >= limit:
                                break
                return results

            clauses = [*year_clauses]
            params = [*year_params]
            if person_ids:
                placeholders = ", ".join("?" for _ in person_ids)
                clauses.append(f"author_id IN ({placeholders})")
                params.extend(person_ids)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            sql = f"""
                SELECT id, author_id, content, timestamp, reaction_count,
                       reply_to_author, reply_to_content
                FROM messages
                {where}
                ORDER BY reaction_count DESC
            """
            if not query_words:
                if not person_ids:
                    # Diversify across channels (max 2 per channel) so welcome/intro
                    # channels don't monopolize broad or yearly server highlights.
                    diverse_where = where.replace("timestamp", "m.timestamp")
                    sql_diverse = f"""
                        SELECT m.id, m.author_id, m.content, m.timestamp, m.reaction_count,
                               m.reply_to_author, m.reply_to_content, mh.channel_id
                        FROM messages m
                        LEFT JOIN message_history mh ON mh.id = m.id
                        {diverse_where}
                        ORDER BY m.reaction_count DESC
                    """
                    picked: list[Highlight] = []
                    overflow: list[Highlight] = []
                    per_channel: dict[int, int] = {}
                    for row in conn.execute(sql_diverse, params):
                        ch_id = row[7]
                        hl = _to_highlight(row[:7])
                        if ch_id is None or per_channel.get(ch_id, 0) < 2:
                            picked.append(hl)
                            if ch_id is not None:
                                per_channel[ch_id] = per_channel.get(ch_id, 0) + 1
                            if len(picked) >= limit:
                                break
                        elif len(overflow) < limit:
                            overflow.append(hl)
                    if len(picked) < limit:
                        picked.extend(overflow[: limit - len(picked)])
                    return picked
                rows = conn.execute(sql + " LIMIT ?", [*params, limit]).fetchall()
                return [_to_highlight(r) for r in rows]

            matched: list[Highlight] = []
            for row in conn.execute(sql, params):
                if _matches_words(row[2] or ""):
                    matched.append(_to_highlight(row))
                    if len(matched) >= limit:
                        break
            return matched
        finally:
            conn.close()


def _rrf_fuse(ranked_lists: list[list[tuple]], k: int = RRF_K) -> list[HistoryHit]:
    scores: dict[str, float] = {}
    rows: dict[str, tuple] = {}
    for result in ranked_lists:
        for rank, row in enumerate(result):
            cid = row[0]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            rows.setdefault(cid, row[:7])
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [_row_to_hit(rows[cid], scores[cid]) for cid in ordered]


def main(argv: list[str] | None = None) -> int:
    from strofkabot.config import (
        DATABASE_FILE_LOCATION,
        HISTORY_INDEX_PATH,
        NICKNAMES_FILE,
    )
    from strofkabot.utils.nickname_loader import load_nicknames

    parser = argparse.ArgumentParser(
        description="Build or update Llumi's SQLite FTS5 history index"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild the entire index from scratch"
    )
    parser.add_argument("--db", type=Path, default=DATABASE_FILE_LOCATION)
    parser.add_argument("--index", type=Path, default=HISTORY_INDEX_PATH)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    nicknames = load_nicknames(NICKNAMES_FILE)
    if args.rebuild:
        count, latest = build_index(args.db, args.index, nicknames)
        print(f"Rebuilt {args.index}: {count} chunks (up to {latest})")
    else:
        count, latest = update_index(args.db, args.index, nicknames)
        print(f"Updated {args.index}: +{count} chunks (up to {latest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
