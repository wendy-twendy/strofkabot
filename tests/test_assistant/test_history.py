"""Tests for SQLite FTS5 history indexing, search, and top-reacted highlights."""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path

from strofkabot.assistant.history import (
    HistorySearch,
    SearchFilters,
    build_index,
    fold,
    update_index,
)

ANA_ID, BEN_ID, CAT_ID = 111111111111111111, 222222222222222222, 333333333333333333
NICKS = {ANA_ID: ["ana", "anita"], BEN_ID: ["ben", "benni"], CAT_ID: ["cat"]}


def _make_source_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE message_history (
            id INTEGER PRIMARY KEY,
            channel_id INTEGER,
            channel_name TEXT,
            author_id INTEGER,
            author_name TEXT,
            content TEXT,
            timestamp TEXT,
            reply_to_id INTEGER,
            reply_to_author TEXT,
            reply_to_content TEXT,
            reactions TEXT
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            content TEXT,
            timestamp TEXT,
            reaction_count INTEGER,
            author_id INTEGER,
            reply_to_id INTEGER,
            reply_to_author TEXT,
            reply_to_content TEXT
        );
        """
    )
    return conn


def _add_hist(
    conn: sqlite3.Connection,
    mid: int,
    ch_id: int,
    ch_name: str,
    author_id: int,
    author_name: str,
    content: str,
    ts: str,
    reacts: int = 0,
) -> None:
    rx = json.dumps([{"emoji": "👍", "count": reacts}]) if reacts else "[]"
    conn.execute(
        """
        INSERT INTO message_history
            (id, channel_id, channel_name, author_id, author_name, content, timestamp,
             reply_to_id, reply_to_author, reply_to_content, reactions)
        VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?)
        """,
        (mid, ch_id, ch_name, author_id, author_name, content, ts, rx),
    )


def test_fold_strips_accents_and_case():
    assert fold("Politikë & Çështje") == "politike & ceshtje"


async def test_fts_ignores_headers_and_empty_messages(tmp_path: Path):
    """Metadata headers ([Channel: ... | 2020-...], [Participants: ...]) must not poison BM25."""
    db_path = tmp_path / "db.sqlite3"
    idx_path = tmp_path / "history_search.sqlite3"
    conn = _make_source_db(db_path)
    # Empty/noise chunks authored by Ana in 2020 (previously ranked #1 for 'ana' and '2020')
    _add_hist(conn, 1, 10, "general", ANA_ID, "AnaOldName", "", "2020-05-01T10:00:00+00:00")
    _add_hist(conn, 2, 10, "general", ANA_ID, "AnaOldName", "nope", "2020-06-01T10:00:00+00:00")
    # Real conversation talking ABOUT Ana and mentioning 2020 in the body
    _add_hist(
        conn,
        3,
        10,
        "politikë",
        BEN_ID,
        "Ben",
        "Ana bëri byrekun më të mirë në 2020 në Tiranë",
        "2023-03-10T18:00:00+00:00",
        reacts=12,
    )
    conn.commit()
    conn.close()

    count, _ = build_index(db_path, idx_path, NICKS)
    assert count == 3

    hs = HistorySearch(idx_path, db_path)
    # Searching "ana" matches ONLY the chunk whose message body mentions Ana
    hits_ana = await hs.search(["ana"])
    assert [h.chunk_id for h in hits_ana] == ["10:3"]

    # Searching "2020" matches ONLY the chunk whose body mentions 2020 (not 2020 timestamps!)
    hits_2020 = await hs.search(["2020"])
    assert [h.chunk_id for h in hits_2020] == ["10:3"]

    # Accent-free word and channel matching
    hits_accent = await hs.search(
        ["beri byrekun"],
        SearchFilters(channel_names=hs.match_channels("politike")),
    )
    assert [h.chunk_id for h in hits_accent] == ["10:3"]

    # Filtering by people uses participant_ids (so Ana's own chunks still match when filtered)
    hits_by_ana = await hs.search(["nope"], SearchFilters(people=[ANA_ID]))
    assert [h.chunk_id for h in hits_by_ana] == ["10:2"]


async def test_sort_orders_neighbours_and_incremental_update(tmp_path: Path):
    db_path = tmp_path / "db.sqlite3"
    idx_path = tmp_path / "history_search.sqlite3"
    conn = _make_source_db(db_path)
    _add_hist(
        conn, 1, 10, "general", ANA_ID, "Ana", "skibidi toilet first", "2022-10-01T10:00:00+00:00"
    )
    _add_hist(
        conn,
        2,
        10,
        "general",
        BEN_ID,
        "Ben",
        "skibidi toilet viral",
        "2022-10-02T10:00:00+00:00",
        reacts=25,
    )
    _add_hist(
        conn, 3, 10, "general", CAT_ID, "Cat", "skibidi toilet latest", "2022-10-03T10:00:00+00:00"
    )
    conn.commit()

    build_index(db_path, idx_path, NICKS)
    hs = HistorySearch(idx_path, db_path)

    oldest = await hs.search(["skibidi toilet"], sort="oldest")
    newest = await hs.search(["skibidi toilet"], sort="newest")
    top = await hs.search(["skibidi toilet"], sort="top")
    assert oldest[0].chunk_id == "10:1"
    assert newest[0].chunk_id == "10:3"
    assert top[0].chunk_id == "10:2"

    # Neighbours around middle chunk
    prev_hit, next_hit = hs.neighbours(top[0])
    assert prev_hit is not None and prev_hit.chunk_id == "10:1"
    assert next_hit is not None and next_hit.chunk_id == "10:3"

    # Incremental update adds settled messages without touching existing ones
    _add_hist(
        conn, 4, 10, "general", ANA_ID, "Ana", "brand new cappuccino", "2024-01-01T10:00:00+00:00"
    )
    conn.commit()
    conn.close()

    added, latest = update_index(db_path, idx_path, NICKS, settle_minutes=0)
    assert added == 1 and latest == "2024-01-01T10:00:00+00:00"
    hits = await hs.search(["cappuccino"])
    assert [h.chunk_id for h in hits] == ["10:4"]


async def test_highlights_by_person_year_and_query(tmp_path: Path):
    db_path = tmp_path / "db.sqlite3"
    idx_path = tmp_path / "history_search.sqlite3"
    conn = _make_source_db(db_path)
    conn.executemany(
        "INSERT INTO messages (id, content, timestamp, reaction_count, author_id) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "I am Ana, legendary intro", "2020-06-15 11:00:00+00:00", 200, ANA_ID),
            (2, "Another Ana banger", "2021-01-10 11:00:00+00:00", 50, ANA_ID),
            (3, "Everyone loves Anita's drama", "2020-07-01 11:00:00+00:00", 30, BEN_ID),
            (4, "2020 quarantine classic", "2020-04-01 11:00:00+00:00", 80, CAT_ID),
        ],
    )
    conn.commit()
    conn.close()

    hs = HistorySearch(idx_path, db_path)

    # Person highlights returns mix of messages BY Ana and messages ABOUT Ana
    ana_lore = await hs.highlights(person_ids=[ANA_ID], person_names=["ana", "anita"], limit=4)
    ids = [h.message_id for h in ana_lore]
    assert 1 in ids and 3 in ids

    # Year highlights returns highest-reacted 2020 moments in order
    y2020 = await hs.highlights(year=2020, limit=3)
    assert [h.message_id for h in y2020] == [1, 4, 3]

    # Query highlights matches accent-insensitively
    q_hits = await hs.highlights(query="quarantine")
    assert [h.message_id for h in q_hits] == [4]


async def test_top_sort_allows_filter_without_keywords(tmp_path: Path):
    db_path = tmp_path / "db.sqlite3"
    idx_path = tmp_path / "history_search.sqlite3"
    conn = _make_source_db(db_path)
    _add_hist(conn, 1, 10, "general", ANA_ID, "Ana", "quiet", "2023-01-01T10:00:00+00:00", reacts=1)
    _add_hist(
        conn, 2, 10, "general", ANA_ID, "Ana", "banger", "2023-01-02T10:00:00+00:00", reacts=40
    )
    conn.commit()
    conn.close()

    build_index(db_path, idx_path, NICKS)
    hs = HistorySearch(idx_path, db_path)
    hits = await hs.search(
        [],
        SearchFilters(people=[ANA_ID], after=datetime.date(2023, 1, 1)),
        sort="top",
    )
    assert hits[0].chunk_id == "10:2"


async def test_year_highlights_diversify_across_channels(tmp_path: Path):
    """A high-reaction welcome channel must not monopolize broad yearly highlights."""
    db_path = tmp_path / "db.sqlite3"
    idx_path = tmp_path / "history_search.sqlite3"
    conn = _make_source_db(db_path)
    # Four high-reaction posts in channel 10 (e.g. intros) + two real moments in channel 20
    for mid, ch, text, reacts in [
        (1, 10, "Intro one", 250),
        (2, 10, "Intro two", 240),
        (3, 10, "Intro three", 230),
        (4, 10, "Intro four", 220),
        (5, 20, "Big server drama", 80),
        (6, 30, "Legendary joke", 60),
    ]:
        ts = f"2020-05-0{mid} 12:00:00+00:00"
        conn.execute(
            "INSERT INTO messages (id, content, timestamp, reaction_count, author_id) VALUES (?, ?, ?, ?, ?)",
            (mid, text, ts, reacts, ANA_ID),
        )
        _add_hist(conn, mid, ch, f"ch{ch}", ANA_ID, "Ana", text, ts, reacts=reacts)
    conn.commit()
    conn.close()

    hs = HistorySearch(idx_path, db_path)
    hits = await hs.highlights(year=2020, limit=4)
    # At most 2 from channel 10, so channels 20 and 30 both surface in top 4
    assert [h.message_id for h in hits] == [1, 2, 5, 6]
