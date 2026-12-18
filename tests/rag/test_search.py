"""Tests for server-history search (hybrid vector + full-text, filters, snippets).

Uses a small synthetic table; the fake embedder turns words into a hashed
bag-of-words vector so "meaning" search is just word overlap.
"""

from __future__ import annotations

import datetime
import hashlib

import pytest

from strofkabot.rag.search import (
    HistorySearch,
    SearchFilters,
    build_where,
    ensure_indexes,
    focus_snippet,
    fold,
    rrf_fuse,
)
from strofkabot.rag.vector_store import VectorStore

DIM = 32
ALICE, BORA, CENI, DRITA = (
    111111111111111111,
    222222222222222222,
    333333333333333333,
    444444444444444444,
)


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in fold(text).split():
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return vec if any(vec) else [1e-6] * DIM


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    async def embed_queries(self, texts, *, request_id=None):
        self.calls.append(list(texts))
        return [embed(t) for t in texts]


# (id, channel_id, channel, start "YYYY-MM-DD HH:MM", minutes, participants, body)
CHUNKS = [
    (
        "c1",
        10,
        "general",
        "2023-05-01 20:00",
        10,
        [ALICE, BORA],
        "alice: kush vjen per kafe neser\nbora: une, ne 10",
    ),
    (
        "c2",
        10,
        "general",
        "2023-05-01 20:20",
        10,
        [ALICE, BORA],
        "bora: dhe pastaj shkojme ne plazh",
    ),
    (
        "c3",
        20,
        "futboll",
        "2024-02-10 18:00",
        30,
        [CENI],
        "ceni: Shpëtimi luajti keq sot, penallti e humbur",
    ),
    (
        "c4",
        20,
        "futboll",
        "2024-03-15 18:00",
        30,
        [DRITA],
        f"drita: <@{ALICE}> cfare mendon per ndeshjen",
    ),
    (
        "c5",
        30,
        "muzike",
        "2025-01-05 12:00",
        10,
        [BORA, CENI],
        "bora: albumi i ri eshte i forte\nceni: jo shume",
    ),
    ("c6", 10, "general", "2025-06-01 09:00", 10, [DRITA], "drita: kush e ka parë filmin e ri"),
]
# filler so the tables look like real ones
FILLER = [
    (
        f"f{i}",
        40,
        "random",
        f"2022-0{1 + i % 9}-1{i % 9} 1{i % 10}:00",
        5,
        [CENI],
        f"ceni: mesazh i rastit numer {i}",
    )
    for i in range(30)
]


def _document(channel, start, minutes, participants, body):
    s = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M")
    e = s + datetime.timedelta(minutes=minutes)
    header = f"[Channel: {channel} | {s:%Y-%m-%d %H:%M}-{e:%H:%M}]\n[Participants: x]\n\n"
    return header + body, s, e


@pytest.fixture
def store_dir(tmp_path):
    store = VectorStore(tmp_path / "vs")
    ids, vecs, docs, metas = [], [], [], []
    for cid, ch_id, ch, start, minutes, people, body in CHUNKS + FILLER:
        doc, s, e = _document(ch, start, minutes, people, body)
        ids.append(cid)
        vecs.append(embed(body))
        docs.append(doc)
        metas.append(
            {
                "channel_id": ch_id,
                "channel_name": ch,
                "start_time": s.replace(tzinfo=datetime.UTC).isoformat(),
                "end_time": e.replace(tzinfo=datetime.UTC).isoformat(),
                "participant_ids": ",".join(str(p) for p in people),
            }
        )
    store.add_chunks(ids, vecs, docs, metas)
    store.maintain()
    return tmp_path / "vs"


@pytest.fixture
def search(store_dir):
    return HistorySearch(store_dir, FakeEmbedder())


# ---- pure helpers -----------------------------------------------------------


def test_fold_strips_accents_and_case():
    assert fold("Shpëtim ÇELA") == "shpetim cela"


def test_build_where_people_dates_channel():
    where = build_where(
        SearchFilters(
            people=[ALICE],
            after=datetime.date(2024, 1, 1),
            before=datetime.date(2024, 2, 1),
            channel="Fut'boll",
        )
    )
    assert f"LIKE '%,{ALICE},%'" in where
    assert f"'%<@{ALICE}>%'" in where and f"'%<@!{ALICE}>%'" in where
    assert "start_time >= '2024-01-01'" in where
    assert "start_time < '2024-02-01'" in where
    assert "LIKE '%fut''boll%'" in where
    assert build_where(None) is None
    assert build_where(SearchFilters()) is None


def test_rrf_rewards_agreement_and_favours_words():
    a, b, c = ({"id": x, "participant_ids": ""} for x in "abc")
    hits = rrf_fuse([("vector", [a, b]), ("text", [b, c])])
    # b is in both lists; a text-only match (c) outranks a meaning-only match (a).
    assert [h.chunk_id for h in hits] == ["b", "c", "a"]
    assert hits[0].matched_by == {"vector", "text"}


def test_focus_snippet_keeps_header_and_best_window():
    header = "[Channel: general | 2024-01-01 10:00-11:00]\n[Participants: x]\n"
    body = [f"user: filler line number {i} with nothing" for i in range(200)]
    body[150] = "user: the secret word is byrek"
    doc = header + "\n".join(body)
    out = focus_snippet(doc, ["byrek"], max_chars=600)
    assert len(out) <= 600
    assert out.startswith("[Channel: general")
    assert "byrek" in out
    assert out.count("…") == 2
    assert focus_snippet("short", ["x"], max_chars=600) == "short"


# ---- search over a real table ------------------------------------------------


def test_indexes_created(store_dir):
    import lancedb

    table = lancedb.connect(str(store_dir)).open_table("strofka_messages")
    cols = {tuple(i.columns) for i in table.list_indices()}
    assert {("document",), ("channel_id",), ("start_time",)} <= cols


async def test_hybrid_finds_exact_word_accent_insensitive(search):
    hits = await search.search(["shpetimi penallti"])
    assert hits[0].chunk_id == "c3"
    assert "text" in hits[0].matched_by


async def test_people_filter_matches_participant_or_mention(search):
    hits = await search.search(["ndeshjen futboll kafe"], SearchFilters(people=[ALICE]), k=10)
    ids = {h.chunk_id for h in hits}
    assert ids == {"c1", "c2", "c4"}  # c4 only mentions Alice


async def test_two_people_must_both_match(search):
    hits = await search.search(["albumi"], SearchFilters(people=[BORA, CENI]), k=10)
    assert {h.chunk_id for h in hits} == {"c5"}


async def test_date_and_channel_filters(search):
    hits = await search.search(
        ["kush"],
        SearchFilters(after=datetime.date(2025, 1, 1), channel="GEN"),
        k=10,
    )
    assert {h.chunk_id for h in hits} == {"c6"}


async def test_text_only_mode_skips_embedding(search):
    hits = await search.search(["plazh"], mode="text")
    assert hits[0].chunk_id == "c2"
    assert search.embedder.calls == []


async def test_queries_capped_at_three_in_one_embedding_call(search):
    await search.search(["a b", "kafe", "plazh", "fourth ignored"])
    assert search.embedder.calls == [["a b", "kafe", "plazh"]]


async def test_previous_context_from_conversation_just_before(search):
    hits = await search.search(["plazh"], k=3)
    top = hits[0]
    assert top.chunk_id == "c2"
    assert top.previous_context is not None
    assert "kafe" in top.previous_context
    assert not top.previous_context.startswith("[")


async def test_participant_ids_and_metadata_parsed(search):
    hits = await search.search(["albumi"], mode="text")
    assert hits[0].participant_ids == [BORA, CENI]
    assert hits[0].channel_name == "muzike"
    assert hits[0].start_time.startswith("2025-01-05T12:00")


async def test_refresh_sees_new_rows(store_dir, search):
    assert (await search.search(["dragua"], mode="text")) == []
    doc, s, e = _document("general", "2025-07-01 10:00", 5, [ALICE], "alice: pashe nje dragua")
    store = VectorStore(store_dir)
    store.add_chunks(
        ["new"],
        [embed(doc)],
        [doc],
        [
            {
                "channel_id": 10,
                "channel_name": "general",
                "start_time": s.replace(tzinfo=datetime.UTC).isoformat(),
                "end_time": e.replace(tzinfo=datetime.UTC).isoformat(),
                "participant_ids": str(ALICE),
            }
        ],
    )
    store.maintain()
    search.refresh()
    hits = await search.search(["dragua"], mode="text")
    assert [h.chunk_id for h in hits] == ["new"]


async def test_missing_store(tmp_path):
    search = HistorySearch(tmp_path / "nothing", FakeEmbedder())
    assert search.available() is False
    with pytest.raises(RuntimeError):
        await search.search(["x"])


async def test_empty_queries_return_nothing(search):
    assert await search.search(["", "   "]) == []


def test_vector_index_used_once_big_enough(store_dir):
    import lancedb

    table = lancedb.connect(str(store_dir)).open_table("strofka_messages")
    created = ensure_indexes(table, vector_index_type="IVF_FLAT", min_rows_for_vector_index=10)
    assert created == ["vector:IVF_FLAT"]
    search = HistorySearch(store_dir, FakeEmbedder())
    hits = search.search_with_vectors(["plazh"], [embed("plazh")], mode="vector", k=3)
    assert hits and hits[0].chunk_id == "c2"
    exact = search.search_with_vectors(
        ["plazh"], [embed("plazh")], mode="vector", k=3, exact_vectors=True
    )
    assert exact[0].chunk_id == "c2"


def test_build_where_exact_channel_names():
    where = build_where(SearchFilters(channel="x", channel_names=["politikë", "o'neil"]))
    assert where == "channel_name IN ('politikë', 'o''neil')"


async def test_sort_oldest_and_newest_skip_meaning_search(search):
    oldest = await search.search(["kush"], mode="hybrid", sort="oldest")
    newest = await search.search(["kush"], mode="hybrid", sort="newest")
    assert [h.chunk_id for h in oldest] == ["c1", "c6"]
    assert [h.chunk_id for h in newest] == ["c6", "c1"]
    assert search.embedder.calls == []


async def test_match_channels_ignores_accents(search):
    assert search.match_channels("GEN") == ["general"]
    assert search.match_channels("#muzikë") == ["muzike"]
    assert search.match_channels("nothing") == []


async def test_get_hit_and_neighbours(search):
    c2 = search.get_hit("c2")
    assert c2.chunk_id == "c2" and "plazh" in c2.document
    prev, nxt = search.neighbours(c2)
    assert prev.chunk_id == "c1" and nxt is None
    prev, nxt = search.neighbours(search.get_hit("c1"))
    assert prev is None and nxt.chunk_id == "c2"
    assert search.get_hit("missing") is None


async def test_date_sort_needs_every_word(search):
    # c1 (older) has "kush" only; c6 has "kush" and "filmin"
    hits = await search.search(["kush filmin"], sort="oldest")
    assert [h.chunk_id for h in hits] == ["c6"]


async def test_multi_word_queries_also_rank_all_word_matches(search, monkeypatch):
    seen = []
    real = search._text_rows

    def spy(table, text, where, *args, **kw):
        seen.append((text, kw.get("operator", "OR")))
        return real(table, text, where, *args, **kw)

    monkeypatch.setattr(search, "_text_rows", spy)
    hits = await search.search(["kush filmin", "plazh"], mode="text")
    assert seen == [("kush filmin", "OR"), ("kush filmin", "AND"), ("plazh", "OR")]
    assert hits[0].chunk_id == "c6"
