"""Tests for the LanceDB writer (VectorStore)."""

from __future__ import annotations

import pytest

from strofkabot.rag.vector_store import VectorStore

DIM = 8


def _meta(i: int, channel: str = "general") -> dict:
    return {
        "channel_id": 100,
        "channel_name": channel,
        "start_time": f"2024-01-{i + 1:02d}T10:00:00+00:00",
        "end_time": f"2024-01-{i + 1:02d}T10:05:00+00:00",
        "participant_ids": "1,2",
    }


def _add(store: VectorStore, ids: list[str], docs: list[str] | None = None) -> None:
    docs = docs or [f"doc {cid}" for cid in ids]
    store.add_chunks(
        chunk_ids=ids,
        embeddings=[[float(i + 1)] * DIM for i in range(len(ids))],
        documents=docs,
        metadatas=[_meta(i) for i in range(len(ids))],
    )


def _documents(store: VectorStore) -> dict[str, str]:
    rows = store._table.search().select(["id", "document"]).limit(1000).to_list()
    return {r["id"]: r["document"] for r in rows}


def test_creates_directory_and_starts_empty(tmp_path):
    store = VectorStore(tmp_path / "vs")
    assert (tmp_path / "vs").is_dir()
    assert store.count() == 0
    assert store.maintain() == {"created": [], "optimized": False}


def test_add_then_reopen(tmp_path):
    store = VectorStore(tmp_path / "vs")
    _add(store, ["a", "b", "c"])
    assert store.count() == 3
    reopened = VectorStore(tmp_path / "vs")
    assert reopened.count() == 3


def test_same_id_replaces_row(tmp_path):
    store = VectorStore(tmp_path / "vs")
    _add(store, ["a", "b"], ["old a", "old b"])
    _add(store, ["b", "c"], ["new b", "new c"])
    assert store.count() == 3
    assert _documents(store) == {"a": "old a", "b": "new b", "c": "new c"}


def test_length_mismatch_raises(tmp_path):
    store = VectorStore(tmp_path / "vs")
    with pytest.raises(ValueError, match="length mismatch"):
        store.add_chunks(["a", "b"], [[0.0] * DIM], ["x", "y"], [_meta(0), _meta(1)])


def test_empty_add_is_noop(tmp_path):
    store = VectorStore(tmp_path / "vs")
    store.add_chunks([], [], [], [])
    assert store.count() == 0


def test_delete_and_clear(tmp_path):
    store = VectorStore(tmp_path / "vs")
    _add(store, ["a", "b", "it's"])
    store.delete_chunks(["a", "it's"])
    assert set(_documents(store)) == {"b"}
    store.clear()
    assert store.count() == 0
    _add(store, ["z"])
    assert store.count() == 1


def test_maintain_creates_text_and_filter_indexes_once(tmp_path):
    store = VectorStore(tmp_path / "vs")
    _add(store, [f"c{i}" for i in range(20)])
    first = store.maintain()
    assert set(first["created"]) == {"fts:document", "btree:channel_id", "btree:start_time"}
    second = store.maintain()
    assert second == {"created": [], "optimized": True}
