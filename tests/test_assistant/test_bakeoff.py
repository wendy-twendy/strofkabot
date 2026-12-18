"""The model comparison runs end to end with a fake API (no network, no cost)."""

from __future__ import annotations

from strofkabot.assistant import bakeoff
from strofkabot.rag.search import SearchFilters
from tests.test_assistant.fakes import completion, fake_client


async def test_fake_history_matches_words_and_people():
    hits = await bakeoff.FakeHistory().search(["Durrës", "plazh"])
    assert hits and hits[0].chunk_id in {"h1", "h2"}
    only_blerta = await bakeoff.FakeHistory().search(
        ["pica ananas"], SearchFilters(people=[bakeoff.PEOPLE["Blerta"]])
    )
    assert [h.chunk_id for h in only_blerta] == ["h3"]
    assert await bakeoff.FakeHistory().search(["Hëna"]) == []


def test_every_case_builds_a_context():
    for case in bakeoff.CASES:
        ctx = bakeoff.build_context(case)
        assert ctx.target.text == case.text
        assert len(ctx.images) == (1 if case.image else 0)
    assert len(bakeoff.CASES) == 15


async def test_writes_side_by_side_file(tmp_path, monkeypatch, capsys):
    client, _ = fake_client([completion(f"answer {i}") for i in range(4)])
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(bakeoff, "AsyncOpenAI", lambda **kw: client)
    monkeypatch.setattr(bakeoff, "RAG_VECTOR_STORE_DIR", tmp_path / "vector_store")
    assert await bakeoff.main_async(["a/model-one", "b/model-two"], only=[1, 13]) == 0
    out = next((tmp_path / "bakeoff").glob("bakeoff-*.md")).read_text()
    assert "## 1. trap: unrelated recent chat" in out
    assert "## 2. image" in out
    assert "**model-one**" in out and "**model-two**" in out
    assert "| a/model-one |" in out
    assert "written to" in capsys.readouterr().out
