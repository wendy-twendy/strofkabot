"""The search-quality check runs end to end on a synthetic history (no API calls)."""

from __future__ import annotations

import json

from strofkabot.rag import evaluate
from tests.rag.test_search import embed, store_dir  # noqa: F401  (fixture)


def test_summary_metrics():
    s = evaluate._summary([1, 3, None, 10], [0.01, 0.02, 0.03, 0.04])
    assert s["n"] == 4
    assert s["r@1"] == 0.25 and s["r@5"] == 0.5 and s["r@8"] == 0.5 and s["r@20"] == 0.75
    assert abs(s["mrr"] - (1 + 1 / 3 + 1 / 10) / 4) < 1e-9


async def test_run_scores_every_method(store_dir, tmp_path, monkeypatch, capsys):  # noqa: F811
    eval_dir = tmp_path / "search_eval"
    eval_dir.mkdir()
    monkeypatch.setattr(evaluate, "RAG_VECTOR_STORE_DIR", store_dir)
    monkeypatch.setattr(evaluate, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(evaluate, "QUESTIONS", eval_dir / "questions.jsonl")
    monkeypatch.setattr(evaluate, "VECTORS", eval_dir / "vectors.jsonl")

    questions = [
        ("c2", "kur shkuam ne plazh", "when did we go to the beach plazh", [222222222222222222]),
        ("c3", "kush e humbi penalltin shpetimi", "who missed the penalty", []),
        ("c5", "cfare thane per albumin e ri", "what about the new album albumi", []),
    ]
    for cid, q, alt, people in questions:
        row = {"chunk_id": cid, "question": q, "alt": alt, "kind": "other", "people_ids": people}
        evaluate._append_jsonl(evaluate.QUESTIONS, row)
        evaluate._append_jsonl(
            evaluate.VECTORS, {"chunk_id": cid, "q": embed(q), "alt": embed(alt)}
        )

    assert await evaluate.run(rerank=False, model="unused", limit=None) == 0

    out = capsys.readouterr().out
    assert "3 questions (1 about specific people)" in out
    assert "kur shkuam" not in out  # question text is never printed
    saved = json.loads(next(eval_dir.glob("results-*.json")).read_text())
    summary = saved["summary"]
    assert set(summary) >= {
        "vector exact",
        "text",
        "hybrid",
        "hybrid, 2 phrasings",
        "people subset: + people filter",
    }
    assert summary["hybrid, 2 phrasings"]["r@5"] == 1.0
    assert saved["ranks"]["c3"]["text"] <= 3
