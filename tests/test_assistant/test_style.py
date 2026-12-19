"""Tone examples: loading the private pool, picking a few per request, rendering."""

import json

from strofkabot.assistant.style import StyleExample, load_examples, pick, render_examples


def test_load_examples_skips_bad_lines_and_missing_file(tmp_path):
    assert load_examples(tmp_path / "missing.jsonl") == []
    path = tmp_path / "v.jsonl"
    rows = [{"context": "a", "reply": "b"}, {"reply": "  "}, {"context": None, "reply": "c"}]
    path.write_text("\n".join([json.dumps(r) for r in rows] + ["not json", ""]), encoding="utf-8")
    assert load_examples(path) == [StyleExample("a", "b"), StyleExample("", "c")]


def test_pick_depends_on_request_and_never_repeats_within_one():
    pool = [StyleExample("", str(i)) for i in range(40)]
    first = pick(pool, 6, "request-1")
    assert len(first) == 6 and len(set(first)) == 6
    assert pick(pool, 6, "request-1") == first  # same request, same examples
    assert pick(pool, 6, "request-2") != first
    assert pick(pool, 6, "x") != pick(pool, 6, "y") or pick(pool, 6, "z") != pick(pool, 6, "x")
    assert pick(pool[:3], 6, "r") and len(pick(pool[:3], 6, "r")) == 3
    assert pick([], 6, "r") == [] and pick(pool, 0, "r") == []


def test_pick_avoids_topic_overlap_when_enough_disjoint_examples():
    pool = [
        StyleExample("politics debate", "politician punchline"),
        StyleExample("coffee shop", "espresso jab"),
        StyleExample("football match", "referee joke"),
        StyleExample("weather forecast", "umbrella line"),
    ]
    chosen = pick(pool, 2, "req-1", avoid_text="what do you think about politics?")
    assert len(chosen) == 2
    assert all("politics" not in ex.context for ex in chosen)
    # falls back gracefully when fewer than k disjoint examples exist
    all_three = pick(pool[:3], 3, "req-1", avoid_text="politics coffee")
    assert len(all_three) == 3 and len(set(all_three)) == 3


def test_render_examples_trims_long_context_and_strips_emojis():
    text = render_examples(
        [
            StyleExample("x" * 300, "reply :custom_emoji: ❤️ ||hidden||"),
            StyleExample("ctx", ":only_emoji:"),
        ]
    )
    assert text.startswith('- to "' + "x" * 139 + '…": reply hidden')
    assert ":custom_emoji:" not in text and "❤️" not in text and "||" not in text
    assert "ctx" not in text  # empty reply after stripping is skipped
