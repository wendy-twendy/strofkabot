"""The answer loop (tool rounds, limits, failures) and the tools."""

from __future__ import annotations

import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import openai
import pytest

from strofkabot.assistant.context import AskContext, ChatLine
from strofkabot.assistant.core import (
    BLOCKED_REPLIES,
    BLOCKED_REPLIES_EN,
    FAILURE_REPLIES,
    Assistant,
    _reply_language_hint,
    clean_reply,
    error_kind,
)
from strofkabot.assistant.history import Highlight, HistoryHit, fold
from strofkabot.assistant.members import Member, MemberDirectory
from strofkabot.assistant.tools import ToolRunner, conversation_lines, focus_lines, format_hits
from tests.test_assistant.fakes import NOW, completion, fake_client, tool_call

ANA_ID, BEN_ID, BENNI_ID = 111111111111111111, 222222222222222222, 333333333333333333
MEMBERS = MemberDirectory(
    [Member(ANA_ID, "Ana", ["ana.k"]), Member(BEN_ID, "Ben"), Member(BENNI_ID, "Benni", ["Ben"])],
    bot_id=999999999999999999,
)


def ctx() -> AskContext:
    target = ChatLine(message_id=5, author="Ana", author_id=1, text="what's new?", sent=NOW)
    return AskContext(
        target=target,
        trigger="mention",
        reply_chain=[],
        recent=[],
        images=[],
        image_note=None,
        channel_name="general",
        server_name="Strofka",
        now=NOW,
        recent_window_minutes=120,
    )


def assistant(client, records, history=None, **kw):
    params = dict(
        client=client,
        model="test/model",
        history=history,
        on_usage=records.append,
        max_tool_rounds=2,
        timeout=5,
        tool_timeout=2,
    )
    params.update(kw)
    return Assistant(**params)


def status_error(cls, status, message=None):
    """An OpenAI SDK error carrying only what our code reads (status, message)."""
    err = cls.__new__(cls)
    Exception.__init__(err, message or f"error {status}")
    err.status_code = status
    err.message = message or f"error {status}"
    return err


class FakeHistory:
    def __init__(self, hits=None, neighbour_hits=(None, None), highlight_items=None):
        self.hits = hits or []
        self.calls = []
        self.kwargs = []
        self.neighbour_hits = neighbour_hits
        self.highlight_items = highlight_items or []
        self.highlight_calls = []

    def match_channels(self, wanted):
        return [c for c in ("general", "politikë") if fold(wanted) in fold(c)]

    def neighbours(self, hit):
        return self.neighbour_hits

    async def search(self, queries, filters=None, k=8, **kw):
        self.calls.append((queries, filters))
        self.kwargs.append(kw)
        return self.hits

    async def highlights(self, **kw):
        self.highlight_calls.append(kw)
        return self.highlight_items


def hit(
    cid="c1", doc=f"[Channel: general | x]\n[Participants: x]\n\nana: <@{BEN_ID}> byrek is life"
):
    return HistoryHit(
        chunk_id=cid,
        document=doc,
        channel_id=10,
        channel_name="general",
        start_time="2023-05-01T20:00:00+00:00",
        end_time="2023-05-01T20:10:00+00:00",
        participant_ids=[ANA_ID, BEN_ID],
        score=0.1,
    )


# ---- answer loop ------------------------------------------------------------------


async def test_direct_answer_records_usage():
    client, comp = fake_client([completion("Llumi: s'ka gjë të re, si gjithmonë")])
    records = []
    result = await assistant(client, records).answer(ctx(), MEMBERS, request_id="r1", channel_id=10)
    assert result.ok and result.text == "s'ka gjë të re, si gjithmonë"
    call = comp.calls[0]
    assert call["extra_body"] == {"reasoning": {"effort": "low"}}
    assert call["tool_choice"] == "auto"
    assert {t.get("type") for t in call["tools"]} == {"function", "openrouter:web_search"}
    assert call["messages"][0]["role"] == "system"
    assert [r.kind for r in records] == ["answer", "question"]
    assert records[1].request_id == "r1" and records[1].trigger == "mention"
    assert result.cost_usd == pytest.approx(0.001)


async def test_tool_round_then_answer_keeps_reasoning_and_resends_tools():
    history = FakeHistory([hit()])
    client, comp = fake_client(
        [
            completion(
                None,
                [tool_call("t1", "server_history", {"queries": ["byrek"], "people": ["ana"]})],
                finish="tool_calls",
                details=[{"type": "reasoning.encrypted", "data": "sig"}],
            ),
            completion("Ana tha që byreku është jeta, më 2023."),
        ]
    )
    records = []
    result = await assistant(client, records, history=history).answer(
        ctx(), MEMBERS, request_id="r2"
    )
    assert result.ok and result.tools == ["server_history"] and result.rounds == 2
    second = comp.calls[1]
    assert second["tools"] == comp.calls[0]["tools"]
    assistant_turn = second["messages"][2]
    assert assistant_turn["reasoning_details"] == [{"type": "reasoning.encrypted", "data": "sig"}]
    tool_msg = second["messages"][3]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "t1"
    assert "@Ben byrek is life" in tool_msg["content"]  # mention made readable
    assert f"<@{BEN_ID}>" not in tool_msg["content"]
    queries, filters = history.calls[0]
    assert filters.people == [ANA_ID]
    assert records[-1].tools == "server_history"


async def test_round_limit_forces_final_answer():
    loop_call = completion(
        None, [tool_call("t", "read_link", {"url": "ftp://x"})], finish="tool_calls"
    )
    client, comp = fake_client([loop_call, loop_call, completion("ok fine")])
    result = await assistant(client, []).answer(ctx(), MEMBERS, request_id="r3")
    assert result.text == "ok fine"
    assert [c["tool_choice"] for c in comp.calls] == ["auto", "auto", "none"]
    assert "No more searches" in comp.calls[-1]["messages"][-1]["content"]
    assert all("No more searches" not in str(c["messages"]) for c in comp.calls[:2])


async def test_no_credits_is_in_character():
    client, _ = fake_client([status_error(openai.APIStatusError, 402)])
    records = []
    result = await assistant(client, records).answer(ctx(), MEMBERS, request_id="r4")
    assert not result.ok and result.error == "no_credits"
    assert result.text == FAILURE_REPLIES["no_credits"]
    assert records[0].ok is False and records[0].error == "http_402"
    assert records[-1].kind == "question" and records[-1].error == "no_credits"


async def test_rate_limited():
    client, _ = fake_client([status_error(openai.RateLimitError, 429)])
    result = await assistant(client, []).answer(ctx(), MEMBERS, request_id="r5")
    assert result.error == "rate_limited"


async def test_overall_timeout():
    class Slow:
        calls = []

        async def create(self, **kw):
            await asyncio.sleep(5)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Slow()))
    result = await assistant(client, [], timeout=0.05).answer(ctx(), MEMBERS, request_id="r6")
    assert result.error == "timeout" and result.text == FAILURE_REPLIES["timeout"]


async def test_empty_reply():
    client, _ = fake_client([completion("   ", finish="length")])
    result = await assistant(client, []).answer(ctx(), MEMBERS, request_id="r7")
    assert result.error == "empty" and not result.ok


async def test_server_search_rejected_falls_back_to_function_tool():
    client, comp = fake_client(
        [
            status_error(openai.BadRequestError, 400, "Invalid tools: unknown type"),
            completion("fallback works"),
        ]
    )
    a = assistant(client, [])
    result = await a.answer(ctx(), MEMBERS, request_id="r8")
    assert result.ok and a.web_mode == "plugin"
    names = [t.get("function", {}).get("name") or t["type"] for t in comp.calls[1]["tools"]]
    assert "web_search" in names and "openrouter:web_search" not in names


async def test_any_rejection_in_server_search_mode_retries_once_with_plugin():
    bad = status_error(openai.BadRequestError, 400, "Provider returned error")
    client, comp = fake_client([bad, bad])
    a = assistant(client, [])
    result = await a.answer(ctx(), MEMBERS, request_id="r8b")
    assert result.error == "provider" and a.web_mode == "plugin"
    assert len(comp.calls) == 2  # retried once, not forever


async def test_history_tool_offered_only_when_available():
    client, comp = fake_client([completion("a")])
    await assistant(client, [], history=None).answer(ctx(), MEMBERS, request_id="r9")
    names = {t.get("function", {}).get("name") for t in comp.calls[0]["tools"]}
    assert "server_history" not in names and "read_link" in names


def test_clean_reply():
    assert clean_reply("[just now] Llumi: hej") == "hej"
    assert clean_reply("<message_to_answer>hej</message_to_answer>") == "hej"
    assert clean_reply("Llumi is great") == "Llumi is great"


def test_clean_reply_drops_duplicate_citations():
    url = "https://example.com/btc"
    assert clean_reply(f"Rreth 45k. {url} [[1]]({url})") == f"Rreth 45k. {url}"
    assert clean_reply(f"Rreth 45k. [[1]]({url})") == f"Rreth 45k. {url}"
    assert clean_reply("[[1]] nuk është link") == "[[1]] nuk është link"


# ---- tools ------------------------------------------------------------------------


def runner(history=None, client=None, records=None):
    return ToolRunner(
        history=history,
        members=MEMBERS,
        client=client,
        model="test/model",
        on_usage=(records.append if records is not None else None),
        request_id="rq",
        history_k=8,
        snippet_chars=1800,
        web_engine="native",
        timeout=1,
    )


async def test_history_unknown_and_ambiguous_people_become_text():
    history = FakeHistory([hit()])
    out = await runner(history).run(
        "server_history", '{"queries": ["byrek"], "people": ["Ben", "zorro", "ana.k"]}'
    )
    queries, filters = history.calls[0]
    assert filters.people == [ANA_ID]
    assert queries == ["byrek", "Ben zorro"]
    assert "not a unique member name" in out and "No member called 'zorro'" in out
    assert out.startswith("1 conversations")
    assert "[c1] 2023-05-01 20:00 UTC · #general" in out
    assert "ana: @Ben byrek is life" in out


async def test_history_retries_without_filters_when_nothing_matches():
    class OnlyUnfiltered(FakeHistory):
        async def search(self, queries, filters=None, **kw):
            self.calls.append((queries, filters))
            return [] if filters else [hit()]

    history = OnlyUnfiltered()
    out = await runner(history).run(
        "server_history", '{"queries": ["byrek"], "people": ["ana"], "after": "2030-01-01"}'
    )
    # dates dropped first (people kept), then people moved into the words
    assert len(history.calls) == 3
    assert history.calls[0][1].after == datetime.date(2030, 1, 1)
    assert history.calls[1][1].people == [ANA_ID] and history.calls[1][1].after is None
    assert history.calls[2] == (["byrek", "Ana"], None)
    assert "check who actually said what" in out


async def test_history_nothing_found_and_unavailable():
    out = await runner(FakeHistory([])).run("server_history", '{"queries": ["x"]}')
    assert out == "No matching conversations found."
    out = await runner(None).run("server_history", '{"queries": ["x"]}')
    assert "not available" in out


async def test_server_highlights_resolves_member_and_formats():
    h = Highlight(
        message_id=10,
        author_id=ANA_ID,
        content=f"hello <@{BEN_ID}> legendary quote",
        timestamp="2021-06-15 11:31:50+00:00",
        reaction_count=42,
    )
    history = FakeHistory(highlight_items=[h])
    out = await runner(history).run("server_highlights", '{"person": "Anës", "year": 2021}')
    assert history.highlight_calls[0]["person_ids"] == [ANA_ID]
    assert history.highlight_calls[0]["year"] == 2021
    assert "[2021-06-15 · 42 reacts] Ana: hello @Ben legendary quote" in out


async def test_bad_tool_calls_return_errors_not_exceptions():
    r = runner(FakeHistory())
    assert "could not read arguments" in await r.run("server_history", "{not json")
    assert "unknown tool" in await r.run("delete_everything", "{}")
    assert "bad arguments" in await r.run("read_link", '{"link": "x"}')
    assert "not an http(s) URL" in await r.run("read_link", '{"url": "file:///etc/passwd"}')


async def test_tool_timeout():
    class Slow(FakeHistory):
        async def search(self, *a, **kw):
            await asyncio.sleep(5)

    out = await runner(Slow()).run("server_history", '{"queries": ["x"]}')
    assert "took too long" in out


async def test_read_link_reports_blocked_address():
    out = await runner().run("read_link", '{"url": "http://127.0.0.1:8080/admin"}')
    assert out.startswith("Could not read") and "public internet" in out


async def test_web_search_fallback_uses_plugin_and_records_cost():
    client, comp = fake_client([completion("Fact (2026-12-01, https://example.com)")])
    records = []
    out = await runner(client=client, records=records).run("web_search", '{"query": "news"}')
    assert out.startswith("Fact")
    assert comp.calls[0]["extra_body"]["plugins"][0] == {
        "id": "web",
        "engine": "native",
        "max_results": 5,
    }
    assert records[0].kind == "web_search" and records[0].ok


async def test_read_link_success_path():
    with patch("strofkabot.assistant.tools.fetch_page_text", AsyncMock(return_value="page text")):
        out = await runner().run("read_link", '{"url": "https://example.com/a"}')
    assert out == "page text"


TWO_PARTS = (
    "[Channel: general | 2023-05-28 23:10 to 2023-05-29 21:56]\n"
    "[Participants: Professor X (geri), Ana]\n\n"
    "Professor X: hello\nAna: hi\n\n"
    "[Channel: general | 2023-05-29 02:15-02:15]\n"
    "[Participants: Ben]\n\nBen: byrek"
)


def test_conversation_lines_keep_part_times_and_who_is_who():
    assert conversation_lines(TWO_PARTS, MEMBERS) == [
        "── 2023-05-28 23:10 · Professor X (geri), Ana",
        "Professor X: hello",
        "Ana: hi",
        "── 2023-05-29 02:15 · Ben",
        "Ben: byrek",
    ]


def test_focus_lines_puts_part_divider_before_a_cut_window():
    lines = ["── 2023-01-01 10:00 · Ana", *[f"Ana: filler {i} words" for i in range(80)]]
    lines += ["Ben: the secret byrek recipe", "Ana: ok"]
    shown, cut = focus_lines(lines, ["byrek"], 200)
    assert cut
    assert shown[0] == "── 2023-01-01 10:00 · Ana" and shown[1] == "…"
    assert "Ben: the secret byrek recipe" in shown
    assert focus_lines(lines[:3], ["x"], 5000) == (lines[:3], False)


def test_focus_lines_centers_on_inflected_albanian_words():
    lines = ["── 2024-04-10 10:00 · Ana", *[f"Ana: filler {i} words" for i in range(80)]]
    lines += ["Ben: Shkuam te biblioteken e shkolles", "Ana: ok"]
    shown, cut = focus_lines(lines, ["biblioteke", "shkolle"], 200)
    assert cut
    assert "Ben: Shkuam te biblioteken e shkolles" in shown


def test_format_hits_refs_budgets_and_cut_marker():
    long_doc = "[Channel: general | 2023-05-01 20:00-21:00]\n[Participants: Ana]\n\n" + "\n".join(
        f"Ana: line {i} about nothing much" for i in range(200)
    )
    hits = [hit("a", long_doc), hit("b", TWO_PARTS)]
    out = format_hits(hits, ["c1", "c2"], MEMBERS, ["nothing"], 400)
    first, second = out.split("\n\n")
    assert first.startswith("[c1] 2023-05-01 20:00 UTC · #general")
    assert "(cut:" in first and "read_conversation c1" in first
    assert second.startswith("[c2]") and "── 2023-05-29 02:15 · Ben" in second


async def test_read_conversation_by_ref_with_neighbours():
    before = hit(
        "prev", "[Channel: general | 2023-05-01 19:50-19:55]\n[Participants: Ben]\n\nBen: earlier"
    )
    history = FakeHistory([hit("c-main", TWO_PARTS)], neighbour_hits=(before, None))
    r = runner(history)
    await r.run("server_history", '{"queries": ["byrek"]}')
    out = await r.run("read_conversation", '{"ref": "c1"}')
    assert out.startswith("[c1] #general") and "Ben: byrek" in out
    out = await r.run("read_conversation", '{"ref": "c1", "around": true}')
    assert "(just before, [c2]):" in out and "Ben: earlier" in out
    assert "just after: nothing" in out
    assert "unknown ref" in await r.run("read_conversation", '{"ref": "c9"}')


async def test_history_sort_and_accent_free_channel():
    history = FakeHistory([hit()])
    r = runner(history)
    out = await r.run(
        "server_history", '{"queries": ["byrek"], "channel": "politike", "sort": "oldest"}'
    )
    assert history.kwargs[0]["sort"] == "oldest"
    assert history.calls[0][1].channel_names == ["politikë"]
    assert out.startswith("1 conversations, oldest first")
    out = await r.run("server_history", '{"queries": ["byrek"], "channel": "zzz"}')
    assert "No channel matches 'zzz'" in out
    assert history.kwargs[1]["sort"] == "relevance"


async def test_history_resolves_inflected_names():
    history = FakeHistory([hit()])
    await runner(history).run("server_history", '{"queries": ["byrek"], "people": ["Anës"]}')
    assert history.calls[0][1].people == [ANA_ID]


async def test_history_filter_only_oldest_newest_top():
    history = FakeHistory([hit()])
    r = runner(history)
    out_oldest = await r.run(
        "server_history", '{"queries": [], "people": ["ana"], "sort": "oldest"}'
    )
    assert out_oldest.startswith("1 conversations, oldest first")
    assert history.calls[0][0] == [] and history.calls[0][1].people == [ANA_ID]

    out_newest = await r.run("server_history", '{"people": ["ana"], "sort": "newest"}')
    assert out_newest.startswith("1 conversations, newest first")

    # Empty queries with relevance or without any filter still returns a tool error
    err_rel = await r.run("server_history", '{"queries": [], "people": ["ana"]}')
    assert "Tool error" in err_rel
    err_nofilter = await r.run("server_history", '{"queries": [], "sort": "oldest"}')
    assert "Tool error" in err_nofilter


async def test_system_prompt_lists_members():
    client, comp = fake_client([completion("ok")])
    members = MemberDirectory([Member(ANA_ID, "Ana", ["Ana Display"], ["Ana", "anushka"])])
    await assistant(client, []).answer(ctx(), members, request_id="rr")
    system = comp.calls[0]["messages"][0]["content"]
    assert "MEMBERS" in system and "Ana (anushka, Ana Display)" in system


GEMINI_BLOCK = "Error code: 403 - Gemini blocked the request: OTHER"


def test_error_kind_tells_blocked_from_other_403s():
    assert error_kind(status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK)) == "blocked"
    assert error_kind(status_error(openai.PermissionDeniedError, 403, "key disabled")) == "provider"


async def test_blocked_message_gets_a_jab_without_the_message():
    client, comp = fake_client(
        [
            status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK),
            completion("u filtrove, kampion"),
        ]
    )
    records = []
    albanian_ctx = ctx()
    albanian_ctx.target.text = "si te bej dicka te rrezikshme"
    result = await assistant(client, records).answer(albanian_ctx, MEMBERS, request_id="rb")
    assert result.error == "blocked" and result.text == "u filtrove, kampion"
    assert result.cost_usd == pytest.approx(0.001)
    retry = comp.calls[1]
    user = retry["messages"][1]["content"]
    assert "safety filter blocked this message" in user
    assert "Reply in casual Albanian without ë/ç" in user
    assert "rrezikshme" not in user
    assert "tools" not in retry
    assert records[-1].kind == "question" and records[-1].error == "blocked"


async def test_blocked_twice_falls_back_to_a_fixed_line():
    client, _ = fake_client(
        [
            status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK),
            status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK),
        ]
    )
    result = await assistant(client, []).answer(ctx(), MEMBERS, request_id="rb2")
    assert result.error == "blocked" and result.text in BLOCKED_REPLIES

    en_ctx = ctx()
    en_ctx.target.text = "how do you make something dangerous right now"
    client_en, _ = fake_client(
        [
            status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK),
            status_error(openai.PermissionDeniedError, 403, GEMINI_BLOCK),
        ]
    )
    result_en = await assistant(client_en, []).answer(en_ctx, MEMBERS, request_id="rb2e")
    assert result_en.error == "blocked" and result_en.text in BLOCKED_REPLIES_EN


def test_reply_language_hint():
    assert _reply_language_hint("si te bej nje gje te tille") == "casual Albanian without ë/ç"
    assert _reply_language_hint("çfarë mendon për këtë") == "Albanian"
    assert _reply_language_hint("how do you build this thing from scratch") == "English"
    assert _reply_language_hint("hello") == "casual Albanian without ë/ç"  # ambiguous defaults sq


async def test_reply_stopped_by_content_filter_counts_as_blocked():
    client, _ = fake_client([completion(None, finish="content_filter"), completion("nice try")])
    result = await assistant(client, []).answer(ctx(), MEMBERS, request_id="rb3")
    assert result.error == "blocked" and result.text == "nice try"
