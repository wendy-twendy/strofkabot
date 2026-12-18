"""Member lookup and the AI usage log."""

from __future__ import annotations

import datetime
from types import SimpleNamespace

from strofkabot.assistant.members import Member, MemberDirectory
from strofkabot.assistant.usage import CallRecord, UsageLog, usage_fields

A, B, C, BOT = 111111111111111111, 222222222222222222, 333333333333333333, 999999999999999999


def directory() -> MemberDirectory:
    return MemberDirectory(
        [
            Member(A, "Shpëtimi", ["shpetim99", "Shpati"]),
            Member(B, "Bora", ["bora.k", "Borka"]),
            Member(C, "Ceni", ["Borka"]),  # shared nickname → ambiguous
        ],
        bot_id=BOT,
    )


def test_resolve_is_accent_and_case_insensitive():
    d = directory()
    assert d.resolve("shpetimi") == [A]
    assert d.resolve("@SHPATI") == [A]
    assert d.resolve("borka") == [B, C]
    assert d.resolve("nobody") == []
    assert d.resolve(str(B)) == [B]


def test_readable_rewrites_mentions_channels_roles_emoji():
    d = directory()
    text = f"<@{A}> and <@!{B}> in <#555555555555555555> cc <@&777777777777777777> <:kek:123456789012345678>"
    out = d.readable(text, channel_names={555555555555555555: "general"})
    assert out == "@Shpëtimi and @Bora in #general cc @role :kek:"


def test_name_of_bot_and_unknown():
    d = directory()
    assert d.name_of(BOT) == "Llumi"
    assert d.name_of(123456789012345678, "Someone") == "Someone"
    assert d.name_of(123456789012345678) == "user-5678"


def test_from_guild_prefers_custom_nickname_and_keeps_former_members():
    guild = SimpleNamespace(
        members=[SimpleNamespace(id=A, display_name="Shp", name="shpetim99", global_name=None)]
    )
    d = MemberDirectory.from_guild(guild, {A: ["Shpëtimi"], B: ["Bora"]}, bot_id=BOT)
    assert d.name_of(A) == "Shpëtimi"
    assert d.resolve("shp") == [A]
    assert d.name_of(B) == "Bora"  # left the server, still known from nicknames


def test_usage_fields_from_dict_and_object():
    as_dict = {
        "prompt_tokens": 1200,
        "completion_tokens": 80,
        "cost": 0.0042,
        "prompt_tokens_details": {"cached_tokens": 1000},
        "completion_tokens_details": {"reasoning_tokens": 50},
        "server_tool_use": {"web_search_requests": 2},
    }
    fields = usage_fields(as_dict)
    assert fields == {
        "prompt_tokens": 1200,
        "cached_tokens": 1000,
        "reasoning_tokens": 50,
        "completion_tokens": 80,
        "cost_usd": 0.0042,
        "web_searches": 2,
    }
    as_obj = SimpleNamespace(prompt_tokens=5, completion_tokens=1, model_extra={"cost": 0.001})
    assert usage_fields(as_obj)["cost_usd"] == 0.001
    assert usage_fields(None)["cost_usd"] is None


async def test_usage_log_summary(tmp_path):
    log = UsageLog(tmp_path / "db.sqlite3")
    await log.write(
        CallRecord("answer", "m1", True, 1.0, cost_usd=0.01, web_searches=1, request_id="r1")
    )
    await log.write(CallRecord("answer", "m1", True, 2.0, cost_usd=0.02, request_id="r1"))
    await log.write(
        CallRecord("query_embedding", "emb", True, 0.2, cost_usd=0.0001, request_id="r1")
    )
    await log.write(
        CallRecord("question", "m1", True, 4.0, tools="server_history,web_search", request_id="r1")
    )
    await log.write(CallRecord("answer", "m1", False, 0.5, error="http_402", request_id="r2"))
    await log.write(CallRecord("question", "m1", False, 0.6, error="no_credits", request_id="r2"))
    old = CallRecord("answer", "m1", True, 1.0, cost_usd=5.0)
    old.at = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=30)).isoformat()
    await log.write(old)

    s = await log.summary(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=7))
    assert s["questions"] == 2
    assert s["failed_questions"] == 1
    assert s["calls"] == 4  # model + embedding calls, not question rows
    assert s["failures"] == 1
    assert abs(s["cost_usd"] - 0.0301) < 1e-9  # the 30-day-old call is excluded
    assert s["web_searches"] == 1
    assert s["tools"] == {"server_history": 1, "web_search": 1}
    assert {e["error"] for e in s["errors"]} == {"http_402", "no_credits"}


async def test_add_is_fire_and_forget(tmp_path):
    log = UsageLog(tmp_path / "db.sqlite3")
    log.add(CallRecord("answer", "m", True, 1.0, cost_usd=0.5))
    await log.flush()
    s = await log.summary(datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1))
    assert s["cost_usd"] == 0.5


async def test_claim_alert_once_per_period(tmp_path):
    log = UsageLog(tmp_path / "db.sqlite3")
    day = datetime.timedelta(days=1)
    assert await log.claim_alert("no_credits", day) is True
    assert await log.claim_alert("no_credits", day) is False
    assert await log.claim_alert("other", day) is True
    # survives a restart (new object, same file)
    assert await UsageLog(tmp_path / "db.sqlite3").claim_alert("no_credits", day) is False
    assert await log.claim_alert("no_credits", datetime.timedelta(seconds=0)) is True


def test_resolve_albanian_case_forms():
    d = MemberDirectory(
        [
            Member(1, "geri", ["Professor P"], ["geri"]),
            Member(2, "dejv", ["dave_a7x", "dejvi"], ["dejv", "dejvi"]),
            Member(3, "papa", ["Gogo"], ["papa"]),
            Member(4, "Ana", [], []),
            Member(5, "Ani", [], []),
        ]
    )
    for name, expected in [("gerrin", [1]), ("dejvit", [2]), ("papës", [3]), ("papes", [3])]:
        assert d.resolve(name) == expected, name
    assert d.resolve("Anës") == []  # could be Ana or Ani: no guess
    assert d.resolve("Ana") == [4]  # exact match wins
    assert d.resolve("zzzzit") == []


def test_roster_lists_regulars_only():
    d = MemberDirectory(
        [Member(1, "geri", ["Professor P", "geri"], ["geri", "gerri"]), Member(2, "x", ["X"])]
    )
    assert d.roster() == "geri (gerri, Professor P)"
