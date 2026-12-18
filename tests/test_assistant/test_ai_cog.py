"""When Llumi answers, what it sends, alerts and !aistats."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from strofkabot.assistant.core import FAILURE_REPLIES, Answer
from strofkabot.assistant.usage import CallRecord, UsageLog
from strofkabot.cogs.ai import BUSY_REPLY, EMPTY_MENTION_REPLY, NO_CREDITS_ALERT, AICog
from tests.test_assistant.fakes import BOT_ID, FakeChannel, message, user

ANA = user(111111111111111111, "Ana")
BOT_USER = user(BOT_ID, "Llumi", bot=True)


class FakeAssistant:
    def __init__(self, answer: Answer | None = None, delay: float = 0):
        self.result = answer or Answer(text="përgjigje", ok=True)
        self.delay = delay
        self.contexts = []

    async def answer(self, ctx, members, *, request_id, channel_id=None):
        self.contexts.append(ctx)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.result


@pytest.fixture
def make_cog(tmp_path):
    def _make(assistant=None, usage=True):
        bot = SimpleNamespace(user=BOT_USER)
        log = UsageLog(tmp_path / "db.sqlite3") if usage else None
        return AICog(bot, db=None, logger=logging.getLogger("test"), assistant=assistant, usage=log)

    return _make


async def test_mention_is_answered_with_mention_removed(make_cog):
    assistant = FakeAssistant()
    cog = make_cog(assistant)
    ch = FakeChannel()
    msg = message(1, ANA, f"<@{BOT_ID}> a bie shi sot?", 0, ch)
    msg.mentions = [BOT_USER]
    await cog.on_message(msg)
    assert msg.replies == ["përgjigje"]
    ctx = assistant.contexts[0]
    assert ctx.trigger == "mention" and ctx.target.text == "a bie shi sot?"


async def test_empty_mention_gets_short_reply(make_cog):
    assistant = FakeAssistant()
    cog = make_cog(assistant)
    msg = message(1, ANA, f"<@{BOT_ID}>", 0, FakeChannel())
    msg.mentions = [BOT_USER]
    await cog.on_message(msg)
    assert msg.replies == [EMPTY_MENTION_REPLY]
    assert assistant.contexts == []


async def test_reply_to_llumi_is_answered_reply_to_others_is_not(make_cog):
    assistant = FakeAssistant()
    cog = make_cog(assistant)
    ch = FakeChannel()
    mine = message(1, BOT_USER, "earlier answer", 5, ch)
    theirs = message(2, ANA, "a human message", 4, ch)
    to_bot = message(3, ANA, "pse?", 1, ch, reply_to=mine)
    to_human = message(4, ANA, "ok", 0, ch, reply_to=theirs)
    await cog.on_message(to_bot)
    await cog.on_message(to_human)
    assert to_bot.replies == ["përgjigje"] and to_human.replies == []
    assert assistant.contexts[0].trigger == "reply"


async def test_bots_and_commands_are_ignored(make_cog):
    assistant = FakeAssistant()
    cog = make_cog(assistant)
    other_bot = user(555555555555555555, "OtherBot", bot=True)
    m1 = message(1, other_bot, f"<@{BOT_ID}> hi", 0, FakeChannel())
    m1.mentions = [BOT_USER]
    m2 = message(2, ANA, f"!stats <@{BOT_ID}>", 0, FakeChannel())
    m2.mentions = [BOT_USER]
    await cog.on_message(m1)
    await cog.on_message(m2)
    assert assistant.contexts == []


async def test_busy_channel_reply(make_cog):
    cog = make_cog(FakeAssistant(delay=0.2))
    ch = FakeChannel()
    first = message(1, ANA, "q1", 1, ch)
    second = message(2, ANA, "q2", 0, ch)
    await asyncio.gather(cog.answer(first, "q1", "ask"), cog.answer(second, "q2", "ask"))
    assert first.replies == ["përgjigje"]
    assert second.replies == [BUSY_REPLY]


async def test_ask_nc_flag_drops_recent_chat(make_cog):
    assistant = FakeAssistant()
    cog = make_cog(assistant)
    ch = FakeChannel()
    message(1, ANA, "background", 3, ch)
    msg = message(2, ANA, "!ask -nc sa është ora", 0, ch)
    ctx = SimpleNamespace(message=msg, send=None)
    await cog.ask_question.callback(cog, ctx, question="-nc sa është ora")
    assert assistant.contexts[0].recent == []
    assert assistant.contexts[0].target.text == "sa është ora"


async def test_not_configured(make_cog):
    cog = make_cog(None)
    msg = message(1, ANA, "q", 0, FakeChannel())
    await cog.answer(msg, "q", "ask")
    assert "çelës" in msg.replies[0]


async def test_long_answers_are_split(make_cog):
    cog = make_cog(FakeAssistant(Answer(text=("fjalë " * 700).strip(), ok=True)))
    ch = FakeChannel()
    msg = message(1, ANA, "q", 0, ch)
    await cog.answer(msg, "q", "ask")
    assert len(msg.replies) == 1 and len(ch.sent) >= 1
    assert all(len(t) <= 2000 for t in msg.replies + [s for s, _ in ch.sent])
    assert ch.sent[0][1]["allowed_mentions"].everyone is False


async def test_no_credits_alert_posted_once(make_cog):
    failure = Answer(text=FAILURE_REPLIES["no_credits"], ok=False, error="no_credits")
    cog = make_cog(FakeAssistant(failure))
    alerts = FakeChannel(name="strofka-bot", cid=77)
    for i in range(2):
        ch = FakeChannel()
        msg = message(i, ANA, "q", 0, ch)
        msg.guild.text_channels = [alerts]
        await cog.answer(msg, "q", "ask")
        assert msg.replies == [FAILURE_REPLIES["no_credits"]]
    assert [text for text, _ in alerts.sent] == [NO_CREDITS_ALERT]


async def test_aistats(make_cog, tmp_path):
    cog = make_cog(FakeAssistant())
    await cog.usage.write(
        CallRecord("answer", "google/x", True, 1.0, cost_usd=0.25, request_id="a")
    )
    await cog.usage.write(
        CallRecord("question", "google/x", True, 3.0, tools="web_search", request_id="a")
    )
    sent = []

    async def send(text):
        sent.append(text)

    ctx = SimpleNamespace(send=send)
    await cog.ai_stats.callback(cog, ctx, 7)
    text = sent[0]
    assert "Questions: 1 (0 failed), avg 3.0 s" in text
    assert "Cost: $0.25" in text
    assert "web_search 1" in text
    assert "answer · google/x" in text
