"""Small fakes for Discord messages/channels and OpenRouter responses."""

from __future__ import annotations

import datetime
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord

NOW = datetime.datetime(2026, 12, 18, 20, 0, tzinfo=datetime.UTC)
BOT_ID = 999999999999999999


def user(uid: int, name: str, bot: bool = False):
    return SimpleNamespace(id=uid, display_name=name, name=name.lower(), bot=bot, global_name=None)


def attachment(filename: str):
    return SimpleNamespace(filename=filename, url=f"https://cdn.example/{filename}")


class FakeChannel:
    def __init__(self, messages=None, name="general", cid=10):
        self.id = cid
        self.name = name
        self.messages = messages or []  # oldest first
        self.sent: list[tuple[str, dict]] = []

    async def fetch_message(self, mid):
        for m in self.messages:
            if m.id == mid:
                return m
        raise discord.NotFound(MagicMock(status=404), "gone")

    def history(self, limit=None, before=None):
        older = [m for m in self.messages if m.created_at < before.created_at]
        older.reverse()  # newest first, like Discord

        async def gen():
            for m in older[:limit]:
                yield m

        return gen()

    async def send(self, text, **kwargs):
        self.sent.append((text, kwargs))

    def typing(self):
        class _Typing:
            async def __aenter__(self_inner):
                return None

            async def __aexit__(self_inner, *exc):
                return False

        return _Typing()


def message(mid, author, content, minutes_ago, channel, reply_to=None, attachments=None):
    m = MagicMock(spec=discord.Message)
    m.id = mid
    m.author = author
    m.content = content
    m.created_at = NOW - datetime.timedelta(minutes=minutes_ago)
    m.channel = channel
    m.guild = SimpleNamespace(id=1, name="Strofka", members=[], text_channels=[])
    m.attachments = attachments or []
    m.stickers = []
    m.embeds = []
    m.mentions = []
    m.type = discord.MessageType.reply if reply_to else discord.MessageType.default
    if reply_to is not None:
        m.reference = SimpleNamespace(message_id=reply_to.id, resolved=reply_to)
    else:
        m.reference = None
    m.replies: list[str] = []

    async def reply(text, **kwargs):
        m.replies.append(text)

    m.reply = reply
    channel.messages.append(m)
    channel.messages.sort(key=lambda x: x.created_at)
    return m


# ---- OpenRouter-like responses ---------------------------------------------


def tool_call(cid: str, name: str, args: dict):
    return SimpleNamespace(
        id=cid, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args))
    )


def completion(content=None, tool_calls=None, finish="stop", cost=0.001, details=None):
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_details=details,
        model_extra={},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish)],
        usage={"prompt_tokens": 100, "completion_tokens": 10, "cost": cost},
        model="test/model",
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=str)))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def fake_client(responses):
    completions = FakeCompletions(responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions
