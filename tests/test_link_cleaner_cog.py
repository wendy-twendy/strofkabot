"""Tests for LinkCleanerCog."""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from strofkabot.cogs.link_cleaner import LinkCleanerCog


@pytest.fixture
def bot():
    return MagicMock()


@pytest.fixture
def cog(bot):
    return LinkCleanerCog(bot, logging.getLogger("test"))


@pytest.mark.asyncio
async def test_ignores_bot_messages(cog):
    message = MagicMock()
    message.author.bot = True
    message.channel.send = AsyncMock()

    await cog.on_message(message)
    message.channel.send.assert_not_called()


@pytest.mark.asyncio
async def test_ignores_clean_urls(cog):
    message = MagicMock()
    message.author.bot = False
    message.content = "check https://example.com/page"
    message.channel.send = AsyncMock()

    await cog.on_message(message)
    message.channel.send.assert_not_called()


@pytest.mark.asyncio
async def test_ignores_no_urls(cog):
    message = MagicMock()
    message.author.bot = False
    message.content = "just some text"
    message.channel.send = AsyncMock()

    await cog.on_message(message)
    message.channel.send.assert_not_called()


@pytest.mark.asyncio
async def test_sends_single_clean_link(cog):
    message = MagicMock()
    message.author.bot = False
    message.content = "https://example.com/page?utm_source=twitter"
    message.channel.send = AsyncMock()

    await cog.on_message(message)
    message.channel.send.assert_called_once()
    call_args = message.channel.send.call_args
    assert "<https://example.com/page>" in call_args[0][0]


@pytest.mark.asyncio
async def test_sends_multiple_clean_links(cog):
    message = MagicMock()
    message.author.bot = False
    message.content = (
        "https://example.com?fbclid=abc "
        "https://youtube.com/watch?v=123&si=xyz"
    )
    message.channel.send = AsyncMock()

    await cog.on_message(message)
    message.channel.send.assert_called_once()
    reply_text = message.channel.send.call_args[0][0]
    assert "Clean links:" in reply_text
    assert "<https://example.com>" in reply_text
    assert "<https://youtube.com/watch?v=123>" in reply_text
