"""Tests for scripts/post_message.py (formatting only; nothing is sent)."""

from unittest.mock import MagicMock

import discord

from scripts.post_message import find_channel, latest_changelog, split_message

CHANGELOG_TEXT = """# Changelog

Intro line.

## 2026-12-20

### New
- second release item



### Fixes
- a fix

## 2026-12-18

### New
- first release item
"""


def test_latest_changelog_takes_newest_section_with_bold_headings(tmp_path):
    path = tmp_path / "CHANGELOG.md"
    path.write_text(CHANGELOG_TEXT, encoding="utf-8")
    text = latest_changelog(path)
    assert text.startswith("**What's new in Llumi (2026-12-20)**\n\n**New**\n- second release item")
    assert "**Fixes**\n- a fix" in text
    assert "\n\n\n" not in text
    assert "first release item" not in text and "Intro" not in text


def test_real_changelog_fits_one_message():
    assert len(split_message(latest_changelog())) == 1


def test_split_message_keeps_lines_whole_and_under_limit():
    text = "\n".join(f"line {i:02d}" for i in range(20))  # 7 characters per line
    pieces = split_message(text, limit=30)
    assert all(len(p) <= 30 for p in pieces)
    assert "\n".join(pieces) == text
    assert split_message("x" * 25, limit=10) == ["x" * 10, "x" * 10, "x" * 5]


def test_find_channel_ignores_accents_and_hash():
    def text_channel(name):
        channel = MagicMock(spec=discord.TextChannel)
        channel.name = name
        return channel

    voice = MagicMock(spec=discord.VoiceChannel)
    voice.name = "strofka-bot"
    channels = [voice, text_channel("lajmërime"), text_channel("strofka-bot")]
    assert find_channel(channels, "#lajmerime").name == "lajmërime"
    assert find_channel(channels, "STROFKA-BOT") is channels[2]  # the text one, not voice
    assert find_channel(channels, "missing") is None
