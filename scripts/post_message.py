#!/usr/bin/env python3
"""Post (or delete) a message from Llumi in a Discord channel.

Talks to Discord over HTTP only (no second live connection next to the bot) and never
pings anyone. Without --channel it posts in the predictions channel.

    python scripts/post_message.py "Hello"
    python scripts/post_message.py --channel strofka-bot "Hello"
    python scripts/post_message.py --changelog --channel llumi --dry-run   # preview
    python scripts/post_message.py --changelog --channel llumi             # newest CHANGELOG.md section
    python scripts/post_message.py --delete 123456789 --channel llumi

The scripts are not in the container image. On the server, run it inside the bot's
container (the copies in /tmp go away at the next restart):

    podman cp scripts/post_message.py strofkabot:/tmp/ && podman cp CHANGELOG.md strofkabot:/tmp/
    podman exec strofkabot python /tmp/post_message.py --changelog /tmp/CHANGELOG.md --channel llumi
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import unicodedata
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import discord
from dotenv import load_dotenv

from strofkabot.config import GUILD_ID, PREDICTIONS_CHANNEL_ID

CHANGELOG = Path(__file__).parent.parent / "CHANGELOG.md"
EMBED_LIMIT = 4096  # Discord's limit for an embed's text


def latest_changelog(path: Path = CHANGELOG) -> str:
    """The newest "## <date>" section of the changelog, formatted for Discord."""
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    if not starts:
        raise ValueError(f"no '## ' section in {path}")
    end = starts[1] if len(starts) > 1 else len(lines)
    title = lines[starts[0]][3:].strip()
    body = []
    for line in lines[starts[0] + 1 : end]:
        if line.startswith("### "):
            line = f"**{line[4:].strip()}**"  # headings don't show in embeds; bold does
        body.append(line)
    text = "\n".join(body).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return f"**What's new in Llumi ({title})**\n\n{text}"


def split_message(text: str, limit: int = EMBED_LIMIT) -> list[str]:
    """Split on line ends into pieces of at most `limit` characters."""
    pieces, current = [], ""
    for line in text.splitlines():
        while len(line) > limit:  # a single line longer than a piece: cut it
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            pieces.append(current)
            current = line
        else:
            current = candidate
    if current.strip():
        pieces.append(current)
    return pieces


def _fold(name: str) -> str:
    name = unicodedata.normalize("NFKD", name.lstrip("#").strip().lower())
    return "".join(c for c in name if not unicodedata.combining(c))


def find_channel(channels, name: str):
    """The text channel called `name` (accents and a leading # don't matter)."""
    wanted = _fold(name)
    for channel in channels:
        if isinstance(channel, discord.TextChannel) and _fold(channel.name) == wanted:
            return channel
    return None


async def run(token: str, channel_name: str | None, texts: list[str], delete_id: int | None):
    client = discord.Client(intents=discord.Intents.none())
    await client.login(token)
    try:
        if channel_name:
            guild = await client.fetch_guild(GUILD_ID)
            channel = find_channel(await guild.fetch_channels(), channel_name)
            if channel is None:
                print(f"Error: no text channel called #{channel_name}")
                return 1
        else:
            channel = await client.fetch_channel(PREDICTIONS_CHANNEL_ID)
        if delete_id:
            try:
                await (await channel.fetch_message(delete_id)).delete()
            except discord.NotFound:
                print(f"Error: message {delete_id} not found in #{channel.name}")
                return 1
            print(f"Deleted message {delete_id} from #{channel.name}")
            return 0
        for text in texts:
            sent = await channel.send(
                embed=discord.Embed(description=text, color=discord.Color.blue()),
                allowed_mentions=discord.AllowedMentions.none(),
            )
            print(f"Sent to #{channel.name} (message ID: {sent.id})")
        return 0
    except discord.Forbidden:
        print("Error: Llumi is not allowed to do that in this channel")
        return 1
    finally:
        await client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Post or delete Llumi's messages")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("message", nargs="?", help="Message to post")
    group.add_argument(
        "--changelog",
        nargs="?",
        const=str(CHANGELOG),
        metavar="PATH",
        help="Post the newest section of CHANGELOG.md",
    )
    group.add_argument("--delete", "-d", type=int, metavar="ID", help="Message ID to delete")
    parser.add_argument("--channel", "-c", help="Channel name (default: predictions channel)")
    parser.add_argument("--dry-run", action="store_true", help="Print instead of sending")
    args = parser.parse_args()

    texts = []
    if args.changelog:
        texts = split_message(latest_changelog(Path(args.changelog)))
    elif args.message:
        texts = split_message(args.message)

    if args.dry_run:
        where = f"#{args.channel}" if args.channel else "the predictions channel"
        for i, text in enumerate(texts, 1):
            print(f"--- message {i} of {len(texts)} to {where} ({len(text)} characters) ---")
            print(text)
        return 0

    load_dotenv()
    token = os.getenv("LLUMI_BOT_TOKEN")
    if not token:
        print("Error: LLUMI_BOT_TOKEN not found in environment")
        return 1
    return asyncio.run(run(token, args.channel, texts, args.delete))


if __name__ == "__main__":
    sys.exit(main())
