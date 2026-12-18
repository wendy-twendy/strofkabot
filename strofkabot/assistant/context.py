"""Gather what the assistant sees for one message. No AI involved here.

What goes in (see docs: strofkabot-ai-design-2026-12-18.md):
- the message to answer (text with @mentions made readable, its images);
- its reply chain: the message it replies to and a few steps further up, any age;
- recent chat as background: only the last CONTEXT_WINDOW_MINUTES, stopping at the
  first pause longer than CONTEXT_GAP_MINUTES; images and links there are markers only.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
from dataclasses import dataclass, field

import discord

from strofkabot.assistant.members import MemberDirectory
from strofkabot.utils.ask_helpers import (
    download_and_encode_image,
    extract_video_frames,
    is_image_attachment,
    is_video_attachment,
)

logger = logging.getLogger(__name__)

_CHAT_TYPES = {discord.MessageType.default, discord.MessageType.reply}


@dataclass
class ChatLine:
    message_id: int
    author: str
    author_id: int
    text: str
    sent: datetime.datetime
    reply_to: str | None = None
    is_llumi: bool = False
    is_bot: bool = False
    markers: list[str] = field(default_factory=list)


@dataclass
class AskContext:
    target: ChatLine
    trigger: str  # "ask" | "mention" | "reply"
    reply_chain: list[ChatLine]  # oldest first; last one is what the target replies to
    recent: list[ChatLine]  # oldest first, background only
    images: list[dict]  # {"data": base64, "mime_type": ...}
    image_note: str | None
    channel_name: str
    server_name: str
    now: datetime.datetime
    recent_window_minutes: int


def age_label(then: datetime.datetime, now: datetime.datetime) -> str:
    """'just now', '7 min ago', '3 h ago', 'yesterday', '4 days ago', 'on 2025-03-14'."""
    seconds = (now - then).total_seconds()
    if seconds < 90:
        return "just now"
    minutes = seconds / 60
    if minutes < 60:
        return f"{int(minutes)} min ago"
    hours = minutes / 60
    if hours < 24:
        return f"{int(hours)} h ago"
    days = int(hours / 24)
    if days == 1:
        return "yesterday"
    if days < 14:
        return f"{days} days ago"
    return f"on {then.date().isoformat()}"


def _markers(message) -> list[str]:
    out: list[str] = []
    for att in getattr(message, "attachments", []) or []:
        if is_image_attachment(att.filename):
            out.append("[image]")
        elif is_video_attachment(att.filename):
            out.append("[video]")
        else:
            out.append(f"[file: {att.filename}]")
    for sticker in getattr(message, "stickers", []) or []:
        out.append(f"[sticker: {sticker.name}]")
    if not (message.content or "").strip():
        for embed in getattr(message, "embeds", []) or []:
            title = getattr(embed, "title", None) or getattr(embed, "url", None)
            if title:
                out.append(f"[embed: {str(title)[:80]}]")
    return out


def to_line(
    message, members: MemberDirectory, bot_user_id: int | None, text: str | None = None
) -> ChatLine:
    author = message.author
    reply_to = None
    ref = getattr(message, "reference", None)
    resolved = getattr(ref, "resolved", None) if ref else None
    if isinstance(resolved, discord.Message):
        reply_to = members.name_of(resolved.author.id, resolved.author.display_name)
    elif ref is not None and getattr(ref, "message_id", None):
        reply_to = "an earlier message"
    raw = message.content if text is None else text
    return ChatLine(
        message_id=message.id,
        author=members.name_of(author.id, getattr(author, "display_name", None)),
        author_id=author.id,
        text=members.readable(raw or ""),
        sent=message.created_at,
        reply_to=reply_to,
        is_llumi=bot_user_id is not None and author.id == bot_user_id,
        is_bot=bool(getattr(author, "bot", False)),
        markers=_markers(message),
    )


async def _parent(message):
    ref = getattr(message, "reference", None)
    if not ref or not getattr(ref, "message_id", None):
        return None
    resolved = getattr(ref, "resolved", None)
    if isinstance(resolved, discord.Message):
        return resolved
    try:
        return await message.channel.fetch_message(ref.message_id)
    except (discord.NotFound, discord.Forbidden, discord.HTTPException) as exc:
        logger.info("reply parent %s not fetched: %s", ref.message_id, type(exc).__name__)
        return None


async def _media(message, limit: int) -> list[dict]:
    images: list[dict] = []
    tasks = []
    for att in [a for a in message.attachments if is_image_attachment(a.filename)][:3]:
        tasks.append(download_and_encode_image(att.url, att.filename))
    for att in [a for a in message.attachments if is_video_attachment(a.filename)][:1]:
        tasks.append(extract_video_frames(att.url, att.filename))
    for result in await asyncio.gather(*tasks, return_exceptions=True):
        if isinstance(result, Exception):
            logger.warning("media download failed for message %s: %s", message.id, result)
        elif isinstance(result, list):
            images.extend(result)
        elif result:
            images.append(result)
    return images[:limit]


async def build_context(
    message,
    *,
    question_text: str,
    trigger: str,
    bot_user_id: int | None,
    members: MemberDirectory,
    window_minutes: int,
    max_messages: int,
    gap_minutes: int,
    chain_depth: int,
    max_images: int,
    include_recent: bool = True,
    now: datetime.datetime | None = None,
) -> AskContext:
    now = now or datetime.datetime.now(datetime.UTC)
    channel = message.channel

    target = to_line(message, members, bot_user_id, text=question_text)

    chain_messages = []
    current = message
    for _ in range(chain_depth):
        parent = await _parent(current)
        if parent is None:
            break
        chain_messages.insert(0, parent)
        current = parent
    reply_chain = [to_line(m, members, bot_user_id) for m in chain_messages]

    recent: list[ChatLine] = []
    if include_recent:
        skip = {message.id, *(m.id for m in chain_messages)}
        window = datetime.timedelta(minutes=window_minutes)
        gap = datetime.timedelta(minutes=gap_minutes)
        previous_time = message.created_at
        try:
            async for m in channel.history(limit=max_messages + 10, before=message):
                if now - m.created_at > window or previous_time - m.created_at > gap:
                    break
                previous_time = m.created_at
                if (
                    m.id in skip
                    or getattr(m, "type", discord.MessageType.default) not in _CHAT_TYPES
                ):
                    continue
                recent.append(to_line(m, members, bot_user_id))
                if len(recent) >= max_messages:
                    break
        except (discord.Forbidden, discord.HTTPException) as exc:
            logger.warning("could not read history in channel %s: %s", channel.id, exc)
        recent.reverse()

    images = await _media(message, max_images)
    image_note = None
    if images:
        image_note = f"{len(images)} image(s) attached by {target.author} in the message to answer."
    elif chain_messages:
        images = await _media(chain_messages[-1], max_images)
        if images:
            image_note = (
                f"{len(images)} image(s) from {reply_chain[-1].author}'s message, "
                "which the message to answer replies to."
            )

    return AskContext(
        target=target,
        trigger=trigger,
        reply_chain=reply_chain,
        recent=recent,
        images=images,
        image_note=image_note,
        channel_name=getattr(channel, "name", "DM"),
        server_name=getattr(getattr(message, "guild", None), "name", "Direct message"),
        now=now,
        recent_window_minutes=window_minutes,
    )
