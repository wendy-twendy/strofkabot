"""Llumi's AI: answers !ask, @mentions and replies to Llumi; !aistats; !predict."""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
import uuid
from collections import OrderedDict

import discord
from discord.ext import commands

from strofkabot.assistant.context import build_context
from strofkabot.assistant.core import Assistant
from strofkabot.assistant.members import MemberDirectory
from strofkabot.assistant.usage import UsageLog
from strofkabot.config import (
    ALERT_CHANNEL_NAME,
    CONTEXT_GAP_MINUTES,
    CONTEXT_MAX_MESSAGES,
    CONTEXT_WINDOW_MINUTES,
    MAX_IMAGES_PER_QUESTION,
    QUESTION_MAX_CHARS,
    REPLY_CHAIN_DEPTH,
)
from strofkabot.discord_db import Database
from strofkabot.utils import parse_prediction_date, split_response

MAX_CHANNEL_LOCKS = 100
MEMBER_CACHE_SECONDS = 600
BUSY_REPLY = "jam duke shkruar o kar, prit radhen"
NOT_CONFIGURED_REPLY = "Truri më është fikur (s'ka çelës për AI). Thirr adminin."
EMPTY_MENTION_REPLY = "Po? Thuaj."
TOO_LONG_REPLY = "Kjo është roman, jo pyetje. Shkurtoje pak."
NO_CREDITS_ALERT = (
    "OpenRouter credits are used up, so Llumi can't answer (!ask, mentions, replies). "
    "Top up at https://openrouter.ai/settings/credits"
)

# AI output must never ping anyone except the person being answered.
SAFE_MENTIONS = discord.AllowedMentions(everyone=False, roles=False, users=False, replied_user=True)


class AICog(commands.Cog):
    """AI assistant and prediction commands."""

    def __init__(
        self,
        bot: commands.Bot,
        db: Database,
        logger: logging.Logger,
        *,
        assistant: Assistant | None,
        usage: UsageLog | None,
        nicknames: dict[int, list[str]] | None = None,
    ):
        self.bot = bot
        self.db = db
        self.logger = logger
        self.assistant = assistant
        self.usage = usage
        self.nicknames = nicknames or {}
        self._channel_locks: OrderedDict[int, asyncio.Lock] = OrderedDict()
        self._members: dict[int, tuple[float, MemberDirectory]] = {}

    # ------------------------------------------------------------------ helpers

    def _get_channel_lock(self, channel_id: int) -> asyncio.Lock:
        """Per-channel lock with LRU eviction of idle locks."""
        if channel_id in self._channel_locks:
            self._channel_locks.move_to_end(channel_id)
            return self._channel_locks[channel_id]
        lock = asyncio.Lock()
        self._channel_locks[channel_id] = lock
        for old_id in list(self._channel_locks):
            if len(self._channel_locks) <= MAX_CHANNEL_LOCKS:
                break
            if not self._channel_locks[old_id].locked():
                del self._channel_locks[old_id]
        return lock

    def members_for(self, guild) -> MemberDirectory:
        key = getattr(guild, "id", 0)
        cached = self._members.get(key)
        if cached and time.monotonic() - cached[0] < MEMBER_CACHE_SECONDS:
            return cached[1]
        bot_id = self.bot.user.id if self.bot.user else None
        directory = MemberDirectory.from_guild(guild, self.nicknames, bot_id=bot_id)
        self._members[key] = (time.monotonic(), directory)
        return directory

    async def send_alert(self, guild, kind: str, text: str) -> None:
        """Post an operator warning in #strofka-bot, at most once a day per kind."""
        if guild is None or self.usage is None:
            return
        try:
            if not await self.usage.claim_alert(kind, datetime.timedelta(days=1)):
                return
            channel = discord.utils.get(guild.text_channels, name=ALERT_CHANNEL_NAME)
            if channel is None:
                self.logger.warning(
                    "alert channel #%s not found; alert %s not posted", ALERT_CHANNEL_NAME, kind
                )
                return
            await channel.send(text, allowed_mentions=discord.AllowedMentions.none())
            self.logger.warning("posted %s alert in #%s", kind, ALERT_CHANNEL_NAME)
        except Exception:
            self.logger.exception("could not post %s alert", kind)

    @staticmethod
    async def _reply(message: discord.Message, text: str) -> None:
        chunks = split_response(text, 2000) or [text]
        for i, chunk in enumerate(chunks):
            if i == 0:
                try:
                    await message.reply(chunk, allowed_mentions=SAFE_MENTIONS)
                    continue
                except discord.HTTPException:
                    pass  # original deleted, etc.: post normally
            await message.channel.send(chunk, allowed_mentions=SAFE_MENTIONS)

    # ------------------------------------------------------------------ answering

    async def answer(
        self,
        message: discord.Message,
        question: str,
        trigger: str,
        include_recent: bool = True,
    ) -> None:
        if self.assistant is None:
            await self._reply(message, NOT_CONFIGURED_REPLY)
            return
        if len(question) > QUESTION_MAX_CHARS:
            await self._reply(message, TOO_LONG_REPLY)
            return

        lock = self._get_channel_lock(message.channel.id)
        if lock.locked():
            await self._reply(message, BUSY_REPLY)
            return

        async with lock:
            request_id = uuid.uuid4().hex[:10]
            async with message.channel.typing():
                members = self.members_for(message.guild)
                ctx = await build_context(
                    message,
                    question_text=question,
                    trigger=trigger,
                    bot_user_id=self.bot.user.id if self.bot.user else None,
                    members=members,
                    window_minutes=CONTEXT_WINDOW_MINUTES,
                    max_messages=CONTEXT_MAX_MESSAGES,
                    gap_minutes=CONTEXT_GAP_MINUTES,
                    chain_depth=REPLY_CHAIN_DEPTH,
                    max_images=MAX_IMAGES_PER_QUESTION,
                    include_recent=include_recent,
                )
                self.logger.info(
                    "request %s: %s in channel %s (chain=%d recent=%d images=%d)",
                    request_id,
                    trigger,
                    message.channel.id,
                    len(ctx.reply_chain),
                    len(ctx.recent),
                    len(ctx.images),
                )
                result = await self.assistant.answer(
                    ctx, members, request_id=request_id, channel_id=message.channel.id
                )
            await self._reply(message, result.text)
        if result.error == "no_credits":
            await self.send_alert(message.guild, "no_credits", NO_CREDITS_ALERT)

    @commands.command(
        name="ask",
        help="Ask Llumi anything. Add -nc to ignore the recent chat.",
    )
    async def ask_question(self, ctx: commands.Context, *, question: str = ""):
        words = question.split()
        include_recent = "-nc" not in words
        question = (
            " ".join(w for w in words if w != "-nc") if not include_recent else question.strip()
        )
        if not question and not ctx.message.attachments and not ctx.message.reference:
            await ctx.send("**Usage:** `!ask <question>` (add `-nc` to ignore the recent chat)")
            return
        await self.answer(ctx.message, question, "ask", include_recent=include_recent)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        """Answer @mentions of Llumi and replies to Llumi's messages."""
        if message.author.bot or self.bot.user is None:
            return
        if message.content.startswith("!"):
            return  # commands are handled by the command system

        bot_id = self.bot.user.id
        if self.bot.user in message.mentions:
            question = (
                message.content.replace(f"<@{bot_id}>", "").replace(f"<@!{bot_id}>", "").strip()
            )
            if not question and not message.attachments and not message.reference:
                await self._reply(message, EMPTY_MENTION_REPLY)
                return
            await self.answer(message, question, "mention")
            return

        ref = message.reference
        if ref is None or not ref.message_id:
            return
        parent = ref.resolved if isinstance(ref.resolved, discord.Message) else None
        if parent is None:
            try:
                parent = await message.channel.fetch_message(ref.message_id)
            except discord.HTTPException:
                return
        if parent.author.id == bot_id:
            await self.answer(message, message.content.strip(), "reply")

    # ------------------------------------------------------------------ stats

    @commands.command(name="aistats", help="AI usage and cost (admins). Usage: !aistats [days]")
    @commands.has_permissions(administrator=True)
    async def ai_stats(self, ctx: commands.Context, days: int = 7):
        if self.usage is None:
            await ctx.send("Usage log is not enabled.")
            return
        days = max(1, min(days, 365))
        since = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)
        s = await self.usage.summary(since)
        lines = [f"**AI usage, last {days} day{'s' if days != 1 else ''}**"]
        lines.append(
            f"Questions: {s['questions']} ({s['failed_questions']} failed), "
            f"avg {s['avg_question_seconds']:.1f} s"
        )
        lines.append(
            f"Cost: ${s['cost_usd']:.2f} over {s['calls']} API calls "
            f"({s['failures']} failed), {s['web_searches']} web searches"
        )
        if s["tools"]:
            ranked = sorted(s["tools"].items(), key=lambda kv: -kv[1])
            lines.append("Tools used: " + ", ".join(f"{k} {v}" for k, v in ranked))
        for row in s["per_model"][:6]:
            lines.append(
                f"- {row['kind']} · {row['model']}: ${row['cost']:.3f} ({row['calls']} calls)"
            )
        if s["errors"]:
            errs = ", ".join(f"{e['error'] or 'unknown'} ×{e['n']}" for e in s["errors"])
            lines.append(f"Errors: {errs}")
        await ctx.send("\n".join(lines))

    @ai_stats.error
    async def ai_stats_error(self, ctx: commands.Context, error: commands.CommandError):
        if isinstance(error, commands.MissingPermissions):
            await ctx.send("Only admins can see AI stats.")
        elif isinstance(error, commands.BadArgument):
            await ctx.send("Usage: `!aistats [days]`")
        else:
            raise error

    # ------------------------------------------------------------------ predictions

    @commands.command(
        name="predict",
        help="Make a prediction for a future date. Formats: DD-MM-YYYY, 'tomorrow', 'next week', 'January 15'",
    )
    async def make_prediction(self, ctx: commands.Context, *, args: str = ""):
        """Store a prediction to be posted on the specified future date."""
        if not args.strip():
            await ctx.send(
                "**Usage:** `!predict <date> <prediction text>`\n"
                "**Date formats:** DD-MM-YYYY (e.g. 25-12-2025), 'tomorrow', 'next week', 'January 15'\n\n"
                "**Examples:**\n"
                "* `!predict tomorrow The weather will be sunny`\n"
                "* `!predict 25-12-2025 Christmas will be white`\n"
                "* `!predict next week I will finish this project`"
            )
            return

        parsed_date, prediction_text = parse_prediction_date(args)

        if not parsed_date:
            await ctx.send(
                "I couldn't understand that date. Try formats like DD-MM-YYYY "
                "(e.g. 25-12-2025), 'tomorrow', 'next week', or 'January 15'."
            )
            return

        if not prediction_text.strip():
            await ctx.send("Please provide some prediction text after the date.")
            return

        today = datetime.datetime.now(datetime.UTC).date()
        if parsed_date.date() <= today:
            await ctx.send("That date is in the past! Please provide a future date.")
            return

        max_date = today + datetime.timedelta(days=365 * 5)
        if parsed_date.date() > max_date:
            await ctx.send(
                "That's quite far in the future! Maximum prediction date is 5 years from now."
            )
            return

        try:
            prediction_id = await self.db.add_prediction(
                author_id=ctx.author.id,
                author_name=ctx.author.display_name,
                channel_id=ctx.channel.id,
                target_date=parsed_date.date(),
                prediction_text=prediction_text.strip(),
            )
            formatted_date = parsed_date.strftime("%B %d, %Y")
            embed = discord.Embed(
                title="Prediction Recorded!",
                description=prediction_text.strip(),
                color=discord.Color.blue(),
            )
            embed.add_field(name="Will be posted on", value=formatted_date, inline=False)
            embed.set_footer(text=f"Prediction ID: {prediction_id}")
            await ctx.send(embed=embed)
            self.logger.info("Prediction #%s created for %s", prediction_id, formatted_date)
        except Exception:
            self.logger.exception("Error storing prediction")
            await ctx.send("An error occurred while storing your prediction.")
