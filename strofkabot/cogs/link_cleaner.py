"""LinkCleanerCog - Detects and cleans tracking parameters from URLs in messages."""

import logging

import discord
from discord.ext import commands

from strofkabot.url_cleaner import clean_urls_in_text


class LinkCleanerCog(commands.Cog):
    def __init__(self, bot: commands.Bot, logger: logging.Logger):
        self.bot = bot
        self.logger = logger

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        cleaned = clean_urls_in_text(message.content)
        if not cleaned:
            return

        if len(cleaned) == 1:
            reply = f"Clean link: <{cleaned[0][1]}>"
        else:
            links = "\n".join(f"<{url}>" for _, url in cleaned)
            reply = f"Clean links:\n{links}"

        await message.channel.send(reply)
        self.logger.debug(f"Cleaned {len(cleaned)} URL(s) in message from {message.author}")
