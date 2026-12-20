"""LlumiBot - Discord bot for community analytics on the Strofka server."""

import argparse
import asyncio
import datetime
import logging
import os
import signal
import sys
import threading

# PID 1 ignores unhandled SIGTERM, including during heavy module imports.
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

import aiohttp
import discord
from discord.ext import commands, tasks
from dotenv import load_dotenv

from strofkabot.artan_quotes import ArtanQuotes
from strofkabot.assistant.factory import AIParts, build_ai
from strofkabot.cogs import (
    AICog,
    EconomicsCog,
    EntertainmentCog,
    LinkCleanerCog,
    NetworkCog,
    UserStatsCog,
)
from strofkabot.config import (
    ARTAN_QUOTES_PATH,
    DATABASE_FILE_LOCATION,
    GUILD_ID,
    HISTORY_INDEX_PATH,
    HISTORY_REFRESH_HOURS,
    HISTORY_SYNC_INTERVAL_MINUTES,
    NICKNAMES_FILE,
)
from strofkabot.db import Database
from strofkabot.message_filter import MessageFilter
from strofkabot.tasks import BackgroundTaskManager
from strofkabot.utils import load_nicknames

load_dotenv()


class LlumiBot(commands.Cog):
    """Main cog for LlumiBot - orchestrates other cogs and background tasks."""

    def __init__(
        self,
        bot: commands.Bot,
        db: Database,
        artan_quotes: ArtanQuotes | None,
        ai: AIParts | None,
        logger: logging.Logger,
    ):
        self.bot = bot
        self.db = db
        self.artan_quotes = artan_quotes
        self.ai = ai or AIParts(assistant=None, usage=None, history=None)
        self.logger = logger
        self.guild = None

        self.task_manager = BackgroundTaskManager(
            bot=bot, db=db, message_filter=MessageFilter(), logger=logger
        )

        # Store references to cogs that need guild updates
        self._economics_cog: EconomicsCog | None = None
        self._network_cog: NetworkCog | None = None

    async def cog_load(self):
        await self.db.initialize()

        if self.ai.usage:
            await self.ai.usage.initialize()

        # Load all cogs
        entertainment_cog = EntertainmentCog(self.bot, self.db, self.artan_quotes, self.logger)
        await self.bot.add_cog(entertainment_cog)

        user_stats_cog = UserStatsCog(self.bot, self.db, self.logger)
        await self.bot.add_cog(user_stats_cog)

        self._economics_cog = EconomicsCog(self.bot, self.db, None, self.logger)
        await self.bot.add_cog(self._economics_cog)

        self._network_cog = NetworkCog(self.bot, self.db, None, self.logger)
        await self.bot.add_cog(self._network_cog)

        ai_cog = AICog(
            self.bot,
            self.db,
            self.logger,
            assistant=self.ai.assistant,
            usage=self.ai.usage,
            nicknames=load_nicknames(NICKNAMES_FILE),
        )
        await self.bot.add_cog(ai_cog)

        link_cleaner_cog = LinkCleanerCog(self.bot, self.logger)
        await self.bot.add_cog(link_cleaner_cog)

        self.logger.info("All cogs loaded successfully")

    async def cog_unload(self):
        """Clean up resources when cog is unloaded."""
        for job in (
            self.update_db_task,
            self.sync_recent_history_task,
            self.update_usernames_task,
            self.check_predictions_task,
        ):
            job.cancel()
        await self.task_manager.close()

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """Buffer live guild messages so server_history stays fresh between daily scrapes."""
        if (
            self.guild is not None
            and message.guild is not None
            and message.guild.id == self.guild.id
        ):
            self.task_manager.buffer_live_message(message)

    @commands.Cog.listener()
    async def on_ready(self):
        self.logger.info(f"Logged in as {self.bot.user} (ID: {self.bot.user.id})")
        self.guild = self.bot.get_guild(GUILD_ID)
        if not self.guild:
            self.logger.error(f"Guild with ID {GUILD_ID} not found.")
            return

        self.logger.info(f"Connected to guild: {self.guild.name}")
        self.task_manager.set_guild(self.guild)

        # Update cogs that need guild reference
        if self._economics_cog:
            self._economics_cog.set_guild(self.guild)
        if self._network_cog:
            self._network_cog.set_guild(self.guild)

        for job in (
            self.update_db_task,
            self.sync_recent_history_task,
            self.update_usernames_task,
            self.check_predictions_task,
        ):
            if not job.is_running():
                job.start()

    @tasks.loop(time=datetime.time(4, tzinfo=datetime.UTC))
    async def update_db_task(self):
        try:
            await self.task_manager.update_db()
            if (
                await self.task_manager.update_history_index(refresh_hours=HISTORY_REFRESH_HOURS)
                and self.ai.history
            ):
                self.ai.history.refresh()
        except Exception:
            self.logger.exception("Error during periodic database update.")

    @update_db_task.before_loop
    async def scan_on_startup(self):
        # Finish the incremental startup scan before scheduling the next 04:00 run.
        await self.update_db_task()

    @tasks.loop(minutes=HISTORY_SYNC_INTERVAL_MINUTES)
    async def sync_recent_history_task(self):
        if self.sync_recent_history_task.current_loop == 0:
            return  # Startup scan is handled by update_db_task.before_loop
        try:
            if await self.task_manager.sync_recent_history() and self.ai.history:
                self.ai.history.refresh()
        except Exception:
            self.logger.exception("Error during recent history sync.")

    @tasks.loop(hours=24)
    async def update_usernames_task(self):
        try:
            await self.task_manager.update_usernames()
        except Exception:
            self.logger.exception("Error during periodic username update.")

    @tasks.loop(hours=1)
    async def check_predictions_task(self):
        try:
            await self.task_manager.check_predictions()
        except Exception:
            self.logger.exception("Error during prediction check.")


def setup_logging(log_level: str) -> logging.Logger:
    logger = logging.getLogger("LlumiBot")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


async def login_with_retry(bot: commands.Bot, token: str, logger: logging.Logger):
    delay = 5
    attempt = 1
    while True:
        try:
            await bot.login(token)
            return
        except (
            TimeoutError,
            aiohttp.ClientConnectorError,
            OSError,
            discord.GatewayNotFound,
        ) as error:
            logger.warning(
                "Discord login attempt %d failed (%s, errno=%s), retrying in %ds",
                attempt,
                type(error).__name__,
                getattr(error, "errno", None),
                delay,
            )
            # discord.py 2.7 replaces the HTTP session on every login, but
            # reuses the connector unless reset. Keep the bot and cogs alive.
            await bot.http.close()
            bot.http.connector = discord.utils.MISSING
            await asyncio.sleep(delay)
            delay = min(delay * 2, 300)
            attempt += 1


async def main():
    parser = argparse.ArgumentParser(description="Run the LlumiBot")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )
    args = parser.parse_args()

    logger = setup_logging(args.log_level)
    logger.info("Starting LlumiBot...")
    logger.info(f"Database file location: {DATABASE_FILE_LOCATION}")

    token = os.getenv("LLUMI_BOT_TOKEN")
    if not token:
        logger.error("LLUMI_BOT_TOKEN not found in environment variables.")
        return 1

    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = True
    intents.reactions = True
    bot = commands.Bot(
        command_prefix="!",
        intents=intents,
        allowed_mentions=discord.AllowedMentions(
            everyone=False, roles=False, users=False, replied_user=True
        ),
    )

    db = Database(DATABASE_FILE_LOCATION)
    ai = build_ai(DATABASE_FILE_LOCATION, HISTORY_INDEX_PATH, logger)

    loop = asyncio.get_running_loop()
    runner = asyncio.current_task()
    stopping = False

    def shutdown_timeout():
        logger.error("Shutdown exceeded 4.5s waiting for tasks or worker threads")
        os._exit(1)

    def stop(sig):
        nonlocal stopping
        if not stopping:
            stopping = True
            logger.info("Stopping bot on %s", sig.name)
            # asyncio.run also joins executor threads, which cannot be cancelled.
            # Bound that final wait only for the standalone bot process.
            if __name__ == "__main__":
                deadline = threading.Timer(4.5, shutdown_timeout)
                deadline.daemon = True
                deadline.start()
            runner.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop, sig)

    try:
        try:
            artan_quotes = ArtanQuotes(ARTAN_QUOTES_PATH)
            logger.info("Artan quotes initialized successfully.")
        except ValueError as error:
            logger.error(f"Error during the initialization of Artan quotes: {error}")
            artan_quotes = None

        await bot.add_cog(LlumiBot(bot, db, artan_quotes, ai, logger))

        await login_with_retry(bot, token, logger)
        await bot.connect()
    except discord.LoginFailure:
        logger.error("Discord login failed (invalid token)")
        return 1
    except asyncio.CancelledError:
        if not stopping:
            raise
    except Exception as error:
        logger.error("Bot startup or connection failed (%s)", type(error).__name__)
        return 1
    finally:
        stopping = True
        for resource, close in (("bot", bot.close), ("database", db.close)):
            try:
                async with asyncio.timeout(1.5):
                    await close()
            except Exception as error:
                logger.error("Closing %s failed (%s)", resource, type(error).__name__)
        pending = asyncio.all_tasks() - {runner}
        for task in pending:
            task.cancel()
        if pending:
            _, remaining = await asyncio.wait(pending, timeout=1)
            if remaining:
                logger.warning("Shutdown timed out cancelling %d tasks", len(remaining))
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
