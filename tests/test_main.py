"""
Tests for the main() function and setup_logging in llumi.py.
"""

import asyncio
import logging
import signal
from unittest.mock import AsyncMock, patch

import discord
import pytest

from strofkabot.llumi import setup_logging


class TestSetupLoggingDetails:
    """Additional tests for setup_logging function."""

    def test_creates_stream_handler(self):
        """Test that setup_logging creates a StreamHandler."""
        # Clear any existing handlers
        logger = logging.getLogger("LlumiBot")
        logger.handlers.clear()

        result = setup_logging("INFO")

        # Check a handler was added
        assert len(result.handlers) >= 1
        # Find StreamHandler
        stream_handlers = [h for h in result.handlers if isinstance(h, logging.StreamHandler)]
        assert len(stream_handlers) >= 1

    def test_sets_formatter(self):
        """Test that setup_logging sets a formatter with timestamp."""
        # Clear any existing handlers
        logger = logging.getLogger("LlumiBot")
        logger.handlers.clear()

        result = setup_logging("DEBUG")

        # Check formatter is set
        for handler in result.handlers:
            if isinstance(handler, logging.StreamHandler):
                assert handler.formatter is not None
                # Format string includes timestamp, name, level
                format_string = handler.formatter._fmt
                assert "asctime" in format_string
                assert "name" in format_string
                assert "levelname" in format_string


class TestMainFunction:
    """Tests for the main() function."""

    @pytest.mark.asyncio
    async def test_missing_token_returns_early(self):
        """Test that main() exits when LLUMI_BOT_TOKEN is not set."""
        from strofkabot.llumi import main

        with patch.dict("os.environ", {}, clear=True):
            # Remove the token if it exists
            with patch("os.getenv", return_value=None):
                with patch("strofkabot.llumi.setup_logging") as mock_logging:
                    mock_logger = logging.getLogger("test")
                    mock_logging.return_value = mock_logger

                    # Mock argparse to avoid command line issues
                    with patch("argparse.ArgumentParser.parse_args") as mock_args:
                        mock_args.return_value.log_level = "INFO"

                        # main() should return early without crashing
                        assert await main() == 1

                        # Verify it logged the error (by checking setup_logging was called)
                        mock_logging.assert_called_once()

    @pytest.mark.asyncio
    async def test_parses_log_level_argument(self):
        """Test that main() parses the --log-level argument."""
        from strofkabot.llumi import main

        with patch("argparse.ArgumentParser.parse_args") as mock_args:
            mock_args.return_value.log_level = "DEBUG"

            with patch("strofkabot.llumi.setup_logging") as mock_logging:
                mock_logger = logging.getLogger("test")
                mock_logging.return_value = mock_logger

                # Missing token so it returns early
                with patch("os.getenv", return_value=None):
                    await main()

                    # Verify setup_logging was called with the parsed level
                    mock_logging.assert_called_once_with("DEBUG")


@pytest.fixture
async def runtime(monkeypatch):
    monkeypatch.setenv("LLUMI_BOT_TOKEN", "test")
    loop = asyncio.get_running_loop()
    with (
        patch("sys.argv", ["llumi"]),
        patch("strofkabot.llumi.commands.Bot", return_value=AsyncMock()) as factory,
        patch("strofkabot.llumi.Database", return_value=AsyncMock()) as db,
        patch("strofkabot.llumi.build_ai", return_value=None),
        patch("strofkabot.llumi.ArtanQuotes"),
        patch.object(loop, "add_signal_handler") as register,
        patch.object(loop, "remove_signal_handler"),
    ):
        yield factory, db.return_value, register


async def test_signal_during_startup_closes_resources(runtime):
    from strofkabot.llumi import main

    factory, db, register = runtime
    bot = factory.return_value
    sleeper = asyncio.create_task(asyncio.sleep(86400))

    async def interrupt(cog):
        sig, handler, arg = register.call_args_list[-1].args
        assert sig == signal.SIGTERM
        handler(arg)
        await asyncio.sleep(3600)

    bot.add_cog.side_effect = interrupt
    with patch("strofkabot.llumi.__name__", "__main__"), patch("threading.Timer") as timer:
        async with asyncio.timeout(4.9):
            assert await main() == 0
        assert timer.call_args.args[0] == 4.5
        timer.return_value.start.assert_called_once()
    bot.close.assert_awaited_once()
    db.close.assert_awaited_once()
    assert sleeper.cancelled()


async def test_startup_error_fatal(runtime):
    from strofkabot.llumi import main

    factory, db, _ = runtime
    factory.return_value.add_cog.side_effect = RuntimeError()
    assert await main() == 1
    db.close.assert_awaited_once()


async def test_login_backoff_then_connect(runtime):
    from strofkabot.llumi import main

    bot = runtime[0].return_value
    bot.login.side_effect = [
        OSError(),
        TimeoutError(),
        discord.GatewayNotFound(),
        *[OSError()] * 5,
        None,
    ]
    with patch("strofkabot.llumi.asyncio.sleep", new_callable=AsyncMock) as sleep:
        assert await main() == 0
    assert [call.args[0] for call in sleep.await_args_list] == [5, 10, 20, 40, 80, 160, 300, 300]
    bot.connect.assert_awaited_once()
    bot.close.assert_awaited_once()


async def test_invalid_token_fatal(runtime, caplog):
    from strofkabot.llumi import main

    bot = runtime[0].return_value
    bot.login.side_effect = discord.LoginFailure("sensitive")
    assert await main() == 1
    bot.login.assert_awaited_once()
    bot.connect.assert_not_awaited()
    assert "sensitive" not in caplog.text


async def test_bot_disables_replayed_mentions(runtime):
    from strofkabot.llumi import main

    assert await main() == 0
    mentions = runtime[0].call_args.kwargs["allowed_mentions"]
    assert mentions.to_dict() == {"parse": [], "replied_user": True}


def test_standalone_sigterm_during_login():
    import subprocess
    import sys
    import textwrap

    # Exercise PID signal handling offline in an isolated interpreter.
    script = """
        import asyncio, os, runpy, signal, sys, time
        from unittest.mock import AsyncMock, patch
        from discord.ext import commands

        bot = AsyncMock()
        async def login(token):
            global started
            asyncio.create_task(asyncio.sleep(86400))
            started = time.monotonic()
            signal.raise_signal(signal.SIGTERM)
            await asyncio.sleep(86400)

        bot.login.side_effect = login
        os.environ["LLUMI_BOT_TOKEN"] = "fake"
        with patch.object(commands, "Bot", return_value=bot), patch("strofkabot.discord_db.Database",return_value=AsyncMock()), patch("strofkabot.assistant.factory.build_ai", return_value=None):
            try:
                runpy.run_module("strofkabot.llumi",run_name="__main__")
            except SystemExit as exit:
                assert exit.code == 0
                bot.close.assert_awaited_once()
                assert time.monotonic()-started < 5
            else:
                sys.exit(1)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True, timeout=20)
