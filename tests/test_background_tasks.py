"""
Tests for background tasks and helper functions in LlumiBot.
"""

import datetime
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from discord.ext import commands

from strofkabot.artan_quotes import ArtanQuotes
from strofkabot.discord_db import Database
from strofkabot.image_processor import ImageProcessor
from strofkabot.llumi import LlumiBot, setup_logging
from strofkabot.message_filter import MessageFilter
from strofkabot.tasks import BackgroundTaskManager
from strofkabot.user_stats import UserStats


@pytest.fixture
async def llumi_cog(tmp_path: Path, mock_logger: logging.Logger):
    """Create a LlumiBot cog with mocked dependencies for testing."""
    intents = discord.Intents.default()
    intents.members = True
    intents.message_content = True

    bot = commands.Bot(command_prefix="!", intents=intents)
    await bot._async_setup_hook()

    # Mock database
    mock_db = AsyncMock(spec=Database)
    mock_user_stats = AsyncMock(spec=UserStats)

    # Create mock artan quotes
    quotes_file = tmp_path / "test_quotes.yaml"
    quotes_file.write_text('- "Test quote"\n')
    mock_artan = ArtanQuotes(quotes_file)

    cog = LlumiBot(bot, mock_db, mock_user_stats, mock_artan, None, mock_logger)

    yield cog, mock_db, mock_user_stats


@pytest.fixture
async def task_manager(mock_logger: logging.Logger):
    """Create a BackgroundTaskManager with mocked dependencies for testing."""
    intents = discord.Intents.default()
    intents.members = True
    intents.message_content = True

    bot = commands.Bot(command_prefix="!", intents=intents)
    await bot._async_setup_hook()

    mock_db = AsyncMock(spec=Database)
    mock_user_stats = AsyncMock(spec=UserStats)
    mock_filter = MagicMock(spec=MessageFilter)
    mock_image_processor = MagicMock(spec=ImageProcessor)

    manager = BackgroundTaskManager(
        bot=bot,
        db=mock_db,
        user_stats=mock_user_stats,
        message_filter=mock_filter,
        logger=mock_logger,
        image_processor=mock_image_processor,
    )

    yield manager, mock_db, mock_user_stats


class TestSetupLogging:
    """Tests for the setup_logging function."""

    def test_debug_level(self):
        """Test setting DEBUG log level."""
        logger = setup_logging("DEBUG")
        assert logger.level == logging.DEBUG
        assert logger.name == "LlumiBot"

    def test_info_level(self):
        """Test setting INFO log level."""
        logger = setup_logging("INFO")
        assert logger.level == logging.INFO

    def test_warning_level(self):
        """Test setting WARNING log level."""
        logger = setup_logging("WARNING")
        assert logger.level == logging.WARNING

    def test_error_level(self):
        """Test setting ERROR log level."""
        logger = setup_logging("ERROR")
        assert logger.level == logging.ERROR

    def test_critical_level(self):
        """Test setting CRITICAL log level."""
        logger = setup_logging("CRITICAL")
        assert logger.level == logging.CRITICAL

    def test_returns_logger(self):
        """Test that function returns a logger instance."""
        logger = setup_logging("INFO")
        assert isinstance(logger, logging.Logger)
        assert logger.handlers  # Has at least one handler

    def test_lowercase_level(self):
        """Test handling lowercase level strings."""
        logger = setup_logging("debug")
        assert logger.level == logging.DEBUG

    def test_invalid_level_defaults_to_info(self):
        """Test invalid level defaults to INFO."""
        logger = setup_logging("INVALID")
        # getattr with default returns logging.INFO when attribute not found
        assert logger.level == logging.INFO


class TestCollectReactions:
    """Tests for the _collect_reactions method."""

    @pytest.mark.asyncio
    async def test_no_reactions(self, task_manager):
        """Test collecting reactions from message with no reactions."""
        manager, _, mock_user_stats = task_manager

        mock_message = MagicMock()
        mock_message.reactions = []
        mock_message.author.id = 12345

        result = await manager._collect_reactions(mock_message)

        # Should return empty list
        assert result == []

    @pytest.mark.asyncio
    async def test_multiple_reactions(self, task_manager):
        """Test collecting reactions from message with multiple reactions."""
        manager, _, mock_user_stats = task_manager

        # Create mock users
        user1 = MagicMock()
        user1.bot = False
        user1.id = 111

        user2 = MagicMock()
        user2.bot = False
        user2.id = 222

        # Create mock reaction with async users iterator
        mock_reaction = MagicMock()

        async def mock_users():
            for user in [user1, user2]:
                yield user

        mock_reaction.users = mock_users

        mock_message = MagicMock()
        mock_message.reactions = [mock_reaction]
        mock_message.author = MagicMock()
        mock_message.author.id = 12345
        mock_message.created_at = datetime.datetime(2024, 1, 15, tzinfo=datetime.UTC)

        result = await manager._collect_reactions(mock_message)

        # Should return tuples for each non-bot user
        assert len(result) == 2
        assert result[0] == (111, 12345, mock_message.created_at)
        assert result[1] == (222, 12345, mock_message.created_at)

    @pytest.mark.asyncio
    async def test_filters_bot_reactors(self, task_manager):
        """Test that bot reactors are filtered out."""
        manager, _, mock_user_stats = task_manager

        # Create bot user and human user
        bot_user = MagicMock()
        bot_user.bot = True
        bot_user.id = 999

        human_user = MagicMock()
        human_user.bot = False
        human_user.id = 111

        mock_reaction = MagicMock()

        async def mock_users():
            for user in [bot_user, human_user]:
                yield user

        mock_reaction.users = mock_users

        mock_message = MagicMock()
        mock_message.reactions = [mock_reaction]
        mock_message.author = MagicMock()
        mock_message.author.id = 12345
        mock_message.created_at = datetime.datetime(2024, 1, 15, tzinfo=datetime.UTC)

        result = await manager._collect_reactions(mock_message)

        # Only human user should be in result
        assert len(result) == 1
        assert result[0][0] == 111  # giver_id


class TestUpdateUsernames:
    """Tests for the update_usernames method."""

    @pytest.mark.asyncio
    async def test_skips_when_no_guild(self, task_manager):
        """Test that update skips when guild is not set."""
        manager, _, mock_user_stats = task_manager

        manager.guild = None
        await manager.update_usernames()

        manager.db.batch_upsert_user_mappings.assert_not_called()

    @pytest.mark.asyncio
    async def test_respects_cooldown(self, task_manager):
        """Test that update is skipped if less than 24 hours since last update."""
        manager, _, mock_user_stats = task_manager

        manager.guild = MagicMock()
        manager.guild.members = []
        # Set last update to now (less than 24 hours ago)
        manager.last_username_update = datetime.datetime.now(datetime.UTC)

        await manager.update_usernames()

        manager.db.batch_upsert_user_mappings.assert_not_called()

    @pytest.mark.asyncio
    async def test_updates_all_members(self, task_manager):
        """Test that all members' usernames are updated."""
        manager, _, mock_user_stats = task_manager

        member1 = MagicMock()
        member1.id = 111
        member1.display_name = "Alice"

        member2 = MagicMock()
        member2.id = 222
        member2.display_name = "Bob"

        manager.guild = MagicMock()
        manager.guild.name = "Test Guild"
        manager.guild.id = 12345
        manager.guild.member_count = 2
        manager.guild.members = [member1, member2]
        # Set last update to more than 24 hours ago
        manager.last_username_update = datetime.datetime.min.replace(tzinfo=datetime.UTC)

        await manager.update_usernames()

        manager.db.batch_upsert_user_mappings.assert_awaited_once()
        assert len(manager.db.batch_upsert_user_mappings.call_args.args[0]) == 2

    @pytest.mark.asyncio
    async def test_strips_emojis(self, task_manager):
        """Test that emojis are removed from display names."""
        manager, _, mock_user_stats = task_manager

        member = MagicMock()
        member.id = 111
        member.display_name = "Alice🎭🎨Test"

        manager.guild = MagicMock()
        manager.guild.name = "Test Guild"
        manager.guild.id = 12345
        manager.guild.member_count = 1
        manager.guild.members = [member]
        manager.last_username_update = datetime.datetime.min.replace(tzinfo=datetime.UTC)

        await manager.update_usernames()

        # Verify the cleaned name was used (without emojis)
        mapping = manager.db.batch_upsert_user_mappings.call_args.args[0][0]
        assert mapping[0] == 111  # user_id
        # The cleaned name should not contain emojis
        cleaned_name = mapping[1]
        assert "🎭" not in cleaned_name
        assert "🎨" not in cleaned_name


class TestGetAllReacts:
    """Tests for the _get_all_reacts method."""

    @pytest.mark.asyncio
    async def test_no_reactions(self, task_manager):
        """Test message with no reactions returns 0."""
        manager, _, _ = task_manager

        mock_message = MagicMock()
        mock_message.reactions = []

        result = manager._get_all_reacts(mock_message)

        assert result == 0

    @pytest.mark.asyncio
    async def test_single_reaction(self, task_manager):
        """Test message with single reaction type."""
        manager, _, _ = task_manager

        reaction = MagicMock()
        reaction.count = 5

        mock_message = MagicMock()
        mock_message.reactions = [reaction]

        result = manager._get_all_reacts(mock_message)

        assert result == 5

    @pytest.mark.asyncio
    async def test_multiple_reactions(self, task_manager):
        """Test message with multiple reaction types."""
        manager, _, _ = task_manager

        reaction1 = MagicMock()
        reaction1.count = 5

        reaction2 = MagicMock()
        reaction2.count = 3

        reaction3 = MagicMock()
        reaction3.count = 2

        mock_message = MagicMock()
        mock_message.reactions = [reaction1, reaction2, reaction3]

        result = manager._get_all_reacts(mock_message)

        assert result == 10


class TestUpdateDb:
    """Tests for the update_db method."""

    @pytest.mark.asyncio
    async def test_skips_when_no_guild(self, task_manager):
        """Test that update_db returns early if guild is not set."""
        manager, mock_db, mock_user_stats = task_manager

        manager.guild = None
        await manager.update_db()

        # Should not call any database methods
        mock_db.get_last_scanned_timestamp.assert_not_called()

    @pytest.mark.asyncio
    async def test_filters_unreadable_channels(self, task_manager):
        """Test that only channels with read permission are processed."""
        manager, mock_db, mock_user_stats = task_manager

        # Create channels with different permissions
        readable_channel = MagicMock(spec=discord.TextChannel)
        readable_channel.name = "readable"
        readable_channel.id = 111
        readable_perms = MagicMock()
        readable_perms.read_messages = True
        readable_channel.permissions_for.return_value = readable_perms

        async def empty_history(*args, **kwargs):
            return
            yield  # Make it an async generator that yields nothing

        readable_channel.history = empty_history

        unreadable_channel = MagicMock(spec=discord.TextChannel)
        unreadable_channel.name = "unreadable"
        unreadable_channel.id = 222
        unreadable_perms = MagicMock()
        unreadable_perms.read_messages = False
        unreadable_channel.permissions_for.return_value = unreadable_perms

        mock_guild = MagicMock()
        mock_guild.text_channels = [readable_channel, unreadable_channel]
        mock_guild.me = MagicMock()

        manager.guild = mock_guild
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        await manager.update_db()

        # Only readable channel should have permissions checked
        readable_channel.permissions_for.assert_called()


class TestProcessChannel:
    """Tests for the _process_channel method."""

    @pytest.mark.asyncio
    async def test_process_channel_empty(self, task_manager):
        """Test processing channel with no messages."""
        manager, mock_db, mock_user_stats = task_manager

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def empty_history(*args, **kwargs):
            return
            yield  # Empty async generator

        mock_channel.history = empty_history
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        msg_count, react_count = await manager._process_channel(mock_channel, scan_until)

        # Should update timestamp even with no messages
        mock_db.update_last_scanned_timestamp.assert_called_once()
        assert msg_count == 0
        assert react_count == 0

    @pytest.mark.asyncio
    async def test_process_channel_skips_bot_messages(self, mock_logger):
        """Test that bot's own messages are skipped."""
        # Create a fully mocked bot
        mock_bot = MagicMock()
        mock_bot.user = MagicMock()
        mock_bot.user.id = 999

        mock_db = AsyncMock(spec=Database)
        mock_user_stats = AsyncMock(spec=UserStats)
        mock_filter = MagicMock(spec=MessageFilter)

        manager = BackgroundTaskManager(
            bot=mock_bot,
            db=mock_db,
            user_stats=mock_user_stats,
            message_filter=mock_filter,
            logger=mock_logger,
        )

        # Create a message from the bot
        bot_message = MagicMock()
        bot_message.author = MagicMock()
        bot_message.author.id = 999  # Same as bot user id
        bot_message.content = "Bot message"
        bot_message.created_at = datetime.datetime.now(datetime.UTC)
        bot_message.reactions = []

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def history_with_bot_message(*args, **kwargs):
            yield bot_message

        mock_channel.history = history_with_bot_message
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Should not update stats for bot messages
        mock_user_stats.batch_update_stats.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_channel_skips_empty_content(self, mock_logger):
        """Test that messages with empty content are skipped for stats (but still recorded to history)."""
        mock_bot = MagicMock()
        mock_bot.user = MagicMock()
        mock_bot.user.id = 999

        mock_db = AsyncMock(spec=Database)
        mock_user_stats = AsyncMock(spec=UserStats)
        mock_filter = MagicMock(spec=MessageFilter)
        mock_image_processor = MagicMock(spec=ImageProcessor)

        manager = BackgroundTaskManager(
            bot=mock_bot,
            db=mock_db,
            user_stats=mock_user_stats,
            message_filter=mock_filter,
            logger=mock_logger,
            image_processor=mock_image_processor,
        )

        empty_message = MagicMock()
        empty_message.author = MagicMock()
        empty_message.author.id = 12345
        empty_message.author.display_name = "TestUser"
        empty_message.content = "   "  # Whitespace only
        empty_message.created_at = datetime.datetime.now(datetime.UTC)
        empty_message.reactions = []
        empty_message.attachments = []
        empty_message.reference = None
        empty_message.id = 11111

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def history_with_empty(*args, **kwargs):
            yield empty_message

        mock_channel.history = history_with_empty
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Should not add stats for empty messages
        mock_user_stats.batch_update_stats.assert_not_called()
        # But should still record to message history
        mock_db.add_history_messages.assert_called()

    @pytest.mark.asyncio
    async def test_process_channel_filters_low_reactions(self, mock_logger):
        """Test that messages below reaction threshold are not added to messages table."""
        mock_bot = MagicMock()
        mock_bot.user = MagicMock()
        mock_bot.user.id = 999

        mock_db = AsyncMock(spec=Database)
        mock_user_stats = AsyncMock(spec=UserStats)
        mock_filter = MagicMock(spec=MessageFilter)
        mock_filter.is_valid_message.return_value = True
        mock_image_processor = MagicMock(spec=ImageProcessor)

        manager = BackgroundTaskManager(
            bot=mock_bot,
            db=mock_db,
            user_stats=mock_user_stats,
            message_filter=mock_filter,
            logger=mock_logger,
            image_processor=mock_image_processor,
        )

        # Message with reactions below threshold (default is 4)
        low_react_message = MagicMock()
        low_react_message.author = MagicMock()
        low_react_message.author.id = 12345
        low_react_message.author.display_name = "TestUser"
        low_react_message.content = "This is a valid message content"
        low_react_message.created_at = datetime.datetime.now(datetime.UTC)
        low_react_message.attachments = []
        low_react_message.reference = None
        low_react_message.id = 11111

        reaction = MagicMock()
        reaction.count = 2  # Below threshold of 4
        low_react_message.reactions = [reaction]

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def history_with_low_react(*args, **kwargs):
            yield low_react_message

        mock_channel.history = history_with_low_react
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Should not add to messages table (below threshold)
        mock_db.add_messages.assert_not_called()
        # But should still update stats
        mock_user_stats.batch_update_stats.assert_called()

    @pytest.mark.asyncio
    async def test_process_channel_applies_message_filter(self, mock_logger):
        """Test that MessageFilter.is_valid_message is called for qualifying messages."""
        mock_bot = MagicMock()
        mock_bot.user = MagicMock()
        mock_bot.user.id = 999

        mock_db = AsyncMock(spec=Database)
        mock_user_stats = AsyncMock(spec=UserStats)
        mock_filter = MagicMock(spec=MessageFilter)
        mock_filter.is_valid_message.return_value = False  # Filter rejects
        mock_image_processor = MagicMock(spec=ImageProcessor)
        mock_image_processor.is_image.return_value = False

        manager = BackgroundTaskManager(
            bot=mock_bot,
            db=mock_db,
            user_stats=mock_user_stats,
            message_filter=mock_filter,
            logger=mock_logger,
            image_processor=mock_image_processor,
        )

        high_react_message = MagicMock()
        high_react_message.author = MagicMock()
        high_react_message.author.id = 12345
        high_react_message.author.display_name = "TestUser"
        high_react_message.content = "http://link.com"  # Would be filtered
        high_react_message.created_at = datetime.datetime.now(datetime.UTC)
        high_react_message.attachments = []
        high_react_message.reference = None
        high_react_message.id = 11111

        reaction = MagicMock()
        reaction.count = 10  # Above threshold
        reaction.emoji = "👍"
        high_react_message.reactions = [reaction]

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def history_with_filtered(*args, **kwargs):
            yield high_react_message

        mock_channel.history = history_with_filtered
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Message filter should be called
        mock_filter.is_valid_message.assert_called_with("http://link.com")
        # Should not add to messages table (filter rejected)
        mock_db.add_messages.assert_not_called()

    @pytest.mark.asyncio
    async def test_process_channel_updates_timestamp(self, task_manager):
        """Test that last scanned timestamp is updated after processing."""
        manager, mock_db, mock_user_stats = task_manager

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def empty_history(*args, **kwargs):
            return
            yield

        mock_channel.history = empty_history
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime(2024, 6, 15, tzinfo=datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Should update timestamp with scan_until time
        mock_db.update_last_scanned_timestamp.assert_called_once()
        call_args = mock_db.update_last_scanned_timestamp.call_args
        assert call_args[0][0] == 12345  # channel_id

    @pytest.mark.asyncio
    async def test_process_channel_batching(self, mock_logger):
        """Test that stats are batched at 100 items."""
        mock_bot = MagicMock()
        mock_bot.user = MagicMock()
        mock_bot.user.id = 999

        mock_db = AsyncMock(spec=Database)
        mock_user_stats = AsyncMock(spec=UserStats)
        mock_filter = MagicMock(spec=MessageFilter)
        mock_image_processor = MagicMock(spec=ImageProcessor)

        manager = BackgroundTaskManager(
            bot=mock_bot,
            db=mock_db,
            user_stats=mock_user_stats,
            message_filter=mock_filter,
            logger=mock_logger,
            image_processor=mock_image_processor,
        )

        # Create 150 messages to trigger batching
        messages = []
        for i in range(150):
            msg = MagicMock()
            msg.author = MagicMock()
            msg.author.id = 12345
            msg.author.display_name = "TestUser"
            msg.content = f"Message {i} with enough content"
            msg.created_at = datetime.datetime.now(datetime.UTC)
            msg.reactions = []
            msg.attachments = []
            msg.reference = None
            msg.id = 10000 + i
            messages.append(msg)

        mock_channel = MagicMock(spec=discord.TextChannel)
        mock_channel.name = "test-channel"
        mock_channel.id = 12345

        async def history_with_many(*args, **kwargs):
            for msg in messages:
                yield msg

        mock_channel.history = history_with_many
        mock_db.get_last_message_id.return_value = None
        mock_db.get_last_scanned_timestamp.return_value = None

        scan_until = datetime.datetime.now(datetime.UTC)

        await manager._process_channel(mock_channel, scan_until)

        # Should call batch_update_stats twice: once at 100, once for remaining 50
        assert mock_user_stats.batch_update_stats.call_count == 2


class TestTaskLoops:
    """Tests for LlumiBot task loop methods."""

    @pytest.mark.asyncio
    async def test_update_db_task_calls_update_db(self, llumi_cog):
        """Test that update_db_task executes task_manager.update_db."""
        cog, mock_db, mock_user_stats = llumi_cog

        cog.task_manager.update_db = AsyncMock()

        await cog.update_db_task()

        cog.task_manager.update_db.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_db_task_handles_exception(self, llumi_cog, caplog):
        """Test that update_db_task logs exception without crashing."""
        cog, mock_db, mock_user_stats = llumi_cog

        cog.task_manager.update_db = AsyncMock(side_effect=Exception("Test error"))

        # Should not raise exception
        await cog.update_db_task()

        # Should log exception
        assert "Error during periodic database update" in caplog.text

    @pytest.mark.asyncio
    async def test_update_usernames_task_calls_update_usernames(self, llumi_cog):
        """Test that update_usernames_task executes task_manager.update_usernames."""
        cog, mock_db, mock_user_stats = llumi_cog

        cog.task_manager.update_usernames = AsyncMock()

        await cog.update_usernames_task()

        cog.task_manager.update_usernames.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_usernames_task_handles_exception(self, llumi_cog, caplog):
        """Test that update_usernames_task logs exception without crashing."""
        cog, mock_db, mock_user_stats = llumi_cog

        cog.task_manager.update_usernames = AsyncMock(side_effect=Exception("Test error"))

        # Should not raise exception
        await cog.update_usernames_task()

        # Should log exception
        assert "Error during periodic username update" in caplog.text


class TestPostPrediction:
    """Tests for the _post_prediction method."""

    @pytest.mark.asyncio
    async def test_posts_to_predictions_channel(self, task_manager):
        """Test that prediction is posted to the configured predictions channel."""
        from strofkabot.config import PREDICTIONS_CHANNEL_ID
        from strofkabot.discord_db import Prediction

        manager, mock_db, _ = task_manager

        # Create mock channel
        mock_channel = MagicMock()
        mock_message = MagicMock()
        mock_message.add_reaction = AsyncMock()
        mock_channel.send = AsyncMock(return_value=mock_message)

        # Mock bot.get_channel to return our mock channel
        manager.bot.get_channel = MagicMock(return_value=mock_channel)

        # Create mock guild and member
        mock_member = MagicMock()
        mock_member.display_name = "TestUser"
        mock_member.display_avatar.url = "https://example.com/avatar.png"

        mock_guild = MagicMock()
        mock_guild.get_member = MagicMock(return_value=mock_member)
        manager.guild = mock_guild

        # Create prediction
        prediction = Prediction(
            id=1,
            author_id=12345,
            author_name="TestUser",
            channel_id=99999,  # Different from PREDICTIONS_CHANNEL_ID
            target_date=datetime.date(2025, 1, 15),
            prediction_text="Test prediction text",
            created_at=datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
            posted=False,
        )

        await manager._post_prediction(prediction)

        # Should get the predictions channel, not the original channel
        manager.bot.get_channel.assert_called_once_with(PREDICTIONS_CHANNEL_ID)
        mock_channel.send.assert_called_once()

    @pytest.mark.asyncio
    async def test_adds_voting_reactions(self, task_manager):
        """Test that thumbs up and thumbs down reactions are added."""
        from strofkabot.discord_db import Prediction

        manager, mock_db, _ = task_manager

        # Create mock channel and message
        mock_message = MagicMock()
        mock_message.add_reaction = AsyncMock()

        mock_channel = MagicMock()
        mock_channel.send = AsyncMock(return_value=mock_message)

        manager.bot.get_channel = MagicMock(return_value=mock_channel)

        # Create mock guild and member
        mock_member = MagicMock()
        mock_member.display_name = "TestUser"
        mock_member.display_avatar.url = "https://example.com/avatar.png"

        mock_guild = MagicMock()
        mock_guild.get_member = MagicMock(return_value=mock_member)
        manager.guild = mock_guild

        prediction = Prediction(
            id=1,
            author_id=12345,
            author_name="TestUser",
            channel_id=99999,
            target_date=datetime.date(2025, 1, 15),
            prediction_text="Test prediction text",
            created_at=datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
            posted=False,
        )

        await manager._post_prediction(prediction)

        # Should add both reactions
        assert mock_message.add_reaction.call_count == 2
        calls = mock_message.add_reaction.call_args_list
        assert calls[0][0][0] == "👍"
        assert calls[1][0][0] == "👎"

    @pytest.mark.asyncio
    async def test_logs_warning_when_channel_not_found(self, task_manager, caplog):
        """Test that warning is logged when predictions channel is not found."""
        from strofkabot.discord_db import Prediction

        manager, mock_db, _ = task_manager

        # Return None for channel (channel not found)
        manager.bot.get_channel = MagicMock(return_value=None)

        mock_guild = MagicMock()
        manager.guild = mock_guild

        prediction = Prediction(
            id=1,
            author_id=12345,
            author_name="TestUser",
            channel_id=99999,
            target_date=datetime.date(2025, 1, 15),
            prediction_text="Test prediction text",
            created_at=datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
            posted=False,
        )

        mock_db.get_due_predictions.return_value = [prediction]
        await manager.check_predictions()
        mock_db.mark_prediction_posted.assert_not_awaited()
        mock_db.increment_prediction_retry.assert_not_awaited()

        # Should log warning about channel not found
        assert "not found" in caplog.text


async def test_scan_rolls_back_failed_batch_and_resumes_at_exact_message(
    message_database, monkeypatch
):
    db = message_database
    bot = MagicMock()
    bot.user.id = 1
    manager = BackgroundTaskManager(
        bot, db, UserStats(db), MessageFilter(), logging.getLogger("test")
    )
    channel = MagicMock(id=7)
    channel.name = "channel"
    timestamp = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
    base = discord.utils.time_snowflake(timestamp)
    cutoff = timestamp + datetime.timedelta(days=1)

    async def history(*, after, **kwargs):
        start = after.id - base + 1 if isinstance(after, discord.Object) else 1
        for i in range(start, 151):
            yield MagicMock(
                id=base + i,
                author=MagicMock(id=2, display_name="test"),
                created_at=timestamp,
                reference=None,
                reactions=[],
                attachments=[],
                content="sample",
            )

    channel.history = history
    original = db.update_last_scanned_timestamp

    async def fail_second_batch(channel_id, date):
        if await db.get_last_message_id(channel_id) == base + 150:
            raise RuntimeError("interrupted")
        await original(channel_id, date)

    async def history_count() -> int:
        async with db.conn.execute("SELECT COUNT(*) FROM message_history") as cur:
            return (await cur.fetchone())[0]

    monkeypatch.setattr(db, "update_last_scanned_timestamp", fail_second_batch)
    await manager._process_channel(channel, cutoff)
    assert await db.get_last_scanned_timestamp(7) == timestamp
    assert await db.get_last_message_id(7) == base + 100
    assert (await db.fetch_user_monthly_stats(2, 2024, 1))[0] == 100
    assert await history_count() == 100
    monkeypatch.setattr(db, "update_last_scanned_timestamp", original)
    await manager._process_channel(channel, cutoff)
    assert (await db.fetch_user_monthly_stats(2, 2024, 1))[0] == 150
    assert await history_count() == 150
    assert await db.get_last_scanned_timestamp(7) == cutoff


async def test_text_and_forum_threads_have_independent_history(message_database):
    db = message_database
    bot = MagicMock()
    bot.user.id = 1
    manager = BackgroundTaskManager(
        bot, db, UserStats(db), MessageFilter(), logging.getLogger("test")
    )
    text, forum = MagicMock(id=5), MagicMock(id=6)
    text.name, forum.name = "text", "forum"
    manager.guild = MagicMock(text_channels=[text], forums=[forum])

    async def empty(**kwargs):
        if False:
            yield

    text.history = empty
    text.permissions_for.return_value.manage_threads = False
    private = MagicMock(id=7, me=None)
    private.is_private.return_value = True

    def thread(tid):
        child = MagicMock(id=tid)
        child.name = str(tid)
        child.is_private.return_value = False

        async def history(after, **kwargs):
            when = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
            if after < when:
                yield MagicMock(
                    id=tid,
                    author=MagicMock(id=2, display_name="test"),
                    created_at=when,
                    reference=None,
                    reactions=[],
                    attachments=[],
                    content="sample",
                )

        child.history = history
        return child

    for parent in (text, forum):
        active = thread(parent.id * 10)
        parent.threads = [active]
        parent.archived_threads.return_value.__aiter__.return_value = [
            active,
            thread(active.id + 1),
        ]
    text.threads.append(private)
    await manager.update_db()
    await manager.update_db()
    private.history.assert_not_called()
    async with db.conn.execute(
        "SELECT channel_id, channel_name FROM message_history ORDER BY channel_id"
    ) as cursor:
        assert await cursor.fetchall() == [
            (50, "text/50"),
            (51, "text/51"),
            (60, "forum/60"),
            (61, "forum/61"),
        ]
    assert (await db.fetch_user_monthly_stats(2, 2024, 1))[0] == 4
    for tid in (50, 51, 60, 61):
        assert await db.get_last_scanned_timestamp(tid)


async def test_sqlite_settings_and_single_username_commit(message_database):
    db = message_database
    for pragma, expected in [("journal_mode", "wal"), ("synchronous", 1), ("busy_timeout", 30000)]:
        async with db.conn.execute(f"PRAGMA {pragma}") as cursor:
            assert await cursor.fetchone() == (expected,)
    statements = []
    await db.conn.set_trace_callback(statements.append)
    await db.batch_upsert_user_mappings([(1, "one"), (2, "two")])
    assert statements.count("COMMIT") == 1
    assert await db.get_username_by_id(2) == "two"
