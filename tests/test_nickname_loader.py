"""Tests for the nickname loader utility."""

from pathlib import Path

from strofkabot.utils.nickname_loader import load_nicknames


class TestLoadNicknames:
    """Tests for load_nicknames function."""

    def test_load_valid_nicknames_file(self, tmp_path: Path):
        """Should load nicknames from a valid YAML file."""
        nicknames_file = tmp_path / "nicknames.yaml"
        nicknames_file.write_text(
            """nicknames:
  123456789:
    - nick1
    - nick2
  987654321:
    - single_nick
"""
        )

        result = load_nicknames(nicknames_file)

        assert result == {
            123456789: ["nick1", "nick2"],
            987654321: ["single_nick"],
        }

    def test_load_empty_nicknames_file(self, tmp_path: Path):
        """Should return empty dict for file with empty nicknames."""
        nicknames_file = tmp_path / "nicknames.yaml"
        nicknames_file.write_text("nicknames:\n")

        result = load_nicknames(nicknames_file)

        assert result == {}

    def test_load_missing_file(self, tmp_path: Path):
        """Should return empty dict when file doesn't exist."""
        nonexistent = tmp_path / "nonexistent.yaml"

        result = load_nicknames(nonexistent)

        assert result == {}

    def test_load_malformed_yaml(self, tmp_path: Path):
        """Should return empty dict for malformed YAML."""
        nicknames_file = tmp_path / "nicknames.yaml"
        nicknames_file.write_text("this is not: valid: yaml: [")

        result = load_nicknames(nicknames_file)

        assert result == {}

    def test_load_missing_nicknames_key(self, tmp_path: Path):
        """Should return empty dict when 'nicknames' key is missing."""
        nicknames_file = tmp_path / "nicknames.yaml"
        nicknames_file.write_text("other_key:\n  - value\n")

        result = load_nicknames(nicknames_file)

        assert result == {}
