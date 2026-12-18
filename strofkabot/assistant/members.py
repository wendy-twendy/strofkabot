"""Who is who on the server: names, nicknames and mention rewriting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from strofkabot.rag.search import fold

MENTION_RE = re.compile(r"<@!?(\d{15,21})>")
CHANNEL_RE = re.compile(r"<#(\d{15,21})>")
ROLE_RE = re.compile(r"<@&(\d{15,21})>")
CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w+):\d{15,21}>")


@dataclass
class Member:
    id: int
    name: str  # what the server calls them: first custom nickname, else display name
    aliases: list[str] = field(default_factory=list)  # display name, username, nicknames


class MemberDirectory:
    """Lookup of server members by id or by any of their names (accent-insensitive)."""

    def __init__(self, members: list[Member] | None = None, bot_id: int | None = None):
        self._by_id: dict[int, Member] = {}
        self._by_alias: dict[str, set[int]] = {}
        self.bot_id = bot_id
        for member in members or []:
            self.add(member)

    def add(self, member: Member) -> None:
        self._by_id[member.id] = member
        for alias in {member.name, *member.aliases}:
            if alias:
                self._by_alias.setdefault(fold(alias.strip().lstrip("@")), set()).add(member.id)

    @classmethod
    def from_guild(
        cls, guild, nicknames: dict[int, list[str]] | None, bot_id: int | None = None
    ) -> MemberDirectory:
        nicknames = nicknames or {}
        directory = cls(bot_id=bot_id)
        if guild is not None:
            for m in guild.members:
                custom = nicknames.get(m.id, [])
                directory.add(
                    Member(
                        id=m.id,
                        name=custom[0] if custom else m.display_name,
                        aliases=[
                            m.display_name,
                            m.name,
                            getattr(m, "global_name", None) or "",
                            *custom,
                        ],
                    )
                )
        # People who left the server can still appear in history and nicknames.
        for uid, custom in nicknames.items():
            if uid not in directory._by_id and custom:
                directory.add(Member(id=uid, name=custom[0], aliases=list(custom)))
        return directory

    def name_of(self, user_id: int, fallback: str | None = None) -> str:
        if self.bot_id is not None and user_id == self.bot_id:
            return "Llumi"
        member = self._by_id.get(user_id)
        if member:
            return member.name
        return fallback or f"user-{str(user_id)[-4:]}"

    def resolve(self, name: str) -> list[int]:
        """Member ids whose name/nickname equals `name` (accent/case-insensitive)."""
        key = fold(name.strip().lstrip("@"))
        if not key:
            return []
        if key.isdigit() and int(key) in self._by_id:
            return [int(key)]
        return sorted(self._by_alias.get(key, set()))

    def readable(self, text: str, channel_names: dict[int, str] | None = None) -> str:
        """Turn Discord markup into what a person sees: <@id> → @Name, <#id> → #name."""
        if not text:
            return text
        text = MENTION_RE.sub(lambda m: "@" + self.name_of(int(m.group(1))), text)
        if channel_names is not None:
            text = CHANNEL_RE.sub(
                lambda m: "#" + channel_names.get(int(m.group(1)), "channel"), text
            )
        text = ROLE_RE.sub("@role", text)
        return CUSTOM_EMOJI_RE.sub(lambda m: f":{m.group(1)}:", text)
