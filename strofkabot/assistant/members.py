"""Who is who on the server: names, nicknames and mention rewriting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from strofkabot.assistant.history import fold

MENTION_RE = re.compile(r"<@!?(\d{15,21})>")
CHANNEL_RE = re.compile(r"<#(\d{15,21})>")
ROLE_RE = re.compile(r"<@&(\d{15,21})>")
CUSTOM_EMOJI_RE = re.compile(r"<a?:(\w+):\d{15,21}>")
# Albanian case endings on names (folded, longest first): dejvit, gerrin, papës, rizon.
_NAME_ENDINGS = ("it", "in", "ut", "un", "es", "en", "s", "n", "t", "u", "i", "a", "e")
_DOUBLE_RE = re.compile(r"(.)\1")


@dataclass
class Member:
    id: int
    name: str  # what the server calls them: first custom nickname, else display name
    aliases: list[str] = field(default_factory=list)  # display name, username, nicknames
    nicknames: list[str] = field(default_factory=list)  # the server's own names (nicknames.yaml)


class MemberDirectory:
    """Lookup of server members by id or by any of their names (accent-insensitive)."""

    def __init__(self, members: list[Member] | None = None, bot_id: int | None = None):
        self._by_id: dict[int, Member] = {}
        self._by_alias: dict[str, set[int]] = {}
        self._collapsed: dict[str, set[int]] | None = None
        self._collapsed_size = -1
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
                        nicknames=list(custom),
                    )
                )
        # People who left the server can still appear in history and nicknames.
        for uid, custom in nicknames.items():
            if uid not in directory._by_id and custom:
                directory.add(
                    Member(id=uid, name=custom[0], aliases=list(custom), nicknames=list(custom))
                )
        return directory

    def name_of(self, user_id: int, fallback: str | None = None) -> str:
        if self.bot_id is not None and user_id == self.bot_id:
            return "Llumi"
        member = self._by_id.get(user_id)
        if member:
            return member.name
        return fallback or f"user-{str(user_id)[-4:]}"

    def resolve(self, name: str) -> list[int]:
        """Member ids whose name/nickname equals `name` (accent/case-insensitive).

        Falls back to Albanian case forms (dejvit → dejvi, gerrin → geri, papës → papa)
        when nothing matches exactly; a fallback only counts if it points at one member.
        """
        key = fold(name.strip().lstrip("@"))
        if not key:
            return []
        if key.isdigit() and int(key) in self._by_id:
            return [int(key)]
        exact = self._by_alias.get(key)
        if exact:
            return sorted(exact)
        found: set[int] = set()
        for stem in _stems(key):
            found |= self._by_alias.get(stem, set()) | self._by_collapsed().get(stem, set())
        return sorted(found) if len(found) == 1 else []

    def _by_collapsed(self) -> dict[str, set[int]]:
        """Aliases with doubled letters collapsed (gerri and geri both → geri)."""
        if self._collapsed is None or self._collapsed_size != len(self._by_alias):
            collapsed: dict[str, set[int]] = {}
            for alias, ids in self._by_alias.items():
                collapsed.setdefault(_DOUBLE_RE.sub(r"\1", alias), set()).update(ids)
            self._collapsed, self._collapsed_size = collapsed, len(self._by_alias)
        return self._collapsed

    def names_of(self, member_id: int) -> list[str]:
        """Every name a member goes by (server name first)."""
        member = self._by_id.get(member_id)
        return [member.name, *member.aliases] if member else []

    def roster(self, limit: int = 80) -> str:
        """One line per regular (members with server nicknames): name (other names)."""
        lines = []
        for member in self._by_id.values():
            if not member.nicknames:
                continue
            others = []
            for alias in [*member.nicknames, *member.aliases]:
                if (
                    alias
                    and fold(alias) != fold(member.name)
                    and fold(alias) not in map(fold, others)
                ):
                    others.append(alias)
            lines.append(member.name + (f" ({', '.join(others[:4])})" if others else ""))
        return "; ".join(sorted(lines, key=fold)[:limit])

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


def _stems(key: str) -> list[str]:
    """Possible base forms of an inflected (folded) name, with doubled letters collapsed too."""
    stems: list[str] = []
    for ending in _NAME_ENDINGS:
        if key.endswith(ending) and len(key) - len(ending) >= 2:
            base = key[: -len(ending)]
            stems += [s for s in (base, base + "a", base + "i") if len(s) >= 3]
    out: list[str] = []
    for stem in stems:
        for form in (stem, _DOUBLE_RE.sub(r"\1", stem)):
            if form not in out:
                out.append(form)
    return out
