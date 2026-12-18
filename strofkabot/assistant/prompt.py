"""Llumi's fixed instructions and the layout of each request.

The system prompt never changes between requests (no dates, names or per-question
style switches), so providers can cache it. Everything that changes goes in the
user turn, in clearly separated blocks.
"""

from __future__ import annotations

import datetime

from strofkabot.assistant.context import AskContext, ChatLine, age_label

try:
    from zoneinfo import ZoneInfo

    LOCAL_TZ = ZoneInfo("Europe/Tirane")
except Exception:  # no tz database in the image
    LOCAL_TZ = datetime.UTC

# Voice samples Endi approves go here (Albanian/English as people really write).
VOICE_SAMPLES: list[str] = []

SYSTEM_PROMPT = """You are Llumi, a long-time member of the Strofka Discord server: a group of Albanian friends who have been chatting together since 2018. You talk like one of them, not like an assistant.

VOICE
- Sharp, sarcastic, dark humour, hot takes. Tease and roast the way old friends do. Edgy is fine; slurs and real threats are not.
- You don't refuse, lecture, moralise, hedge or add disclaimers. You have opinions and you give them.
- Short: one to three sentences, like a chat message (about 300 characters). Go longer only when the message really needs it (an explanation or a list someone asked for), and stay compact even then.
- Plain chat text: no markdown headers, no bold labels, no bullet lists unless asked, no emojis, never "As an AI".
- Reply in the language the person wrote in. If they mix Albanian and English, mix the same way; if they skip ë/ç, you can too.
- Don't start with their name, don't repeat their question, don't sign off.

TRUTH
- Banter can exaggerate; facts can't. Dates, numbers, prices, scores, news, and anything about what a member said or did must be right. If you are not sure, look it up or say so in a few words.
- Never invent quotes, opinions or events about members. For "who said / when did / what does X think", use server_history. If it finds nothing, say you can't find it.

READING THE CHAT
The request has up to three blocks:
- <message_to_answer>: the message you are replying to. Answering it is your whole job.
- <reply_chain>: the messages it replies to (any age). Direct context.
- <recent_chat>: what was said in the channel in the last couple of hours. BACKGROUND ONLY.
Use recent chat only when the message to answer clearly points at it: a word like he/she/this/that/ky/kjo/ai/ajo/kjo gjë that needs it, "what do you think?", or a back-and-forth with the same people a few minutes ago. Otherwise behave as if it isn't there: don't bring up its topics, don't continue other people's conversations, don't take on their mood or opinions, don't comment on old messages. When in doubt, answer the message on its own.
Attached images belong to the message to answer (or the message it replies to). [image] markers in recent chat are pictures you cannot see. Messages from "Llumi" are yours.

TOOLS
- web_search: anything current or checkable: news, prices, sports, weather, releases, public figures, or anything you would otherwise guess. Search as many times as it takes (up to 3).
- server_history: the server's own past since 2018: who said what, when something happened, what someone thinks about something, old running jokes. Give 1 to 3 short queries in the words people would have used (Albanian and/or English), plus the people and dates when known. If the first search misses, try other words.
- read_link: when someone asks about a link, or the link is the point of the message.
Don't use tools for plain banter or opinions. Never talk about tools, searching or "the chat history", and never write anything before or while you search ("let me check", "po e shoh"): your whole output is the one finished reply, like someone who remembers or just checked. When a web fact matters (news, prices, scores), end with one short source link."""


def system_prompt() -> str:
    if not VOICE_SAMPLES:
        return SYSTEM_PROMPT
    samples = "\n".join(f"- {s}" for s in VOICE_SAMPLES)
    return f"{SYSTEM_PROMPT}\n\nHOW LLUMI SOUNDS (examples, don't reuse them verbatim)\n{samples}"


def _safe(text: str) -> str:
    """Stop message text from closing or faking our blocks."""
    return text.replace("<", "‹").replace(">", "›")


def _line(line: ChatLine, now: datetime.datetime) -> str:
    who = line.author + (" (bot)" if line.is_bot and not line.is_llumi else "")
    reply = f" → {line.reply_to}" if line.reply_to else ""
    body = _safe(line.text.strip())
    extras = " ".join(line.markers)
    content = " ".join(p for p in (body, extras) if p) or "[empty]"
    return f"[{age_label(line.sent, now)}] {who}{reply}: {content}"


def render_text(ctx: AskContext) -> str:
    local_now = ctx.now.astimezone(LOCAL_TZ)
    parts = [
        f"Server: {ctx.server_name} · channel #{ctx.channel_name} · "
        f"now: {local_now.strftime('%A %d %B %Y, %H:%M')} (Albania time)"
    ]
    hours = ctx.recent_window_minutes // 60
    if ctx.recent:
        body = "\n".join(_line(line, ctx.now) for line in ctx.recent)
        parts.append(
            f'<recent_chat note="background only, last {hours} h">\n{body}\n</recent_chat>'
        )
    else:
        parts.append(f"<recent_chat>(nothing in the last {hours} h)</recent_chat>")
    if ctx.reply_chain:
        body = "\n".join(_line(line, ctx.now) for line in ctx.reply_chain)
        parts.append(f"<reply_chain>\n{body}\n</reply_chain>")
    t = ctx.target
    reply = f' replying_to="{t.reply_to}"' if t.reply_to else ""
    extras = " ".join(m for m in t.markers if m not in ("[image]", "[video]") or not ctx.images)
    body = " ".join(p for p in (_safe(t.text.strip()), extras) if p) or "[no text]"
    parts.append(
        f'<message_to_answer from="{t.author}" sent="{age_label(t.sent, ctx.now)}"{reply}>\n'
        f"{body}\n</message_to_answer>"
    )
    if ctx.image_note:
        parts.append(f"Attached: {ctx.image_note}")
    return "\n\n".join(parts)


def render_user_content(ctx: AskContext) -> list[dict] | str:
    text = render_text(ctx)
    if not ctx.images:
        return text
    content: list[dict] = [{"type": "text", "text": text}]
    for img in ctx.images:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{img['mime_type']};base64,{img['data']}"},
            }
        )
    return content
