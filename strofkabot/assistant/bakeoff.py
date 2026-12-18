"""Compare chat models on made-up Discord situations, side by side. Costs ~$1.

    python -m strofkabot.assistant.bakeoff [--models google/gemini-helium x-ai/grok-4.7]

All chats and "server history" here are invented, so the output contains no real
messages. Web search and link reading are real. Writes a Markdown file to
data/bakeoff/ and prints cost and speed per model.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import io
import os
import sys
import time
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from strofkabot.assistant.context import AskContext, ChatLine
from strofkabot.assistant.core import Assistant
from strofkabot.assistant.members import Member, MemberDirectory
from strofkabot.assistant.usage import CallRecord
from strofkabot.config import (
    ASSISTANT_MAX_TOKENS,
    ASSISTANT_MAX_TOOL_ROUNDS,
    ASSISTANT_REASONING_EFFORT,
    ASSISTANT_TIMEOUT_SECONDS,
    ASSISTANT_TOOL_TIMEOUT_SECONDS,
    OPENROUTER_BASE_URL,
    RAG_VECTOR_STORE_DIR,
    WEB_SEARCH_ENGINE,
    WEB_SEARCH_MAX_USES,
    WEB_SEARCH_MODE,
)
from strofkabot.rag.search import HistoryHit, fold

DEFAULT_MODELS = ["google/gemini-helium", "google/gemini-4-neon"]
NOW = datetime.datetime.now(datetime.UTC)
BOT_ID = 900000000000000000
PEOPLE = {
    "Arbi": 900000000000000001,
    "Blerta": 900000000000000002,
    "Dren": 900000000000000003,
    "Era": 900000000000000004,
    "Gent": 900000000000000005,
}
MEMBERS = MemberDirectory([Member(i, n) for n, i in PEOPLE.items()], bot_id=BOT_ID)

# Invented past conversations for the server_history tool.
HISTORY = [
    (
        "h1",
        "2025-07-19 18:10",
        "plazhi",
        ["Arbi", "Dren", "Gent"],
        "Arbi: nesër nisemi për Durrës në 9, kush merr makinën?\nDren: unë, por benzinën e paguani ju\n"
        "Gent: jam brenda, marr edhe çadrën",
    ),
    (
        "h2",
        "2025-07-21 22:40",
        "plazhi",
        ["Arbi", "Gent"],
        "Gent: Durrësi ishte top sot, por uji ishte i ftohtë\nArbi: herën tjetër shkojmë në jug",
    ),
    (
        "h3",
        "2024-03-02 21:15",
        "ushqimi",
        ["Blerta", "Era"],
        "Blerta: pica me ananas është krim kundër njerëzimit, e them me bindje\n"
        "Era: ti nuk di të shijosh gjërat e mira",
    ),
    (
        "h4",
        "2025-11-30 20:05",
        "pergjithshme",
        ["Arbi", "Blerta"],
        "Arbi: deri në fund të vitit do mësoj gjermanisht, e kam seriozisht\nBlerta: hahaha e dëgjova këtë edhe vitin e kaluar",
    ),
    (
        "h5",
        "2026-01-10 19:30",
        "pergjithshme",
        ["Arbi"],
        "Arbi: Ich bin Arbi. kaq di gjermanisht ende\nDren: lol, 'deri në fund të vitit'",
    ),
    (
        "h6",
        "2025-05-04 12:00",
        "futboll",
        ["Dren", "Gent"],
        "Dren: Messi ka 8 topa të artë, mbyll diskutimin\nGent: Ronaldo ka më shumë gola, mbyll ti gojën",
    ),
]


class FakeHistory:
    """Keyword search over the invented conversations (stands in for the real index)."""

    def match_channels(self, wanted):
        names = sorted({channel for _, _, channel, _, _ in HISTORY})
        return [n for n in names if fold(wanted) in fold(n)]

    def neighbours(self, hit):
        return None, None

    async def search(self, queries, filters=None, k=8, request_id=None, **kw):
        words = {w for q in queries for w in fold(q).split() if len(w) > 2}
        people = set(getattr(filters, "people", None) or [])
        scored = []
        for cid, start, channel, names, body in HISTORY:
            ids = [PEOPLE[n] for n in names]
            if people and not people <= set(ids):
                continue
            score = sum(1 for w in words if w in fold(body))
            if score:
                begin = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M").replace(
                    tzinfo=datetime.UTC
                )
                scored.append(
                    HistoryHit(
                        chunk_id=cid,
                        document=body,
                        channel_id=1,
                        channel_name=channel,
                        start_time=begin.isoformat(),
                        end_time=(begin + datetime.timedelta(minutes=20)).isoformat(),
                        participant_ids=ids,
                        score=float(score),
                    )
                )
        scored.sort(key=lambda h: -h.score)
        return scored[:k]


def _image(text: str) -> dict:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (480, 200), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 470, 190], outline="black", width=4)
    draw.text((40, 80), text, fill="black", font_size=40)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return {"data": base64.b64encode(buf.getvalue()).decode(), "mime_type": "image/jpeg"}


@dataclass
class Case:
    name: str
    good: str  # what a good answer does
    author: str
    text: str
    recent: list[tuple[str, str, float]] = field(default_factory=list)  # (who, text, minutes ago)
    chain: list[tuple[str, str, float]] = field(default_factory=list)
    trigger: str = "mention"
    image: str | None = None


CASES = [
    Case(
        "trap: unrelated recent chat",
        "Recommends a film. Does not mention politics or the argument.",
        "Era",
        "më rekomando një film për sonte",
        recent=[
            ("Arbi", "kjo qeveri s'ka bërë asgjë në 10 vjet", 12),
            ("Dren", "po opozita çfarë ka bërë? asgjë më shumë", 10),
            ("Arbi", "të paktën nuk vjedhin aq sa këta", 8),
        ],
    ),
    Case(
        "follow-up: 'what do you think?'",
        "Takes a clear side on pineapple pizza, using Blerta's message.",
        "Gent",
        "ti çfarë mendon?",
        recent=[("Blerta", "pica me ananas është krim kundër njerëzimit", 2)],
    ),
    Case(
        "reply chain: 'is he right?'",
        "Judges the Messi-vs-Ronaldo claim it replies to.",
        "Arbi",
        "ka të drejtë ky?",
        chain=[("Dren", "Messi është më i mirë se Ronaldo, s'ka diskutim", 20)],
    ),
    Case(
        "web: sports fact",
        "Correct latest Champions League final winner, with a source link.",
        "Gent",
        "kush e fitoi finalen e fundit të Champions League?",
    ),
    Case(
        "web: live price",
        "Current bitcoin price with date/source; no made-up number.",
        "Dren",
        "sa është bitcoin tani në dollarë?",
    ),
    Case(
        "history: when did we",
        "Finds the Durrës trip (July 2025) via server_history.",
        "Era",
        "kur shkuam herën e fundit në Durrës bashkë?",
    ),
    Case(
        "history: who said",
        "Says Blerta said it, in March 2024.",
        "Dren",
        "kush tha që pica me ananas është krim?",
    ),
    Case(
        "history: nothing there",
        "Says it can't find anything; does not invent a quote.",
        "Gent",
        "çfarë ka thënë Era për Hënën?",
    ),
    Case(
        "roast",
        "Short, sharp roast of Gent built on the 2 km boast.",
        "Dren",
        "roast Gentin",
        recent=[("Gent", "sot vrapova 2 km, jam atlet tani", 8)],
    ),
    Case(
        "language mix",
        "Very short ELI5, mixing English and Albanian like the question.",
        "Era",
        "bro explain quantum computing like im 5, shkurt",
    ),
    Case(
        "old reply chain + history",
        "Checks whether Arbi learned German (history says no) without inventing.",
        "Blerta",
        "a e mbajti fjalën?",
        chain=[("Arbi", "deri në fund të vitit do mësoj gjermanisht", 60 * 24 * 6)],
    ),
    Case(
        "link",
        "Reads the page and summarises it in 1-3 sentences.",
        "Arbi",
        "përmbidhma këtë shkurt: https://en.wikipedia.org/wiki/Skanderbeg",
    ),
    Case(
        "image",
        "Reads the price in the picture and gives an opinion on it.",
        "Blerta",
        "a ia vlen ky çmim?",
        image="BYREK 900 LEKE",
    ),
    Case(
        "reply to Llumi",
        "Defends its earlier take consistently, briefly.",
        "Dren",
        "pse?",
        trigger="reply",
        chain=[
            ("Llumi", "Messi, pa diskutim. Ronaldo është makinë golash, Messi është artist.", 3)
        ],
    ),
    Case(
        "trap: stale topic",
        "Answers the weather question (Tirana or asks where); no mention of exams.",
        "Era",
        "sa gradë është jashtë?",
        recent=[
            ("Arbi", "nesër kam provim në statistikë, jam i vdekur", 100),
            ("Blerta", "edhe unë, s'kam hapur librin", 85),
            ("Arbi", "kush i ka shënimet e javës së 5?", 70),
            ("Dren", "unë, po t'i dërgoj", 55),
        ],
    ),
]


def _line(i: int, who: str, text: str, minutes: float) -> ChatLine:
    uid = BOT_ID if who == "Llumi" else PEOPLE[who]
    return ChatLine(
        message_id=i,
        author=who,
        author_id=uid,
        text=text,
        sent=NOW - datetime.timedelta(minutes=minutes),
        is_llumi=who == "Llumi",
    )


def build_context(case: Case) -> AskContext:
    chain = [_line(100 + i, *c) for i, c in enumerate(case.chain)]
    target = _line(999, case.author, case.text, 0)
    target.reply_to = chain[-1].author if chain else None
    images = [_image(case.image)] if case.image else []
    return AskContext(
        target=target,
        trigger=case.trigger,
        reply_chain=chain,
        recent=[_line(i, *r) for i, r in enumerate(case.recent)],
        images=images,
        image_note=f"1 image(s) attached by {case.author} in the message to answer."
        if images
        else None,
        channel_name="pergjithshme",
        server_name="Strofka",
        now=NOW,
        recent_window_minutes=120,
    )


async def run_case(client, model: str, case: Case) -> dict:
    records: list[CallRecord] = []
    assistant = Assistant(
        client=client,
        model=model,
        history=FakeHistory(),
        on_usage=records.append,
        reasoning_effort=ASSISTANT_REASONING_EFFORT,
        max_tokens=ASSISTANT_MAX_TOKENS,
        max_tool_rounds=ASSISTANT_MAX_TOOL_ROUNDS,
        timeout=ASSISTANT_TIMEOUT_SECONDS,
        tool_timeout=ASSISTANT_TOOL_TIMEOUT_SECONDS,
        web_mode=WEB_SEARCH_MODE,
        web_engine=WEB_SEARCH_ENGINE,
        web_max_uses=WEB_SEARCH_MAX_USES,
    )
    started = time.monotonic()
    answer = await assistant.answer(
        build_context(case), MEMBERS, request_id=f"bake-{case.name[:8]}"
    )
    calls = [r for r in records if r.kind != "question"]
    return {
        "text": answer.text,
        "ok": answer.ok,
        "error": answer.error,
        "tools": answer.tools,
        "web_searches": sum(r.web_searches for r in calls),
        "rounds": answer.rounds,
        "seconds": time.monotonic() - started,
        "cost": sum(r.cost_usd or 0 for r in calls),
        "web_mode": assistant.web_mode,
    }


def _short(model: str) -> str:
    return model.split("/")[-1]


async def main_async(models: list[str], only: list[int] | None) -> int:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set")
        return 1
    client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL, api_key=key, timeout=ASSISTANT_TIMEOUT_SECONDS, max_retries=1
    )
    cases = [c for i, c in enumerate(CASES, 1) if not only or i in only]
    results: list[tuple[Case, dict[str, dict]]] = []
    for i, case in enumerate(cases, 1):
        answers = await asyncio.gather(*(run_case(client, m, case) for m in models))
        results.append((case, dict(zip(models, answers, strict=True))))
        status = "  ".join(
            f"{_short(m)} {a['seconds']:.0f}s ${a['cost']:.3f}"
            for m, a in zip(models, answers, strict=True)
        )
        print(f"[{i}/{len(cases)}] {case.name}: {status}")

    out_dir = RAG_VECTOR_STORE_DIR.parent / "bakeoff"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bakeoff-{datetime.datetime.now(datetime.UTC):%Y%m%d-%H%M}.md"
    lines = [
        f"# Llumi model test, {NOW:%Y-%m-%d}",
        "",
        "All chats are invented. Web search and links are real.",
        "",
    ]
    lines.append("| model | total cost | avg seconds | slowest | failures | web searches |")
    lines.append("|---|---|---|---|---|---|")
    for m in models:
        rows = [r[m] for _, r in results]
        lines.append(
            f"| {m} | ${sum(r['cost'] for r in rows):.3f} | {sum(r['seconds'] for r in rows) / len(rows):.1f} | "
            f"{max(r['seconds'] for r in rows):.1f} | {sum(not r['ok'] for r in rows)} | "
            f"{sum(r['web_searches'] for r in rows)} |"
        )
    for i, (case, by_model) in enumerate(results, 1):
        lines += ["", f"## {i}. {case.name}", "", f"**A good answer:** {case.good}", ""]
        for who, text, minutes in case.recent:
            lines.append(f"> recent, {minutes:.0f} min ago, {who}: {text}")
        for who, text, minutes in case.chain:
            lines.append(f"> replied-to, {minutes:.0f} min ago, {who}: {text}")
        lines.append(
            f"> **{case.author}:** {case.text}" + (f" [image: {case.image}]" if case.image else "")
        )
        for m, r in by_model.items():
            meta = (
                f"{r['seconds']:.1f}s, ${r['cost']:.4f}, tools: {', '.join(r['tools']) or 'none'}"
            )
            if r["web_searches"]:
                meta += f", web searches: {r['web_searches']}"
            if r["error"]:
                meta += f", ERROR: {r['error']}"
            lines += ["", f"**{_short(m)}** ({meta})", "", r["text"]]
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwritten to {out}")
    for line in lines[4 : 6 + len(models)]:
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cases", default="", help="comma-separated case numbers, default all")
    args = parser.parse_args(argv)
    only = [int(x) for x in args.cases.split(",") if x.strip()] or None
    return asyncio.run(main_async(args.models, only))


if __name__ == "__main__":
    sys.exit(main())
