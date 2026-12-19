"""Answer one Discord message: a single model with tools, in a bounded loop."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import openai
from openai import AsyncOpenAI

from strofkabot.assistant.context import AskContext
from strofkabot.assistant.members import MemberDirectory
from strofkabot.assistant.prompt import render_user_content, system_prompt
from strofkabot.assistant.style import StyleExample, pick
from strofkabot.assistant.tools import ToolRunner, tool_specs
from strofkabot.assistant.usage import CallRecord, usage_fields
from strofkabot.rag.search import HistorySearch

logger = logging.getLogger(__name__)

# What people see when something fails. Never raw errors.
FAILURE_REPLIES = {
    "no_credits": "Më mbaroi benzina e trurit (kreditet e AI). Kthehem sapo dikush të mbushë.",
    "rate_limited": "Shumë pyetje njëherësh. Më lini një minutë të marr frymë.",
    "timeout": "M'u ngrit truri duke e menduar këtë. Provo prapë pak më vonë.",
    "empty": "Më ngeli fjala në fyt. Pyet ndryshe.",
    "provider": "Diçka u prish nga ana ime. Provo prapë pak më vonë.",
    "blocked": "google ma bllokoi kete para se ta lexoja. per here te pare jam dakord me ta.",
}
# When Google's safety filter blocks a message, Llumi first gets one more try with the
# message hidden, to roast the asker in its own words; if that fails, one of these.
BLOCKED_REPLIES = [
    FAILURE_REPLIES["blocked"],
    "mesazhi yt u ndal ne dogane. s'e di cfare kishte brenda, po me ty zakonisht s'eshte asgje e zgjuar.",
    "kjo s'kaloi filtrin. provo dicka qe s'te fut ne ndonje liste.",
    "edhe filtri i google hoqi dore nga ti. s'di ca shkrove, po mire e beri.",
]
BLOCKED_REPLIES_EN = [
    "google blocked that before i could even read it. for once i'm on their side.",
    "your message got stopped at customs. no idea what was in it, probably nothing smart.",
    "that didn't clear the filter. try something that won't put you on a watchlist.",
]
BLOCKED_NOTE = (
    "[note from the bot, not a member: Google's safety filter blocked this message before "
    "you could read it, so you don't know what it said. Don't guess its content, don't "
    "mention safety policies, don't lecture, and give no instructions of any kind. Reply "
    "in {language} with one short, aggressive, sarcastic attack mocking them for getting filtered.]"
)
BLOCKED_TIMEOUT_SECONDS = 20

_ALBANIAN_CUES = frozenset(
    {
        "apo",
        "asnje",
        "cfare",
        "cila",
        "cili",
        "dhe",
        "dicka",
        "duhet",
        "edhe",
        "eshte",
        "fare",
        "gjithe",
        "ishte",
        "jane",
        "jemi",
        "kam",
        "kane",
        "kemi",
        "kete",
        "keto",
        "ketu",
        "kur",
        "kush",
        "me",
        "mire",
        "mos",
        "mua",
        "mund",
        "nga",
        "nje",
        "nqs",
        "nuk",
        "pak",
        "per",
        "pse",
        "qe",
        "shume",
        "si",
        "ska",
        "sot",
        "te",
        "ti",
        "une",
        "vetem",
    }
)
_ENGLISH_CUES = frozenset(
    {
        "about",
        "actually",
        "because",
        "could",
        "does",
        "dont",
        "from",
        "have",
        "honestly",
        "how",
        "make",
        "please",
        "should",
        "tell",
        "that",
        "the",
        "this",
        "what",
        "when",
        "where",
        "which",
        "with",
        "would",
        "you",
        "your",
    }
)
_ASCII_WORD_RE = re.compile(r"[a-z]+")


def _reply_language_hint(text: str) -> str:
    """Infer Albanian/English style without leaking any message content."""
    lower = (text or "").lower()
    if "ë" in lower or "ç" in lower:
        return "Albanian"
    words = set(_ASCII_WORD_RE.findall(lower))
    sq = len(words & _ALBANIAN_CUES)
    en = len(words & _ENGLISH_CUES)
    if en >= 2 and sq == 0:
        return "English"
    return "casual Albanian without ë/ç"


_TRANSCRIPT_PREFIX_RE = re.compile(r"^\s*(?:\[[^\]]{1,40}\]\s*)?Llumi\s*:\s*", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(r"</?(?:message_to_answer|reply_chain|recent_chat|style_examples)[^>]*>")
# Numbered citation links some models add after web search: "[[1]](https://...)".
# Sent before the last round: tool_choice "none" alone is not always obeyed, and a
# model that keeps calling tools would leave the member with no reply.
FINAL_ROUND_NOTE = (
    "[note from the bot, not a member] No more searches or tools are possible. "
    "Reply now with what you found; if you didn't find it, say so briefly in character."
)
_CITATION_RE = re.compile(r"\s*\[\[\d+\]\]\((https?://[^)\s]+)\)")


@dataclass
class Answer:
    text: str
    ok: bool
    error: str | None = None
    rounds: int = 0
    tools: list[str] = field(default_factory=list)
    cost_usd: float = 0.0
    seconds: float = 0.0


class ContentBlocked(RuntimeError):
    """The provider's safety filter stopped the reply (finish_reason content_filter)."""

    status_code = 403


def error_kind(exc: BaseException) -> str:
    if isinstance(exc, (TimeoutError, openai.APITimeoutError)):
        return "timeout"
    status = getattr(exc, "status_code", None)
    if status == 402:
        return "no_credits"
    if status == 429:
        return "rate_limited"
    if status in (400, 403) and "blocked" in str(exc).lower():
        return "blocked"  # e.g. 403 "Gemini blocked the request: OTHER"
    return "provider"


def _short_error(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    return f"http_{status}" if status else type(exc).__name__


def clean_reply(text: str) -> str:
    text = _BLOCK_TAG_RE.sub("", text or "")
    text = _TRANSCRIPT_PREFIX_RE.sub("", text, count=1)
    text = _CITATION_RE.sub(lambda m: _citation(m, text), text)
    return text.strip()


def _citation(match: re.Match, text: str) -> str:
    """Drop a numbered citation whose link is already in the reply; else keep the bare link."""
    url = match.group(1)
    return "" if text.count(url) > 1 else f" {url}"


def _assistant_turn(message) -> dict:
    """The assistant's tool-calling turn, sent back as-is on the next round.

    reasoning_details carries the model's thought signatures; Gemini needs them back
    to keep reasoning across tool calls.
    """
    turn: dict = {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ],
    }
    details = getattr(message, "reasoning_details", None)
    if details is None:
        details = (getattr(message, "model_extra", None) or {}).get("reasoning_details")
    if details:
        turn["reasoning_details"] = details
    return turn


class Assistant:
    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        history: HistorySearch | None,
        on_usage: Callable[[CallRecord], None] | None,
        reasoning_effort: str = "low",
        max_tokens: int = 4000,
        max_tool_rounds: int = 4,
        timeout: float = 60,
        tool_timeout: float = 25,
        web_mode: str = "server_tool",
        web_engine: str = "native",
        web_max_uses: int = 3,
        history_k: int = 8,
        history_mode: str = "text",
        snippet_chars: int = 1800,
        style_examples: list[StyleExample] | None = None,
        style_examples_per_request: int = 6,
    ):
        self.client = client
        self.model = model
        self.history = history
        self.on_usage = on_usage
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.max_tool_rounds = max_tool_rounds
        self.timeout = timeout
        self.tool_timeout = tool_timeout
        self.web_mode = web_mode
        self.web_engine = web_engine
        self.web_max_uses = web_max_uses
        self.history_k = history_k
        self.history_mode = history_mode
        self.snippet_chars = snippet_chars
        self.style_examples = style_examples or []
        self.style_examples_per_request = style_examples_per_request

    def _record(self, record: CallRecord) -> None:
        if self.on_usage is not None:
            try:
                self.on_usage(record)
            except Exception:
                logger.exception("usage callback failed")

    async def answer(
        self,
        ctx: AskContext,
        members: MemberDirectory,
        *,
        request_id: str,
        channel_id: int | None = None,
    ) -> Answer:
        started = time.monotonic()
        runner = ToolRunner(
            history=self.history,
            members=members,
            client=self.client,
            model=self.model,
            on_usage=self._record,
            request_id=request_id,
            history_k=self.history_k,
            history_mode=self.history_mode,
            snippet_chars=self.snippet_chars,
            web_engine=self.web_engine,
            timeout=self.tool_timeout,
        )
        result = Answer(text="", ok=False)
        try:
            async with asyncio.timeout(self.timeout):
                result = await self._loop(ctx, runner, request_id, channel_id)
        except Exception as exc:  # includes TimeoutError from asyncio.timeout
            kind = error_kind(exc)
            if kind == "provider":
                logger.exception("assistant failed (request %s)", request_id)
            else:
                logger.warning(
                    "assistant %s (request %s): %s", kind, request_id, type(exc).__name__
                )
            result.ok = False
            result.error = kind
            result.text = FAILURE_REPLIES[kind]
            if kind == "blocked":
                result.text, blocked_cost = await self._blocked_reply(ctx, request_id, channel_id)
                result.cost_usd += blocked_cost
        result.tools = runner.used
        result.seconds = round(time.monotonic() - started, 3)
        self._record(
            CallRecord(
                kind="question",
                model=self.model,
                ok=result.ok,
                seconds=result.seconds,
                tools=",".join(runner.used),
                trigger=ctx.trigger,
                channel_id=channel_id,
                request_id=request_id,
                error=result.error,
            )
        )
        logger.info(
            "answered request %s ok=%s error=%s rounds=%d tools=%s cost=$%.4f in %.1fs",
            request_id,
            result.ok,
            result.error,
            result.rounds,
            ",".join(runner.used) or "-",
            result.cost_usd,
            result.seconds,
        )
        return result

    async def _blocked_reply(
        self, ctx: AskContext, request_id: str, channel_id
    ) -> tuple[str, float]:
        """A jab in Llumi's voice for a message Google's filter blocked (no tools, no chat)."""
        language = _reply_language_hint(ctx.target.text)
        hidden = dataclasses.replace(
            ctx,
            target=dataclasses.replace(
                ctx.target, text=BLOCKED_NOTE.format(language=language), markers=[]
            ),
            reply_chain=[],
            recent=[],
            images=[],
            image_note=None,
        )
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": render_user_content(hidden)},
        ]
        try:
            async with asyncio.timeout(BLOCKED_TIMEOUT_SECONDS):
                response, cost = await self._call(
                    messages, [], True, request_id, channel_id, ctx.trigger
                )
            text = clean_reply(response.choices[0].message.content or "")
            if text:
                return text, cost
        except Exception as exc:
            logger.warning("blocked reply failed (request %s): %s", request_id, type(exc).__name__)
        fallbacks = BLOCKED_REPLIES_EN if language == "English" else BLOCKED_REPLIES
        return random.choice(fallbacks), 0.0

    async def _call(
        self,
        messages: list[dict],
        tools: list[dict],
        final: bool,
        request_id: str,
        channel_id,
        trigger,
    ):
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "extra_body": {"reasoning": {"effort": self.reasoning_effort}},
        }
        if tools:
            kwargs["tools"] = tools  # resent every round, as providers require
            kwargs["tool_choice"] = "none" if final else "auto"
        started = time.monotonic()
        try:
            response = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            self._record(
                CallRecord(
                    kind="answer",
                    model=self.model,
                    ok=False,
                    seconds=round(time.monotonic() - started, 3),
                    trigger=trigger,
                    channel_id=channel_id,
                    request_id=request_id,
                    error=_short_error(exc),
                )
            )
            raise
        fields = usage_fields(response.usage)
        self._record(
            CallRecord(
                kind="answer",
                model=getattr(response, "model", None) or self.model,
                ok=True,
                seconds=round(time.monotonic() - started, 3),
                trigger=trigger,
                channel_id=channel_id,
                request_id=request_id,
                **fields,
            )
        )
        return response, fields.get("cost_usd") or 0.0

    async def _loop(
        self, ctx: AskContext, runner: ToolRunner, request_id: str, channel_id
    ) -> Answer:
        messages: list[dict] = [
            {"role": "system", "content": system_prompt(runner.members.roster())},
            {
                "role": "user",
                "content": render_user_content(
                    ctx,
                    pick(
                        self.style_examples,
                        self.style_examples_per_request,
                        request_id,
                        avoid_text=ctx.target.text,
                    ),
                ),
            },
        ]
        answer = Answer(text="", ok=False)
        rounds = 0
        while True:
            final = rounds >= self.max_tool_rounds
            if final and messages[-1].get("content") != FINAL_ROUND_NOTE:
                messages.append({"role": "user", "content": FINAL_ROUND_NOTE})
            tools = tool_specs(
                self.web_mode, self.web_engine, self.web_max_uses, self.history is not None
            )
            try:
                response, cost = await self._call(
                    messages, tools, final, request_id, channel_id, ctx.trigger
                )
            except openai.BadRequestError as exc:
                # The server-side web search tool is newer than the Chat Completions docs.
                # If a request is rejected while it is on, retry once with our own
                # web_search tool and keep using that from then on.
                if self.web_mode == "server_tool":
                    logger.warning(
                        "server web search rejected (%s); switching to plugin mode", exc.status_code
                    )
                    self.web_mode = "plugin"
                    continue
                raise
            rounds += 1
            answer.cost_usd += cost
            answer.rounds = rounds
            if not response.choices:
                raise RuntimeError("no choices in response")
            choice = response.choices[0]
            message = choice.message
            if message.tool_calls and not final:
                messages.append(_assistant_turn(message))
                outputs = await asyncio.gather(
                    *(
                        runner.run(call.function.name, call.function.arguments)
                        for call in message.tool_calls
                    )
                )
                for call, output in zip(message.tool_calls, outputs, strict=True):
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                continue
            text = clean_reply(message.content or "")
            if not text and choice.finish_reason == "content_filter":
                raise ContentBlocked("reply blocked by the provider's filter")
            if not text:
                logger.warning(
                    "empty reply (request %s, finish=%s, rounds=%d)",
                    request_id,
                    choice.finish_reason,
                    rounds,
                )
                answer.error = "empty"
                answer.text = FAILURE_REPLIES["empty"]
                return answer
            answer.ok = True
            answer.text = text
            return answer
