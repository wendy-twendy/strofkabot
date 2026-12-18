"""Measure how well history search finds the right conversation. Run on the server.

    python -m strofkabot.rag.evaluate build [--n 150]   # write test questions (~$0.25)
    python -m strofkabot.rag.evaluate run [--rerank]     # score search methods

`build` picks random past conversations and asks a model to write the question a
member might later ask about each one (plus a second phrasing and the people it
is about). That conversation is then the right answer for the question.
`run` searches with every method and reports how often the right conversation is
in the top 1/5/8/20 results, the mean reciprocal rank and the search time.

Questions and results stay in data/search_eval/ on the server. Nothing printed
contains message text: only counts, ranks and timings.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

from strofkabot.config import (
    NICKNAMES_FILE,
    OPENROUTER_BASE_URL,
    RAG_VECTOR_STORE_DIR,
)
from strofkabot.rag.search import (
    HistorySearch,
    SearchFilters,
    _has_index_on,
    focus_snippet,
)
from strofkabot.utils.nickname_loader import load_nicknames

EVAL_DIR = RAG_VECTOR_STORE_DIR.parent / "search_eval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
VECTORS = EVAL_DIR / "vectors.jsonl"
DEFAULT_MODEL = "google/gemini-3.8-flash"
TOP_K = 20

QUESTION_PROMPT = """Below is a conversation from the Discord server of a group of Albanian friends.

Write the question a member might ask the server's bot months later whose answer is in this conversation. Rules:
- Write it like a real chat message, in the same language mix as the conversation.
- Refer to people by the names used in the conversation.
- Don't copy a whole sentence from it; ask the way someone who half-remembers would.
- Make it specific enough that this conversation is clearly the best answer.

Also give "alt": the same question phrased differently, in English if the first is Albanian and in Albanian if it is English. List in "people" the members the question is about (names as they appear in the conversation; may be empty). Set "kind" to one of: who_said, what_happened, opinion, when, other.

Reply with JSON only: {"question": "...", "alt": "...", "people": ["..."], "kind": "..."}

<conversation>
{document}
</conversation>"""

RERANK_PROMPT = """A member asked: "{question}"

Below are numbered excerpts of past conversations from the server. List the numbers of the 8 excerpts most likely to contain the answer, best first.

{excerpts}

Reply with JSON only: {{"best": [numbers]}}"""


def _client() -> AsyncOpenAI:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    return AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=key, timeout=90, max_retries=2)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _open_table():
    import lancedb

    from strofkabot.rag.search import TABLE_NAME

    return lancedb.connect(str(RAG_VECTOR_STORE_DIR)).open_table(TABLE_NAME)


def _members():
    from strofkabot.assistant.members import MemberDirectory

    return MemberDirectory.from_guild(None, load_nicknames(NICKNAMES_FILE))


def _json_reply(response) -> dict:
    """Parse a JSON reply, tolerating a ```json fence around it."""
    text = (response.choices[0].message.content or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    value = json.loads(text or "{}")
    return value if isinstance(value, dict) else {}


def _cost(usage) -> float:
    if usage is None:
        return 0.0
    extra = getattr(usage, "model_extra", None) or {}
    return float(getattr(usage, "cost", None) or extra.get("cost") or 0.0)


# ---- build ------------------------------------------------------------------


async def build(n: int, model: str, seed: int, concurrency: int, max_cost: float) -> int:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    done = _read_jsonl(QUESTIONS)
    have = {row["chunk_id"] for row in done}
    if len(have) >= n:
        print(f"already have {len(have)} questions")
        return 0

    table = _open_table()
    ids = [r["id"] for r in table.search().select(["id"]).limit(table.count_rows()).to_list()]
    rng = random.Random(seed)
    rng.shuffle(ids)
    candidates = [i for i in ids if i not in have]

    client = _client()
    members = _members()
    sem = asyncio.Semaphore(concurrency)
    total_cost = 0.0
    failures = 0
    made = len(have)

    async def one(chunk_id: str) -> dict | None:
        nonlocal total_cost, failures
        safe_id = chunk_id.replace("'", "''")
        rows = (
            table.search()
            .where(f"id = '{safe_id}'")
            .select(["id", "document", "participant_ids", "channel_id", "start_time"])
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        row = rows[0]
        doc = row["document"]
        body_lines = [ln for ln in doc.split("\n") if ln and not ln.startswith("[")]
        if not (300 <= len(doc) <= 6000) or len(body_lines) < 3:
            return None
        async with sem:
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": QUESTION_PROMPT.replace("{document}", doc)}
                    ],
                    response_format={"type": "json_object"},
                    max_tokens=2000,  # includes the model's thinking
                    extra_body={"reasoning": {"effort": "low"}},
                )
                total_cost += _cost(response.usage)
                data = _json_reply(response)
            except Exception as exc:
                failures += 1
                print(f"  question for chunk failed: {type(exc).__name__}")
                return None
        question = str(data.get("question") or "").strip()
        if not question:
            return None
        participants = {int(p) for p in str(row["participant_ids"] or "").split(",") if p.strip()}
        people_ids = sorted(
            {pid for name in data.get("people") or [] for pid in members.resolve(str(name))}
            & participants
        )
        return {
            "chunk_id": chunk_id,
            "question": question,
            "alt": str(data.get("alt") or "").strip(),
            "kind": str(data.get("kind") or "other"),
            "people_ids": people_ids,
            "channel_id": row["channel_id"],
            "start_time": row["start_time"],
        }

    started = time.monotonic()
    position = 0
    while made < n and position < len(candidates) and total_cost < max_cost:
        batch = candidates[position : position + concurrency * 2]
        position += len(batch)
        for result in await asyncio.gather(*(one(cid) for cid in batch)):
            if result and made < n:
                _append_jsonl(QUESTIONS, result)
                made += 1
        print(f"  {made}/{n} questions, ${total_cost:.3f} so far")
    if total_cost >= max_cost:
        print(f"stopped at the ${max_cost:.2f} spending cap; run again to continue")
    print(
        f"built {made} questions in {time.monotonic() - started:.0f}s, "
        f"{failures} failed calls, cost ${total_cost:.3f} -> {QUESTIONS}"
    )
    return 0


# ---- run --------------------------------------------------------------------


async def _vectors(questions: list[dict]) -> dict[str, dict]:
    from strofkabot.rag.embeddings import OpenRouterEmbeddingClient

    cached = {row["chunk_id"]: row for row in _read_jsonl(VECTORS)}
    missing = [q for q in questions if q["chunk_id"] not in cached]
    if missing:
        embedder = OpenRouterEmbeddingClient()
        for i in range(0, len(missing), 50):
            batch = missing[i : i + 50]
            texts = [q["question"] for q in batch] + [q["alt"] or q["question"] for q in batch]
            vectors = await embedder.embed_queries(texts)
            for j, q in enumerate(batch):
                row = {"chunk_id": q["chunk_id"], "q": vectors[j], "alt": vectors[len(batch) + j]}
                cached[q["chunk_id"]] = row
                _append_jsonl(VECTORS, row)
        print(f"embedded {len(missing)} questions")
    return cached


def _rank(hits, gold: str) -> int | None:
    for i, hit in enumerate(hits, 1):
        if hit.chunk_id == gold:
            return i
    return None


def _summary(ranks: list[int | None], seconds: list[float]) -> dict:
    n = len(ranks)

    def recall(k):
        return sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0

    ordered = sorted(seconds)
    return {
        "n": n,
        "r@1": recall(1),
        "r@5": recall(5),
        "r@8": recall(8),
        "r@20": recall(20),
        "mrr": sum(1 / r for r in ranks if r) / n if n else 0.0,
        "p50_ms": 1000 * statistics.median(ordered) if ordered else 0.0,
        "p95_ms": 1000 * ordered[int(0.95 * (len(ordered) - 1))] if ordered else 0.0,
    }


async def _rerank(client, model, question, hits) -> tuple[list, float]:
    excerpts = "\n\n".join(
        f"[{i}] {focus_snippet(h.document, [question], max_chars=700)}" for i, h in enumerate(hits)
    )
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": RERANK_PROMPT.format(question=question, excerpts=excerpts),
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=1500,
        extra_body={"reasoning": {"effort": "low"}},
    )
    data = _json_reply(response)
    order = [i for i in data.get("best", []) if isinstance(i, int) and 0 <= i < len(hits)]
    seen = set(order)
    order += [i for i in range(len(hits)) if i not in seen]
    return [hits[i] for i in order], _cost(response.usage)


async def run(rerank: bool, model: str, limit: int | None) -> int:
    questions = _read_jsonl(QUESTIONS)[:limit]
    if not questions:
        print("no questions yet: run `build` first")
        return 1
    vectors = await _vectors(questions)
    search = HistorySearch(RAG_VECTOR_STORE_DIR, embedder=None)
    table = search._open()
    has_index = _has_index_on(table, "vector")

    # "exact" compares the question with every conversation (slow, the reference);
    # otherwise the vector index is used, as the bot does once the index exists.
    methods: dict[str, dict] = {
        "vector exact": {"mode": "vector", "two": False, "exact": True},
        "text": {"mode": "text", "two": False, "exact": True},
        "hybrid": {"mode": "hybrid", "two": False, "exact": True},
        "hybrid, 2 phrasings": {"mode": "hybrid", "two": True, "exact": True},
    }
    if has_index:
        methods["vector index"] = {"mode": "vector", "two": False, "exact": False}
        methods["hybrid + index, 2 phrasings"] = {"mode": "hybrid", "two": True, "exact": False}
    with_people = [q for q in questions if q["people_ids"]]

    results: dict[str, dict] = {}
    per_question: dict[str, dict[str, int | None]] = {q["chunk_id"]: {} for q in questions}

    def measure(name, spec, subset, people=False):
        ranks, secs = [], []
        for q in subset:
            v = vectors[q["chunk_id"]]
            queries = [q["question"]] + ([q["alt"]] if spec["two"] and q["alt"] else [])
            vecs = [v["q"]] + ([v["alt"]] if spec["two"] and q["alt"] else [])
            filters = SearchFilters(people=q["people_ids"]) if people else None
            t0 = time.monotonic()
            hits = search.search_with_vectors(
                queries,
                vecs,
                filters=filters,
                k=TOP_K,
                mode=spec["mode"],
                expand=False,
                exact_vectors=spec["exact"],
            )
            secs.append(time.monotonic() - t0)
            rank = _rank(hits, q["chunk_id"])
            ranks.append(rank)
            per_question[q["chunk_id"]][name] = rank
        results[name] = _summary(ranks, secs)
        print(f"  {name}: done")

    print(
        f"{len(questions)} questions ({len(with_people)} about specific people); vector index: {has_index}"
    )
    for name, spec in methods.items():
        measure(name, spec, questions)
    if with_people:
        base = {"mode": "hybrid", "two": True, "exact": True}
        measure("people subset: hybrid, 2 phrasings", base, with_people)
        measure("people subset: + people filter", base, with_people, people=True)

    rerank_cost = 0.0
    if rerank:
        client = _client()
        ranks, secs = [], []
        for q in questions:
            v = vectors[q["chunk_id"]]
            hits = search.search_with_vectors(
                [q["question"], q["alt"] or q["question"]],
                [v["q"], v["alt"]],
                k=TOP_K,
                mode="hybrid",
                expand=False,
                exact_vectors=True,
            )
            t0 = time.monotonic()
            try:
                hits, cost = await _rerank(client, model, q["question"], hits)
                rerank_cost += cost
            except Exception as exc:
                print(f"  rerank failed: {type(exc).__name__}")
            secs.append(time.monotonic() - t0)
            rank = _rank(hits, q["chunk_id"])
            ranks.append(rank)
            per_question[q["chunk_id"]]["rerank"] = rank
        results["hybrid, 2 phrasings + rerank"] = _summary(ranks, secs)

    print()
    print(
        f"{'method':38} {'n':>4} {'top1':>6} {'top5':>6} {'top8':>6} {'top20':>6} {'MRR':>6} {'p50 ms':>7} {'p95 ms':>7}"
    )
    for name, s in results.items():
        print(
            f"{name:38} {s['n']:>4} {s['r@1']:>6.1%} {s['r@5']:>6.1%} {s['r@8']:>6.1%} "
            f"{s['r@20']:>6.1%} {s['mrr']:>6.3f} {s['p50_ms']:>7.0f} {s['p95_ms']:>7.0f}"
        )
    if rerank:
        print(f"rerank cost: ${rerank_cost:.3f}")
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M")
    out = EVAL_DIR / f"results-{stamp}.json"
    out.write_text(json.dumps({"summary": results, "ranks": per_question}, indent=1))
    print(f"saved {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write test questions from random conversations")
    b.add_argument("--n", type=int, default=150)
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--concurrency", type=int, default=6)
    b.add_argument(
        "--max-cost", type=float, default=0.75, help="stop when spend reaches this (USD)"
    )
    r = sub.add_parser("run", help="score the search methods")
    r.add_argument("--rerank", action="store_true", help="also try a model reranking the top 20")
    r.add_argument("--model", default=DEFAULT_MODEL, help="model for --rerank")
    r.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "build":
        return asyncio.run(build(args.n, args.model, args.seed, args.concurrency, args.max_cost))
    return asyncio.run(run(args.rerank, args.model, args.limit))


if __name__ == "__main__":
    sys.exit(main())
