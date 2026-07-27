"""
Ingestion: turn a folder of documents into something searchable.

This is step one of every RAG system, and it is where most quality problems are
actually created — long before the model is involved. Three decisions matter:

  1. **Where do you cut the text?** ("chunking")
  2. **What do you embed?**
  3. **How do you avoid redoing it all every run?**

Chunking, explained
-------------------
A language model has a limited context window and, more importantly, gets
*worse* at using context as you stuff more in. So we cannot paste an entire
policy manual into the prompt. We split documents into passages ("chunks") and
retrieve only the few that matter.

Chunk size is a genuine tradeoff:

  Too small (say 50 tokens)
      Each chunk is precisely about one thing, which helps similarity search.
      But the chunk may not contain enough context to actually answer — you
      retrieve "a fee of $35 applies" with no clue which fee.

  Too large (say 2000 tokens)
      Each chunk carries plenty of context, but its embedding becomes an
      average of many topics and matches everything vaguely and nothing well.
      You also waste prompt budget on irrelevant text.

We use ~350 tokens with ~60 tokens of overlap. The overlap exists so a sentence
that straddles a cut point still appears intact in one of the two chunks —
otherwise a fact split across the boundary becomes unretrievable.

We also cut on **markdown headings first**. Authors already grouped related
ideas under headings; respecting that structure beats slicing blindly every N
tokens. And we prepend the heading to the embedded text so a chunk under
"Overdraft Fees" carries that topic in its vector even if the body says only
"this charge is $35 per item".
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tiktoken
import yaml

from arag import db
from arag.azure_clients import embed
from arag.config import DATA_DIR, get_settings
from arag.telemetry import Usage, span

DOCUMENTS_DIR = DATA_DIR / "documents"
STRUCTURED_PATH = DATA_DIR / "structured.json"

# `cl100k_base` is close enough to what current models use for chunk-sizing
# purposes. We only need a stable, roughly-correct token count, not billing
# accuracy.
_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


# ═══════════════════════════════════════════════════════════════════════════
#  Parsing
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    category: str
    effective_date: str | None
    version: str | None
    source_path: str
    body: str
    content_hash: str


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    heading: str | None
    content: str
    token_count: int

    @property
    def text_to_embed(self) -> str:
        """
        What actually gets embedded.

        Prepending the document title and heading is a cheap, high-leverage
        trick: it injects the context the passage assumes but never states.
        """
        prefix = self.heading or ""
        return f"{prefix}\n\n{self.content}".strip() if prefix else self.content


def parse_document(path: Path) -> ParsedDocument:
    """Read a markdown file with YAML front matter."""
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw

    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            meta = yaml.safe_load(parts[1]) or {}
            body = parts[2]

    doc_id = str(meta.get("doc_id") or path.stem)
    effective = meta.get("effective_date")
    return ParsedDocument(
        doc_id=doc_id,
        title=str(meta.get("title") or doc_id),
        category=str(meta.get("category") or "general"),
        effective_date=str(effective) if effective else None,
        version=str(meta.get("version")) if meta.get("version") else None,
        source_path=str(path.relative_to(DATA_DIR.parent.parent.parent))
        if DATA_DIR.parent.parent.parent in path.parents
        else str(path.name),
        body=body.strip(),
        content_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def split_sections(body: str, title: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, text) pairs on heading boundaries."""
    matches = list(_HEADING_RE.finditer(body))
    if not matches:
        return [(title, body)]

    sections: list[tuple[str, str]] = []

    preamble = body[: matches[0].start()].strip()
    if preamble:
        sections.append((title, preamble))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if text:
            # Qualify the heading with the document title so a chunk under a
            # generic heading like "Eligibility" still says *what* it is about.
            sections.append((f"{title} — {heading}", text))

    return sections


def chunk_text(text: str, *, max_tokens: int, overlap_tokens: int) -> Iterable[str]:
    """
    Sliding window over tokens, snapped to sentence boundaries where possible.

    Cutting mid-sentence produces chunks that begin with a fragment, which both
    embeds poorly and reads badly when shown to a user as a citation.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n\n", "\n\n\x00"))
    sentences = [s.replace("\x00", "") for s in sentences if s.strip()]

    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)

        # A single sentence longer than the budget (a big table or list) is
        # split hard — rare, but it must not silently blow the window.
        if sentence_tokens > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current, current_tokens = [], 0
            token_ids = _ENCODER.encode(sentence)
            for start in range(0, len(token_ids), max_tokens):
                chunks.append(_ENCODER.decode(token_ids[start : start + max_tokens]))
            continue

        if current_tokens + sentence_tokens > max_tokens and current:
            chunks.append(" ".join(current))
            # Carry the tail of the finished chunk into the next one.
            carry: list[str] = []
            carry_tokens = 0
            for prev in reversed(current):
                prev_tokens = count_tokens(prev)
                if carry_tokens + prev_tokens > overlap_tokens:
                    break
                carry.insert(0, prev)
                carry_tokens += prev_tokens
            current, current_tokens = carry, carry_tokens

        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def build_chunks(doc: ParsedDocument) -> list[Chunk]:
    settings = get_settings()
    chunks: list[Chunk] = []
    index = 0

    for heading, text in split_sections(doc.body, doc.title):
        for piece in chunk_text(
            text,
            max_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        ):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_index=index,
                    heading=heading,
                    content=piece,
                    token_count=count_tokens(piece),
                )
            )
            index += 1

    return chunks


# ═══════════════════════════════════════════════════════════════════════════
#  Loading into Postgres
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class IngestReport:
    documents_processed: int = 0
    documents_skipped: int = 0
    chunks_written: int = 0
    products: int = 0
    rates: int = 0
    fees: int = 0
    transactions: int = 0
    usage: Usage = field(default_factory=Usage)
    messages: list[str] = field(default_factory=list)


def ingest_documents(force: bool = False, usage: Usage | None = None) -> IngestReport:
    """Chunk, embed and store every markdown document.

    Idempotent: a document whose content hash is unchanged is skipped entirely,
    so re-running costs nothing. Pass `force=True` to rebuild anyway (for
    example after changing the chunk size).
    """
    report = IngestReport(usage=usage or Usage())

    if not DOCUMENTS_DIR.exists():
        report.messages.append(f"No documents directory at {DOCUMENTS_DIR}")
        return report

    existing = {
        row["doc_id"]: row["content_hash"]
        for row in db.query("SELECT doc_id, content_hash FROM documents")
    }

    for path in sorted(DOCUMENTS_DIR.glob("*.md")):
        doc = parse_document(path)

        if not force and existing.get(doc.doc_id) == doc.content_hash:
            report.documents_skipped += 1
            continue

        with span("ingest.document", **{"arag.doc_id": doc.doc_id}):
            chunks = build_chunks(doc)
            vectors = embed([c.text_to_embed for c in chunks], usage=report.usage)

            with db.connection() as conn, conn.transaction():
                # Replacing a document deletes its chunks by cascade, so we can
                # never end up serving a mixture of old and new passages.
                conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc.doc_id,))
                conn.execute(
                    """
                    INSERT INTO documents
                        (doc_id, title, category, effective_date, version,
                         source_path, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.category,
                        doc.effective_date,
                        doc.version,
                        doc.source_path,
                        doc.content_hash,
                    ),
                )
                for chunk, vector in zip(chunks, vectors, strict=True):
                    conn.execute(
                        """
                        INSERT INTO chunks
                            (doc_id, chunk_index, heading, content, token_count, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            chunk.doc_id,
                            chunk.chunk_index,
                            chunk.heading,
                            chunk.content,
                            chunk.token_count,
                            vector,
                        ),
                    )

        report.documents_processed += 1
        report.chunks_written += len(chunks)

    return report


def ingest_structured(report: IngestReport | None = None) -> IngestReport:
    """Load the relational seed data (products, rates, fees, transactions).

    Note there is no embedding here at all. Structured data belongs in tables
    and is queried with SQL — that is the second big lesson of this repo.
    """
    report = report or IngestReport()

    if not STRUCTURED_PATH.exists():
        report.messages.append(f"No structured data at {STRUCTURED_PATH}")
        return report

    data = json.loads(STRUCTURED_PATH.read_text(encoding="utf-8"))

    with db.connection() as conn, conn.transaction():
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM fees")
        conn.execute("DELETE FROM rates")
        conn.execute("DELETE FROM products")

        for p in data.get("products", []):
            conn.execute(
                """
                INSERT INTO products (product_code, name, category, description,
                                      annual_fee, min_opening_deposit, min_balance,
                                      term_months, is_active)
                VALUES (%(product_code)s, %(name)s, %(category)s, %(description)s,
                        %(annual_fee)s, %(min_opening_deposit)s, %(min_balance)s,
                        %(term_months)s, %(is_active)s)
                """,
                {
                    **{
                        "description": None,
                        "annual_fee": None,
                        "min_opening_deposit": None,
                        "min_balance": None,
                        "term_months": None,
                        "is_active": True,
                    },
                    **p,
                },
            )
            report.products += 1

        for r in data.get("rates", []):
            conn.execute(
                """
                INSERT INTO rates (product_code, term_months, apr, rate_type,
                                   effective_date, credit_tier)
                VALUES (%(product_code)s, %(term_months)s, %(apr)s, %(rate_type)s,
                        %(effective_date)s, %(credit_tier)s)
                ON CONFLICT DO NOTHING
                """,
                {**{"term_months": None, "credit_tier": None}, **r},
            )
            report.rates += 1

        for f in data.get("fees", []):
            conn.execute(
                """
                INSERT INTO fees (product_code, fee_type, amount, unit, waiver_condition)
                VALUES (%(product_code)s, %(fee_type)s, %(amount)s, %(unit)s,
                        %(waiver_condition)s)
                ON CONFLICT DO NOTHING
                """,
                {**{"waiver_condition": None, "product_code": None}, **f},
            )
            report.fees += 1

        for t in data.get("transactions", []):
            conn.execute(
                """
                INSERT INTO transactions (transaction_id, customer_id, account_id,
                                          posted_date, description, category,
                                          amount, balance_after)
                VALUES (%(transaction_id)s, %(customer_id)s, %(account_id)s,
                        %(posted_date)s, %(description)s, %(category)s,
                        %(amount)s, %(balance_after)s)
                """,
                {**{"balance_after": None}, **t},
            )
            report.transactions += 1

    return report


def ingest_all(force: bool = False) -> IngestReport:
    report = ingest_documents(force=force)
    return ingest_structured(report)
