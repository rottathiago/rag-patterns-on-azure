"""Shared types for every retrieval strategy.

Each strategy — vector, full-text, hybrid, or an agent's tool — returns the same
`SearchResult` shape. That uniformity is what lets us swap strategies and
compare them fairly: nothing downstream knows or cares how a passage was found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchResult:
    """One retrieved passage plus enough provenance to cite it."""

    chunk_id: int
    doc_id: str
    heading: str | None
    content: str
    score: float
    #: Where the score came from — "cosine", "ts_rank", "rrf". Scores from
    #: different strategies are NOT comparable, so we label them rather than
    #: pretending a 0.82 cosine means the same as a 0.82 rank fusion score.
    score_kind: str = "cosine"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        return f"{self.doc_id}#{self.chunk_id}"

    def render(self, index: int) -> str:
        """Format for inclusion in a prompt, with a stable citation marker."""
        title = self.metadata.get("title") or self.doc_id
        head = f" — {self.heading}" if self.heading else ""
        return f"[S{index}] ({title}{head})\n{self.content}"


def dedupe(results: list[SearchResult]) -> list[SearchResult]:
    """Keep the first occurrence of each chunk, preserving order.

    Needed whenever we run several queries and merge the hits — otherwise the
    same passage occupies three of your five context slots.
    """
    seen: set[int] = set()
    out: list[SearchResult] = []
    for result in results:
        if result.chunk_id in seen:
            continue
        seen.add(result.chunk_id)
        out.append(result)
    return out


def format_context(results: list[SearchResult]) -> str:
    """Render results as the numbered source block the answer prompt expects."""
    return "\n\n".join(r.render(i + 1) for i, r in enumerate(results))
