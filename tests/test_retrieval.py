"""
Tests for chunking and Reciprocal Rank Fusion.

These are the two pieces of pure logic in the retrieval path — no network, no
database — and both are places where a subtle bug silently degrades quality
rather than raising an error. That makes them exactly the things worth testing.
"""

from __future__ import annotations

import pytest

from arag.ingest import (
    ParsedDocument,
    build_chunks,
    chunk_text,
    count_tokens,
    split_sections,
)
from arag.retrieval.hybrid import reciprocal_rank_fusion


class TestSectionSplitting:
    def test_splits_on_headings(self) -> None:
        body = "## Fees\nOverdraft is $35.\n\n## Limits\nDaily limit is 3."
        sections = split_sections(body, "Fee Schedule")
        assert len(sections) == 2
        assert sections[0][0] == "Fee Schedule — Fees"
        assert "Overdraft is $35." in sections[0][1]

    def test_keeps_preamble_before_first_heading(self) -> None:
        body = "Intro text here.\n\n## Fees\nOverdraft is $35."
        sections = split_sections(body, "Doc")
        assert sections[0] == ("Doc", "Intro text here.")

    def test_document_without_headings(self) -> None:
        sections = split_sections("Just one blob of text.", "Doc")
        assert sections == [("Doc", "Just one blob of text.")]

    def test_headings_are_qualified_with_title(self) -> None:
        # A heading like "Eligibility" is meaningless out of context; prefixing
        # the document title is what makes the chunk's embedding useful.
        sections = split_sections("## Eligibility\nMust be 18.", "Overdraft Policy")
        assert sections[0][0] == "Overdraft Policy — Eligibility"


class TestChunking:
    def test_short_text_stays_one_chunk(self) -> None:
        chunks = list(chunk_text("A short sentence.", max_tokens=100, overlap_tokens=10))
        assert chunks == ["A short sentence."]

    def test_respects_token_budget(self) -> None:
        text = " ".join(f"Sentence number {i} about overdraft fees." for i in range(80))
        chunks = list(chunk_text(text, max_tokens=50, overlap_tokens=10))
        assert len(chunks) > 1
        # Allow modest overshoot: we snap to sentence boundaries rather than
        # cutting mid-sentence, which is the right tradeoff.
        assert all(count_tokens(c) <= 70 for c in chunks)

    def test_overlap_preserves_boundary_context(self) -> None:
        text = " ".join(f"Fact {i} is important." for i in range(40))
        with_overlap = list(chunk_text(text, max_tokens=40, overlap_tokens=15))
        without = list(chunk_text(text, max_tokens=40, overlap_tokens=0))
        # Overlap duplicates content, so it must produce at least as many chunks.
        assert len(with_overlap) >= len(without)

    def test_oversized_single_sentence_is_split(self) -> None:
        # A giant table row or list with no sentence breaks must not blow the
        # window silently.
        text = "word " * 500
        chunks = list(chunk_text(text, max_tokens=50, overlap_tokens=5))
        assert len(chunks) > 1
        assert all(count_tokens(c) <= 55 for c in chunks)

    def test_empty_input(self) -> None:
        assert list(chunk_text("   ", max_tokens=50, overlap_tokens=5)) == []

    def test_no_content_is_lost(self) -> None:
        text = "Alpha one. Bravo two. Charlie three. Delta four."
        chunks = list(chunk_text(text, max_tokens=8, overlap_tokens=0))
        joined = " ".join(chunks)
        for token in ("Alpha", "Bravo", "Charlie", "Delta"):
            assert token in joined


class TestBuildChunks:
    def _doc(self, body: str) -> ParsedDocument:
        return ParsedDocument(
            doc_id="test",
            title="Test Policy",
            category="fees",
            effective_date="2026-01-01",
            version="1",
            source_path="test.md",
            body=body,
            content_hash="hash",
        )

    def test_indices_are_sequential(self) -> None:
        chunks = build_chunks(self._doc("## A\ntext a\n\n## B\ntext b"))
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_embedded_text_includes_heading(self) -> None:
        chunks = build_chunks(self._doc("## Overdraft Fees\nThe charge is $35."))
        assert "Overdraft Fees" in chunks[0].text_to_embed
        # ...but the stored content stays clean, so citations read naturally.
        assert "Overdraft Fees" not in chunks[0].content


class TestReciprocalRankFusion:
    def test_agreement_beats_a_single_first_place(self) -> None:
        """The defining property of RRF: corroboration is evidence."""
        vector_ranking = [1, 2, 3]
        keyword_ranking = [4, 2, 3]
        fused = dict(reciprocal_rank_fusion([vector_ranking, keyword_ranking]))

        # Document 2 is ranked #2 by both -> 1/62 + 1/62 = 0.03226
        # Document 1 is ranked #1 by one only -> 1/61 = 0.01639
        assert fused[2] > fused[1]
        assert fused[2] > fused[4]

    def test_exact_scores(self) -> None:
        fused = dict(reciprocal_rank_fusion([[10, 20]], k=60))
        assert fused[10] == pytest.approx(1 / 61)
        assert fused[20] == pytest.approx(1 / 62)

    def test_sorted_best_first(self) -> None:
        # Doc 2 is ranked #2 by both retrievers; the others top one list and are
        # absent from the other. Consensus wins.
        fused = reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])
        scores = [score for _, score in fused]
        assert scores == sorted(scores, reverse=True)
        assert fused[0][0] == 2

    def test_consensus_is_a_tendency_not_a_guarantee(self) -> None:
        """
        A subtlety worth knowing. With rankings [1,2,3] and [3,2,1], document 2
        is #2 in both and scores 2/62 = 0.032258, while documents 1 and 3 each
        score 1/61 + 1/63 = 0.032266 and narrowly edge it out.

        RRF is an arithmetic rule, not a voting rule. It *tends* to reward
        agreement, but a document that tops one list can still win. Do not
        over-read a fused score as "both retrievers agreed".
        """
        fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 2, 1]]))
        assert fused[1] == pytest.approx(fused[3])
        assert fused[1] > fused[2]
        assert fused[1] - fused[2] < 1e-4

    def test_document_found_by_only_one_ranker_still_appears(self) -> None:
        # This is the exact-identifier case: keyword search finds PLAT-RW-24,
        # vector search does not. It must not be dropped.
        fused = dict(reciprocal_rank_fusion([[1, 2], [99]]))
        assert 99 in fused
        assert fused[99] == pytest.approx(1 / 61)

    def test_empty_input(self) -> None:
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_k_controls_damping(self) -> None:
        """Small k favours each list's top hit; large k favours consensus."""
        rankings = [[1, 2], [3, 2]]
        small_k = dict(reciprocal_rank_fusion(rankings, k=1))
        large_k = dict(reciprocal_rank_fusion(rankings, k=60))

        # With k=1: doc1 = 1/2 = 0.5, doc2 = 1/3 + 1/3 = 0.667 -> 2 still wins,
        # but by a much smaller relative margin than with k=60.
        assert small_k[2] / small_k[1] < large_k[2] / large_k[1]

    def test_three_rankers(self) -> None:
        """RRF composes: adding a third retriever needs no re-tuning."""
        fused = dict(reciprocal_rank_fusion([[1], [1], [1]]))
        assert fused[1] == pytest.approx(3 / 61)
