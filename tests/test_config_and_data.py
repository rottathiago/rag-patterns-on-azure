"""
Tests for configuration, cost accounting and the corpus data.

The corpus tests are unusual but valuable: this repository's teaching value
depends entirely on the data being engineered correctly. If someone edits a fee
in the markdown but not in `structured.json`, the agent and the documents
disagree, `Q1` starts failing intermittently, and the lesson breaks. These tests
are how that stays true.
"""

from __future__ import annotations

import json

import pytest

from arag.config import ConfigError, Settings, get_settings, reset_settings_cache
from arag.telemetry import Usage


class TestSettings:
    def test_endpoint_trailing_slash_is_stripped(self, monkeypatch) -> None:
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://x.services.ai.azure.com/")
        reset_settings_cache()
        assert get_settings().azure_openai_endpoint == "https://x.services.ai.azure.com"

    def test_v1_base_url(self) -> None:
        assert get_settings().openai_base_url.endswith("/openai/v1/")

    def test_entra_is_the_default(self) -> None:
        assert get_settings().use_entra_for_openai

    def test_api_key_disables_entra(self, monkeypatch) -> None:
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "sk-test")
        reset_settings_cache()
        assert not get_settings().use_entra_for_openai

    def test_azure_without_password_means_passwordless(self, monkeypatch) -> None:
        monkeypatch.setenv("PG_TARGET", "azure")
        monkeypatch.setenv("PG_PASSWORD", "")
        reset_settings_cache()
        assert get_settings().use_entra_for_postgres

    def test_azure_with_password_does_not_use_entra(self, monkeypatch) -> None:
        monkeypatch.setenv("PG_TARGET", "azure")
        monkeypatch.setenv("PG_PASSWORD", "secret")
        reset_settings_cache()
        assert not get_settings().use_entra_for_postgres

    def test_conninfo_omits_empty_password(self, monkeypatch) -> None:
        monkeypatch.setenv("PG_PASSWORD", "")
        reset_settings_cache()
        assert "password=" not in get_settings().pg_conninfo()

    def test_conninfo_accepts_a_token(self) -> None:
        assert "password=tok" in get_settings().pg_conninfo(password="tok")


class TestValidationMessages:
    """A bad config must produce guidance, not a traceback 200 lines away."""

    def test_missing_endpoint_explains_the_fix(self) -> None:
        settings = Settings(AZURE_OPENAI_ENDPOINT="")  # type: ignore[call-arg]
        with pytest.raises(ConfigError) as excinfo:
            settings.require_openai()
        assert "az login" in str(excinfo.value)
        assert "docs/05-azure-setup.md" in str(excinfo.value)

    def test_placeholder_endpoint_is_rejected(self) -> None:
        settings = Settings(  # type: ignore[call-arg]
            AZURE_OPENAI_ENDPOINT="https://YOUR-RESOURCE.services.ai.azure.com"
        )
        with pytest.raises(ConfigError, match="placeholder"):
            settings.require_openai()


class TestUsageAccounting:
    def test_addition(self) -> None:
        total = Usage(input_tokens=10, output_tokens=5, llm_calls=1) + Usage(
            input_tokens=20, output_tokens=8, llm_calls=1
        )
        assert total.input_tokens == 30
        assert total.llm_calls == 2

    def test_absorbs_an_openai_usage_object(self) -> None:
        class RawUsage:
            prompt_tokens = 100
            completion_tokens = 40
            prompt_tokens_details = type("D", (), {"cached_tokens": 25})()
            completion_tokens_details = type("D", (), {"reasoning_tokens": 12})()

        usage = Usage()
        usage.add_chat(RawUsage())
        assert (usage.input_tokens, usage.output_tokens) == (100, 40)
        assert usage.cached_input_tokens == 25
        assert usage.reasoning_tokens == 12

    def test_tolerates_a_missing_usage_block(self) -> None:
        usage = Usage()
        usage.add_chat(None)
        assert usage.llm_calls == 1
        assert usage.input_tokens == 0

    def test_cost_uses_configured_rates(self, monkeypatch) -> None:
        monkeypatch.setenv("COST_PER_1M_INPUT_TOKENS", "1.0")
        monkeypatch.setenv("COST_PER_1M_OUTPUT_TOKENS", "2.0")
        monkeypatch.setenv("COST_PER_1M_EMBEDDING_TOKENS", "0.0")
        reset_settings_cache()

        usage = Usage(input_tokens=1_000_000, output_tokens=500_000)
        assert usage.estimated_cost_usd() == pytest.approx(2.0)

    def test_summary_is_human_readable(self) -> None:
        summary = Usage(input_tokens=1234, output_tokens=56, llm_calls=2).summary()
        assert "2 LLM call(s)" in summary
        assert "1,234" in summary
        assert "$" in summary


class TestEmbeddingCache:
    def test_disabled_cache_is_a_no_op(self) -> None:
        from arag.cache import EmbeddingCache

        cache = EmbeddingCache(enabled=False)
        cache.set("hello", [0.1, 0.2])
        assert cache.get("hello") is None

    def test_roundtrip(self, tmp_path, monkeypatch) -> None:
        import arag.cache as cache_module

        monkeypatch.setattr(cache_module, "CACHE_DIR", tmp_path)
        cache = cache_module.EmbeddingCache(enabled=True)
        cache.set("hello", [0.1, 0.2, 0.3])
        assert cache.get("hello") == [0.1, 0.2, 0.3]

    def test_changing_model_invalidates_automatically(self, tmp_path, monkeypatch) -> None:
        """
        The cache key includes the model and dimensions. Serving a vector
        embedded by a different model would silently corrupt every search, and
        it is the kind of bug that takes days to find.
        """
        import arag.cache as cache_module

        monkeypatch.setattr(cache_module, "CACHE_DIR", tmp_path)

        first = cache_module.EmbeddingCache(enabled=True)
        first.set("hello", [0.1])

        monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "a-different-model")
        reset_settings_cache()
        second = cache_module.EmbeddingCache(enabled=True)
        assert second.get("hello") is None


class TestCorpusIntegrity:
    """The teaching corpus must stay internally consistent."""

    @pytest.fixture(scope="class")
    @staticmethod
    def data() -> dict:
        from arag.config import DATA_DIR

        return json.loads((DATA_DIR / "structured.json").read_text())

    def test_every_rate_references_a_real_product(self, data: dict) -> None:
        codes = {p["product_code"] for p in data["products"]}
        for rate in data["rates"]:
            assert rate["product_code"] in codes

    def test_every_fee_references_a_real_product(self, data: dict) -> None:
        codes = {p["product_code"] for p in data["products"]}
        for fee in data["fees"]:
            assert fee["product_code"] is None or fee["product_code"] in codes

    def test_transaction_balances_are_arithmetically_consistent(self, data: dict) -> None:
        rows = sorted(data["transactions"], key=lambda t: (t["posted_date"], t["transaction_id"]))
        previous = None
        for row in rows:
            if previous is not None and row["balance_after"] is not None:
                expected = previous + row["amount"]
                assert row["balance_after"] == pytest.approx(expected, abs=0.01), (
                    f"balance breaks at {row['transaction_id']}"
                )
            previous = row["balance_after"]

    def test_q1_overdraft_fee_is_35(self, data: dict) -> None:
        overdraft = [f for f in data["fees"] if f["fee_type"] == "overdraft"]
        assert overdraft
        assert all(float(f["amount"]) == 35.00 for f in overdraft)

    def test_q4_yield_curve_is_inverted(self, data: dict) -> None:
        """The 12-month CD must pay MORE than the 60-month, or Q4 loses its point."""
        current = [r for r in data["rates"] if r["effective_date"] == "2026-04-01"]
        cd12 = next(r for r in current if r["product_code"] == "CD-12")
        cd60 = next(r for r in current if r["product_code"] == "CD-60")
        assert float(cd12["apr"]) > float(cd60["apr"])

    def test_q5_has_exactly_three_june_overdraft_fees(self, data: dict) -> None:
        june = [
            t
            for t in data["transactions"]
            if t["posted_date"].startswith("2026-06")
            and t["description"].upper() == "OVERDRAFT FEE"
        ]
        assert len(june) == 3
        assert sum(t["amount"] for t in june) == pytest.approx(-105.00)

    def test_q6_corpus_contains_no_crypto(self) -> None:
        """Q6 tests abstention. Any crypto content anywhere breaks it."""
        from arag.config import DATA_DIR

        for path in (DATA_DIR / "documents").glob("*.md"):
            text = path.read_text().lower()
            for term in ("cryptocurrency", "crypto ", "bitcoin", "digital asset"):
                assert term not in text, f"{path.name} mentions {term!r}"

    def test_q3_product_code_appears_verbatim_in_prose(self) -> None:
        """Hybrid search can only win on Q3 if the code is lexically present."""
        from arag.config import DATA_DIR

        cards = (DATA_DIR / "documents" / "credit-cards.md").read_text()
        assert "PLAT-RW-24" in cards

    def test_q2_vocabulary_gap_exists(self) -> None:
        """The payments doc must use jargon and avoid the everyday phrasing."""
        from arag.config import DATA_DIR

        text = (DATA_DIR / "documents" / "payments-and-transfers.md").read_text().lower()
        assert "outbound remittance" in text
        for everyday in ("send money abroad", "send money overseas", "international transfer"):
            assert everyday not in text, f"the vocabulary gap is broken by {everyday!r}"

    def test_documents_have_front_matter(self) -> None:
        from arag.config import DATA_DIR
        from arag.ingest import parse_document

        paths = list((DATA_DIR / "documents").glob("*.md"))
        assert len(paths) == 8
        for path in paths:
            doc = parse_document(path)
            assert doc.doc_id and doc.title and doc.category
            assert doc.body.strip()


class TestSchema:
    def test_embedding_dimension_is_substituted(self, monkeypatch) -> None:
        monkeypatch.setenv("EMBEDDING_DIMENSIONS", "3072")
        reset_settings_cache()
        from arag.db import render_schema

        sql = render_schema()
        assert "vector(3072)" in sql
        assert "{{EMBEDDING_DIMENSIONS}}" not in sql

    def test_schema_creates_the_extension_and_index(self) -> None:
        from arag.db import render_schema

        sql = render_schema()
        assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
        assert "USING GIN (content_tsv)" in sql
