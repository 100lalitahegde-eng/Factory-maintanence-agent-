import os

import numpy as np
import pytest

from rag_pipeline import CITY, FACTORY, MaintenanceSearch, build_collection, search


class TopicEncoder:
    """Produce deterministic topic vectors without downloading model weights."""

    def encode(self, texts, *, normalize_embeddings):
        topics = ("tool wear", "spindle overheating", "coolant pressure drop")
        return np.array([
            [float(topic in text.lower()) for topic in topics] for text in texts
        ])


@pytest.fixture(scope="module")
def index():
    return MaintenanceSearch(encoder=TopicEncoder())


@pytest.mark.parametrize(("query", "expected"), [
    ("excessive tool wear on the mill", "SYN-001"),
    ("spindle overheating during a run", "SYN-002"),
    ("coolant pressure drop while cutting", "SYN-003"),
])
def test_search_returns_matches_with_sources(index, query, expected):
    matches = index.search(query, limit=2)
    assert len(matches) == 2
    assert all(match["document_id"] == expected for match in matches)
    assert all(match["source"].endswith(".md") and match["section"] for match in matches)
    assert matches[0]["distance"] <= matches[1]["distance"]


def test_limit_is_capped(index):
    assert len(index.search("tool wear", limit=100)) == 9


@pytest.mark.parametrize(("query", "limit"), [(" ", 1), ("tool wear", 0)])
def test_invalid_requests(index, query, limit):
    with pytest.raises(ValueError):
        index.search(query, limit)


@pytest.mark.skipif(os.getenv("RUN_EMBEDDING_TEST") != "1", reason="model download opt-in")
def test_paraphrase_with_real_embeddings():
    matches = MaintenanceSearch().search("The coolant jet is weak and supply pressure has fallen.")
    assert any(match["document_id"] == "SYN-003" for match in matches)


@pytest.mark.skipif(os.getenv("RUN_EMBEDDING_TEST") != "1", reason="model download opt-in")
class TestDomainSearch:
    @pytest.fixture(scope="class", autouse=True)
    def indexes(self, tmp_path_factory):
        from sentence_transformers import SentenceTransformer

        from rag_pipeline import MODEL

        directory = tmp_path_factory.mktemp("domain-search")
        encoder = SentenceTransformer(MODEL)
        return [
            build_collection(domain, db_path=directory, encoder=encoder)
            for domain in (FACTORY, CITY)
        ]

    @pytest.mark.parametrize(("domain", "query", "source", "top_k"), [
        (FACTORY, "spindle overheating", "02_spindle_overheating.md", 2),
        (FACTORY, "torque times tool wear limit type L", "05_power_and_overstrain_failures.md", 1),
        (FACTORY, "how to lock out energy before repair", "06_lockout_tagout_safety.md", 1),
        (CITY, "what documents are needed to register an address", "01_citizen_service_faq.md", 1),
        (CITY, "can I put citizen names into an AI prompt", "03_gdpr_and_eu_ai_act.md", 1),
    ])
    def test_expected_source(self, domain, query, source, top_k):
        results = search(query, collection_name=domain, top_k=top_k)
        assert len(results) == top_k
        assert results[0]["metadata"]["source"] == source

    def test_queries_stay_in_selected_domain(self, indexes):
        factory, city = indexes
        assert factory.collection.name != city.collection.name
        for domain, query in ((FACTORY, "citizen registration"), (CITY, "spindle overheating")):
            results = search(query, collection_name=domain, top_k=100)
            assert results
            assert all(
                hit["metadata"]["document_id"].startswith("SYN-CITY-") == (domain == CITY)
                for hit in results
            )


def test_unknown_domain():
    with pytest.raises(ValueError, match="Unknown collection"):
        search("spindle", collection_name="unknown")
