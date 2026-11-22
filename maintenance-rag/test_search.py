import os

import numpy as np
import pytest

from rag_pipeline import MaintenanceSearch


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
