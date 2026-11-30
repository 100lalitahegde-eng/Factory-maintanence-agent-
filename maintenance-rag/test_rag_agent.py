import os
from unittest.mock import patch

import pytest

from rag_agent import ask_assistant
from rag_pipeline import build_collection


def hit(distance=0.2):
    return {
        "text": "Synthetic source excerpt.",
        "distance": distance,
        "metadata": {
            "document_id": "SYN-FAC-011",
            "source": "11_lubrication_guide.md",
            "section": "Approved Lubricants & Capacities",
        },
    }


def test_citation_and_relevance_filter():
    with patch("rag_agent.search", return_value=[hit(), hit(0.9)]) as retrieve:
        result = ask_assistant("lubrication", "factory_docs")
    retrieve.assert_called_once_with("lubrication", collection_name="factory_docs", top_k=2)
    assert result["status"] == "ANSWERED"
    assert len(result["citations"]) == 1
    assert result["citations"][0] == "[SYN-FAC-011 | 11_lubrication_guide.md § Approved Lubricants & Capacities]"
    assert result["citations"][0] in result["answer"]


@pytest.mark.parametrize("hits", [[], [hit(0.9)]])
def test_refuses_insufficient_matches(hits):
    with patch("rag_agent.search", return_value=hits):
        result = ask_assistant("unrelated", "factory_docs")
    assert result["status"] == "REFUSED"
    assert result["citations"] == []


def test_rejects_unknown_llm_citation():
    with patch("rag_agent.search", return_value=[hit()]):
        result = ask_assistant(
            "lubrication", "factory_docs",
            llm_fn=lambda prompt: "Claim [SYN-999 | unknown.md § Unknown]",
        )
    assert result["status"] == "REFUSED"


@pytest.mark.skipif(os.getenv("RUN_EMBEDDING_TEST") != "1", reason="model download opt-in")
class TestLiveAgent:
    @pytest.fixture(scope="class", autouse=True)
    def indexes(self, tmp_path_factory):
        from sentence_transformers import SentenceTransformer
        from rag_pipeline import MODEL

        encoder = SentenceTransformer(MODEL)
        directory = tmp_path_factory.mktemp("agent-search")
        for domain in ("factory_docs", "city_docs"):
            build_collection(domain, db_path=directory, encoder=encoder)

    @pytest.mark.parametrize(("query", "domain", "document_id"), [
        ("What oil specification is used for ballscrews?", "factory_docs", "SYN-FAC-011"),
        ("What vibration reading triggers ALM-104?", "factory_docs", "SYN-FAC-009"),
        ("How many days does the building permit review take?", "city_docs", "SYN-CITY-006"),
        ("What license is used for the city open data portal?", "city_docs", "SYN-CITY-007"),
        ("How many vendor quotes are needed for a €10,000 software purchase?", "city_docs", "SYN-CITY-010"),
        ("What does Rechtsbehelfsbelehrung or Bescheid mean?", "city_docs", "SYN-CITY-012"),
    ])
    def test_cited_answers(self, query, domain, document_id):
        result = ask_assistant(query, domain)
        assert result["status"] == "ANSWERED"
        assert any(citation.startswith(f"[{document_id} |") for citation in result["citations"])

    def test_refuses_out_of_scope(self):
        result = ask_assistant("How do I bake sourdough bread?", "factory_docs")
        assert result["status"] == "REFUSED"
        assert result["citations"] == []
