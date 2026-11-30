import os
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from rag_chain import ask_rag

SAMPLE_QUESTIONS = [
    ("factory_docs", "What alarm triggers when spindle temperature exceeds 65°C and how do I fix it?", "02_spindle_overheating.md"),
    ("factory_docs", "What is the tool wear times torque limit for Product Type L before Overstrain Failure?", "05_power_and_overstrain_failures.md"),
    ("factory_docs", "What document covers Lockout/Tagout before repairing the CNC mill?", "06_lockout_tagout_safety.md"),
    ("city_docs", "What documents must a citizen bring to register a new address (Anmeldung)?", "01_citizen_service_faq.md"),
    ("city_docs", "How many vendor quotes are required for an IT purchase between €1,000 and €25,000?", "10_it_ai_procurement_process.md"),
]


@pytest.mark.parametrize("score,reply,accepted", [
    (0.2, "Synthetic evidence [sample.md].", True),
    (0.2, "Uncited answer.", False),
    (0.2, "Wrong citation [other.md].", False),
    (0.2, "I don't know.", False),
    (0.9, "Synthetic evidence [sample.md].", False),
])
def test_guardrails(score, reply, accepted):
    with patch("rag_chain.get_vectorstore") as store:
        store.return_value.similarity_search_with_score.return_value = [
            (Document(page_content="Synthetic evidence", metadata={"source":"sample.md"}), score)
        ]
        result = ask_rag("Question?", llm=FakeListChatModel(responses=[reply]))
    assert bool(result["sources"]) == accepted
    assert (result["answer"] != "I don't know.") == accepted


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="Requires runner Ollama")
@pytest.mark.parametrize("collection,question,expected_file", SAMPLE_QUESTIONS)
def test_live_cited_answer(collection, question, expected_file):
    result = ask_rag(question, collection_name=collection)
    assert result["answer"] != "I don't know.", result
    assert expected_file in result["sources"], result
    assert f"[{expected_file}]" in result["answer"]


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="Requires real embeddings")
def test_off_topic():
    result = ask_rag("What is the best recipe for traditional German sourdough pretzel dough?")
    assert result["answer"] == "I don't know."
    assert result["sources"] == []
