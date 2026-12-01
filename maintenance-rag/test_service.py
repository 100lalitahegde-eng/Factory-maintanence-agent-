from uuid import uuid4
from unittest.mock import Mock

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
import pytest

import tools
from agent import build_maintenance_graph
from db_setup import init_db
from evaluate import score
from service import create_app


@pytest.mark.parametrize("decision,status", [(True, "WORK_ORDER_CREATED"), (False, "REJECTED_BY_HUMAN")])
def test_incident_review(tmp_path, monkeypatch, decision, status):
    path = tmp_path / "work.db"
    init_db(path)
    monkeypatch.setattr(tools, "DB_PATH", path)
    monkeypatch.setattr(tools, "ml_predict_failure", Mock(return_value={"likely_failure_type": "OSF"}))
    monkeypatch.setattr(tools, "ask_rag", Mock(return_value={"answer": "Check history.", "sources": ["manual.md"]}))
    llm = FakeListChatModel(responses=["Review the recorded overstrain alarm with the shift lead [manual.md].\nACTION: Review incident history."])
    with TestClient(create_app(build_maintenance_graph(llm))) as client:
        assert client.post("/diagnose", json={"request": "missing id"}).json()["status"] == "INVALID_MACHINE_ID"
        result = client.post("/diagnose", json={"request": "Review CNC-02 alarm"}).json()
        assert result["status"] == "PENDING_REVIEW"
        body = {"incident_id": result["incident_id"], "approved": decision}
        assert client.post("/approve", json={**body, "approved": "false"}).status_code == 422
        assert client.post("/approve", json={**body, "incident_id": str(uuid4())}).status_code == 404
        assert client.post("/approve", json=body).json()["status"] == status
        assert client.post("/approve", json=body).status_code == 409


def test_retrieval_and_citation_are_independent():
    assert score("a.md", ["a.md"], {"sources": [], "answer": "I don't know."}) == (True, False)
    assert score("a.md", ["b.md"], {"sources": ["a.md"], "answer": "Fact [a.md]"}) == (False, True)
