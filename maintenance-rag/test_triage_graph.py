import sqlite3

import pytest
from langgraph.types import Command
import tools
from db_setup import init_db
from triage_graph import build_graph


@pytest.mark.parametrize("sources,decision,status,count", [
    (["sensor.md"], True, "recorded", 1),
    (["sensor.md"], False, "rejected", 0),
    (["sensor.md"], "yes", "rejected", 0),
    ([], True, "insufficient_evidence", 0),
])
def test_review_controls_write(tmp_path, monkeypatch, sources, decision, status, count):
    path = tmp_path / "test.sqlite3"
    init_db(path)
    monkeypatch.setattr(tools, "DB_PATH", path)
    monkeypatch.setattr(tools, "ml_predict_failure", lambda reading: {"probability": 0.4})
    monkeypatch.setattr(tools, "ask_rag", lambda *a, **kw: {"sources": sources, "answer": "draft"})
    graph = build_graph()
    config = {"configurable": {"thread_id": "incident-1"}}
    result = graph.invoke({"machine_id": "CNC-02", "symptom": "temperature alarm"}, config)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM work_orders").fetchone()[0] == 0
        if sources:
            draft = result["__interrupt__"][0].value
            assert draft["evidence"]["sources"] == sources
            assert draft["prediction"]["probability"] == 0.4
            result = graph.invoke(Command(resume=decision), config)
        assert result["status"] == status
        assert db.execute("SELECT count(*) FROM work_orders").fetchone()[0] == count
