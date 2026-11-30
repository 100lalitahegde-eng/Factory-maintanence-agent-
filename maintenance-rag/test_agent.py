import sqlite3
from unittest.mock import Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

import tools
from agent import build_maintenance_graph, route_after_self_check
from db_setup import init_db

SOURCE = "05_power_and_overstrain_failures.md"
PLAN = (f"Diagnosis: possible overstrain [{SOURCE}].\n"
        f"1. Review the synthetic torque record [{SOURCE}].\nACTION: Review the torque record.")


@pytest.fixture
def environment(tmp_path, monkeypatch):
    path = tmp_path / "triage.sqlite3"
    init_db(path)
    monkeypatch.setattr(tools, "DB_PATH", path)
    monkeypatch.setattr(tools, "ml_predict_failure", lambda reading: {"likely_failure_type": "OSF", "probability": .94})
    retrieve = Mock(return_value={"answer": f"Review the torque record [{SOURCE}].", "sources": [SOURCE]})
    monkeypatch.setattr(tools, "ask_rag", retrieve)
    return path, retrieve


@pytest.mark.parametrize("passed,count,target", [(True, 0, "human_approval"), (False, 1, "retrieve"),
                                                (False, 2, "retrieve"), (False, 3, "insufficient_evidence")])
def test_route(passed, count, target):
    assert route_after_self_check({"self_check_passed": passed, "retry_count": count}) == target


@pytest.mark.parametrize("responses,decision,status,writes,attempts", [
    ([PLAN], True, "WORK_ORDER_CREATED", 1, 1),
    ([PLAN.replace(SOURCE, "unknown.md"), PLAN], True, "WORK_ORDER_CREATED", 1, 2),
    ([PLAN], False, "REJECTED_BY_HUMAN", 0, 1),
    ([PLAN], "false", "REJECTED_BY_HUMAN", 0, 1),
    (["Uncited draft"], True, "INSUFFICIENT_EVIDENCE", 0, 3),
])
def test_review_and_retry(environment, responses, decision, status, writes, attempts):
    path, retrieve = environment
    app = build_maintenance_graph(llm=FakeListChatModel(responses=responses))
    config = {"configurable": {"thread_id": "incident"}}
    paused = app.invoke({"request": "Check cnc-03 for high torque"}, config)
    exhausted = status == "INSUFFICIENT_EVIDENCE"
    assert app.get_state(config).next == (() if exhausted else ("human_approval",))
    assert bool(paused.get("__interrupt__")) == (not exhausted)
    assert paused["work_order"] is None
    queries = [call.args[0] for call in retrieve.call_args_list]
    assert "OSF" in queries[0]
    assert len(set(queries)) == len(queries) == attempts
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0] == 0
        result = paused if exhausted else app.invoke(Command(resume={"approved": decision}), config)
        assert result["final_status"] == status
        rows = db.execute("SELECT machine_id, action FROM work_orders").fetchall()
        assert len(rows) == writes
        if writes:
            assert rows == [("CNC-03", "Review the torque record.")]


@pytest.mark.parametrize("request_text", ["High torque", "Check CNC-3", "CNC-02 or CNC-03"])
def test_invalid_machine_ends_before_assessment(request_text, monkeypatch):
    assess = Mock(side_effect=AssertionError("unexpected sensor lookup"))
    monkeypatch.setattr("agent.assess", assess)
    app = build_maintenance_graph(llm=FakeListChatModel(responses=["unused"]))
    config = {"configurable": {"thread_id": "invalid"}}
    result = app.invoke({"request": request_text}, config)
    assert result["final_status"] == "INVALID_MACHINE_ID"
    assert result["work_order"] is None
    assert not app.get_state(config).next
    assess.assert_not_called()
