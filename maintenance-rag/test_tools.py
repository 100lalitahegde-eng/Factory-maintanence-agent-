import os
import sqlite3
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from db_setup import init_db
import tools


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    path = tmp_path / "simulation.sqlite3"
    init_db(path)
    monkeypatch.setattr(tools, "DB_PATH", path)
    return path


def test_sensor():
    result = tools.get_sensor_reading.invoke({"machine_id":"cnc-02"})
    assert result["machine_id"] == "CNC-02"
    assert result["rpm"] == 1320
    with pytest.raises(ValidationError):
        tools.get_sensor_reading.invoke({"machine_id":"INVALID_ID"})
    with pytest.raises(ValueError, match="not found"):
        tools.get_sensor_reading.invoke({"machine_id":"CNC-99"})


READING = dict(product_type="L", air_temp_k=299.0, process_temp_k=309.5,
               rpm=1410, torque_nm=56.2, tool_wear_min=215)


def test_prediction():
    with patch("factory_maintenance.prediction.predict_failure", return_value={"probability":0.91,"likely_failure_type":"OSF"}) as infer:
        assert tools.predict_failure.invoke(READING)["likely_failure_type"] == "OSF"
        infer.assert_called_once_with({
            "air_temperature_k": 299.0, "process_temperature_k": 309.5,
            "rotational_speed_rpm": 1410, "torque_nm": 56.2, "tool_wear_min": 215,
        }, model_path=tools.MODEL_PATH)
    with pytest.raises(ValidationError):
        tools.predict_failure.invoke({**READING, "product_type":"Z", "rpm":-50})


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="Requires trained model")
def test_real_prediction():
    result = tools.predict_failure.invoke(READING)
    assert 0 <= result["probability"] <= 1


def test_manual():
    with patch("tools.ask_rag", return_value={"sources":["02_spindle_overheating.md"]}) as search:
        assert tools.search_manual.invoke({"query":"spindle overheating alarm 409"})["sources"]
        search.assert_called_once_with("spindle overheating alarm 409", collection_name="factory_docs")
    with pytest.raises(ValidationError):
        tools.search_manual.invoke({"query":"hi"})


def test_work_order(database):
    order = dict(machine_id="CNC-03", action="Request review of recorded synthetic evidence")
    assert "approved" not in tools.create_work_order.args
    with pytest.raises(ValidationError):
        tools.create_work_order.invoke({**order, "approved": True})
    with pytest.raises(PermissionError, match="blocked"):
        tools.create_work_order.invoke(order)
    with tools.human_approval(**order):
        with pytest.raises(PermissionError):
            tools.create_work_order.invoke({**order, "action":"Different action"})
        result = tools.create_work_order.invoke({**order})
        assert result["machine_id"] == "CNC-03"
        with pytest.raises(PermissionError):
            tools.create_work_order.invoke({**order})
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0] == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [("machine_id", "CNC-3"), ("action", "Read"), ("action", "  Read  ")],
    ids=["malformed-machine-id", "short-action", "short-after-trimming"],
)
def test_work_order_rejects_invalid_input(database, field, value):
    request = {"machine_id": "CNC-03", "action": "Review sensor reading"}
    request[field] = value

    with pytest.raises(ValidationError) as error:
        tools.create_work_order.invoke(request)

    assert [issue["loc"] for issue in error.value.errors()] == [(field,)]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM work_orders").fetchone()[0] == 0
