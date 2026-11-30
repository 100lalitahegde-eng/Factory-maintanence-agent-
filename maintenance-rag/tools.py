"""LangChain tools for simulated maintenance triage."""
import re
import sqlite3
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool
from db_setup import DB_PATH
from rag_chain import ask_rag

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts/failure-model.joblib"
_review = ContextVar("reviewed_work_order", default=None)


class MachineIdInput(BaseModel):
    machine_id: str

    @field_validator("machine_id")
    @classmethod
    def validate_machine_id(cls, value):
        value = value.strip().upper()
        if not re.fullmatch(r"CNC-\d{2}", value):
            raise ValueError("Expected CNC-XX")
        return value


class SensorReadingInput(BaseModel):
    product_type: Literal["L", "M", "H"]
    air_temp_k: float = Field(ge=250, le=350)
    process_temp_k: float = Field(ge=250, le=400)
    rpm: int = Field(gt=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: int = Field(ge=0, le=500)


class SearchManualInput(BaseModel):
    query: str = Field(min_length=3)


class CreateWorkOrderInput(MachineIdInput):
    action: str = Field(min_length=5)
    approved: bool = False

    @field_validator("action")
    @classmethod
    def validate_action(cls, value):
        if len(value.strip()) < 5:
            raise ValueError("Action must contain at least five characters")
        return value.strip()


@contextmanager
def human_approval(machine_id, action):
    """Trusted host entry point; never expose to a model as a tool."""
    reviewed = CreateWorkOrderInput(machine_id=machine_id, action=action, approved=True)
    permit = Lock()
    token = _review.set((reviewed.machine_id, reviewed.action, permit))
    try:
        yield
    finally:
        _review.reset(token)


def ml_predict_failure(reading):
    from factory_maintenance.prediction import predict_failure as infer
    return infer({
        "air_temperature_k": reading["air_temp_k"],
        "process_temperature_k": reading["process_temp_k"],
        "rotational_speed_rpm": reading["rpm"],
        "torque_nm": reading["torque_nm"],
        "tool_wear_min": reading["tool_wear_min"],
    }, model_path=MODEL_PATH)


@tool("get_sensor_reading", args_schema=MachineIdInput)
def get_sensor_reading(machine_id: str) -> dict:
    """Read the simulated sensor snapshot for a machine."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM sensor_readings WHERE machine_id = ?", (machine_id,)).fetchone()
    if row is None:
        raise ValueError(f"Machine {machine_id} not found")
    return dict(row)


@tool("predict_failure", args_schema=SensorReadingInput)
def predict_failure(product_type: str, air_temp_k: float, process_temp_k: float,
                    rpm: int, torque_nm: float, tool_wear_min: int) -> dict:
    """Score a simulated sensor reading using the trained maintenance model."""
    return ml_predict_failure(dict(product_type=product_type, air_temp_k=air_temp_k,
        process_temp_k=process_temp_k, rpm=rpm, torque_nm=torque_nm, tool_wear_min=tool_wear_min))


@tool("search_manual", args_schema=SearchManualInput)
def search_manual(query: str) -> dict:
    """Retrieve a cited synthetic evidence summary for human review."""
    return ask_rag(query, collection_name="factory_docs")


@tool("create_work_order", args_schema=CreateWorkOrderInput)
def create_work_order(machine_id: str, action: str, approved: bool = False) -> dict:
    """Record a reviewed simulated work-order draft; never execute machinery actions."""
    grant = _review.get()
    if not approved or grant is None or grant[:2] != (machine_id, action) or not grant[2].acquire(blocking=False):
        raise PermissionError("Work order creation blocked: trusted human review required")
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        cursor = conn.execute("INSERT INTO work_orders (machine_id, action) VALUES (?, ?)", (machine_id, action))
        order_id = cursor.lastrowid
    return {"order_id": order_id, "machine_id": machine_id, "action": action,
            "status": "APPROVED_PENDING_EXECUTION"}


ALL_TOOLS = [get_sensor_reading, predict_failure, search_manual, create_work_order]
