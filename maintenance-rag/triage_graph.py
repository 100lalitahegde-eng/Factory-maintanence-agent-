"""Checkpointed maintenance triage for one simulated incident per thread."""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from tools import create_work_order, get_sensor_reading, human_approval, predict_failure, search_manual


class Incident(TypedDict):
    machine_id: str
    symptom: str


class Triage(Incident, total=False):
    reading: dict
    prediction: dict
    evidence: dict
    action: str
    status: str
    order: dict


def assess(state):
    reading = get_sensor_reading.invoke({"machine_id": state["machine_id"]})
    features = {key: value for key, value in reading.items() if key != "machine_id"}
    return {"reading": reading, "prediction": predict_failure.invoke(features)}


def retrieve(state):
    evidence = search_manual.invoke({"query": state["symptom"]})
    if not evidence["sources"]:
        return {"evidence": evidence, "status": "insufficient_evidence"}
    action = f"Review {state['symptom']} against {', '.join(evidence['sources'])}"
    return {"evidence": evidence, "action": action, "status": "pending_review"}


def review(state):
    decision = interrupt({key: state[key] for key in
                          ("machine_id", "symptom", "action", "prediction", "evidence")})
    return {"status": "approved" if decision is True else "rejected"}


def record(state):
    machine = state["reading"]["machine_id"]
    action = state["action"]
    with human_approval(machine, action):
        order = create_work_order.invoke({"machine_id": machine, "action": action, "approved": True})
    return {"order": order, "status": "recorded"}


def build_graph(checkpointer=None):
    graph = StateGraph(Triage, input_schema=Incident)
    for node in (assess, retrieve, review, record):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "assess")
    graph.add_edge("assess", "retrieve")
    graph.add_conditional_edges("retrieve", lambda state: state["status"],
                                {"pending_review": "review", "insufficient_evidence": END})
    graph.add_conditional_edges("review", lambda state: state["status"],
                                {"approved": "record", "rejected": END})
    graph.add_edge("record", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
