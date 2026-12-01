"""Single-worker API for reviewing simulated maintenance incidents."""
from contextlib import asynccontextmanager
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictBool, StringConstraints


class Diagnosis(BaseModel):
    request: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Approval(BaseModel):
    incident_id: UUID
    approved: StrictBool


def create_app(graph=None):
    @asynccontextmanager
    async def lifespan(app):
        if graph is None:
            from agent import build_maintenance_graph
            from db_setup import init_db

            init_db()
            app.state.graph = build_maintenance_graph()
        else:
            app.state.graph = graph
        yield

    app = FastAPI(lifespan=lifespan)
    review_lock = Lock()

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.post("/diagnose")
    def diagnose(body: Diagnosis):
        incident = str(uuid4())
        config = {"configurable": {"thread_id": incident}}
        try:
            state = app.state.graph.invoke({"request": body.request}, config)
        except ValueError as error:
            if "not found" in str(error):
                raise HTTPException(404, "Unknown machine") from error
            raise
        response = {"incident_id": incident}
        if state.get("__interrupt__"):
            return {**response, "status": "PENDING_REVIEW", "review": state["__interrupt__"][0].value}
        return {**response, "status": state["final_status"]}

    @app.post("/approve")
    def approve(body: Approval):
        from langgraph.types import Command

        config = {"configurable": {"thread_id": str(body.incident_id)}}
        with review_lock:
            snapshot = app.state.graph.get_state(config)
            if not snapshot.values:
                raise HTTPException(404, "Unknown incident")
            if snapshot.next != ("human_approval",):
                raise HTTPException(409, "Incident is not awaiting review")
            state = app.state.graph.invoke(Command(resume={"approved": body.approved}), config)
        return {"incident_id": body.incident_id, "status": state["final_status"],
                "work_order": state.get("work_order")}

    return app


app = create_app()
