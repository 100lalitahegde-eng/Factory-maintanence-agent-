"""Single-worker API for reviewing simulated maintenance incidents."""
from contextlib import asynccontextmanager
from pathlib import Path
import re
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, StrictBool, StringConstraints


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
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
                       for port in (5173, 3000)],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    review_lock = Lock()

    @app.get("/manuals/{filename}")
    def manual(filename: str):
        if re.fullmatch(r"[A-Za-z0-9_-]+\.md", filename):
            root = Path(__file__).resolve().parent
            for folder in ("docs", "docs_factory", "docs_city"):
                path = root / folder / filename
                if path.is_file() and not path.is_symlink():
                    return {"filename": filename, "content": path.read_text(encoding="utf-8")}
        raise HTTPException(404, "Manual not found")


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
