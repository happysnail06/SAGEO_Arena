"""Run with: python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000."""

import logging
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.modules import ROOT_DIR
from src.web.store import ArtifactStore


LOGGER = logging.getLogger(__name__)


def create_app(snapshot: Path | None = None, experiments: Path | None = None) -> FastAPI:
    store = ArtifactStore(
        snapshot or Path(os.environ.get(
            "SAGEO_UI_SNAPSHOT_DIR", ROOT_DIR / "data/corpus/hk_en_tavily_v1_frozen",
        )),
        experiments or Path(os.environ.get("SAGEO_UI_EXPERIMENTS_DIR", ROOT_DIR / "experiments")),
    )
    application = FastAPI(title="GMAI Analyst API", docs_url=None, redoc_url=None)

    @application.exception_handler(FileNotFoundError)
    async def missing_artifact(request: Request, error: FileNotFoundError) -> JSONResponse:
        LOGGER.warning("Missing artifact for %s: %s", request.url.path, error)
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @application.exception_handler(ValueError)
    async def invalid_artifact(request: Request, error: ValueError) -> JSONResponse:
        LOGGER.error("Invalid artifact for %s: %s", request.url.path, error)
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @application.exception_handler(ValidationError)
    async def invalid_schema(request: Request, error: ValidationError) -> JSONResponse:
        LOGGER.error("Invalid artifact schema for %s: %s", request.url.path, error)
        return JSONResponse(status_code=422, content={"detail": "Saved artifact schema is invalid; see API logs."})

    @application.exception_handler(OSError)
    async def unreadable_artifact(request: Request, error: OSError) -> JSONResponse:
        LOGGER.exception("Cannot read artifact for %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Cannot read saved artifacts; see API logs."})

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/study")
    def study():
        return store.study()

    @application.get("/api/documents")
    def documents():
        return store.document_summaries()

    @application.get("/api/documents/{doc_id}")
    def document(doc_id: str):
        return store.document(doc_id)

    @application.get("/api/runs")
    def runs():
        return store.runs()

    @application.get("/api/runs/{run_id}/prompts")
    def prompts(run_id: str):
        return store.prompts(run_id)

    @application.get("/api/runs/{run_id}/prompts/{query_id}")
    def prompt(run_id: str, query_id: str):
        return store.prompt_results(run_id, query_id)

    return application


app = create_app()
