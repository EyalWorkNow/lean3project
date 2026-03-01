"""FastAPI application — TEVEL Agents API."""
from __future__ import annotations
import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from tevel_core.storage.database import get_db

logging.basicConfig(level="INFO", format="%(levelname)s %(name)s | %(message)s")

app = FastAPI(
    title="TEVEL Agents",
    description="Offline-first multi-agent knowledge system",
    version="1.0.0",
)

# ── Static UI ──────────────────────────────────────────────────────────────────
_UI_DIR = Path(__file__).parent.parent / "ui" / "static"
if _UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_UI_DIR)), name="static")

@app.get("/", include_in_schema=False)
def serve_ui():
    index = _UI_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"status": "TEVEL Agents API running. See /docs for API."}

# ── Routers ───────────────────────────────────────────────────────────────────
from apps.api.routers import ingest, query, status  # noqa: E402

app.include_router(ingest.router, prefix="/api/ingest", tags=["ingest"])
app.include_router(query.router, prefix="/api/query", tags=["query"])
app.include_router(status.router, prefix="/api/status", tags=["status"])


@app.on_event("startup")
def on_startup():
    get_db()  # ensure DB is initialised
    logging.getLogger("tevel").info("TEVEL Agents started.")
