"""FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from astra.backend.db import init_db
from astra.backend.routes.api import router as api_router
from astra.proxy.server import app as proxy_app


def create_app() -> FastAPI:
    init_db()
    # Ensure DB tables exist even when mounted under tests / uvicorn reload
    app = FastAPI(title="Astra", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix="/api")
    # Mount OpenAI-compatible proxy under /v1 via the proxy module routes
    for route in proxy_app.routes:
        app.routes.append(route)

    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
    return app


app = create_app()
