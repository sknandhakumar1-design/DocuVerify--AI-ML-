"""DocuVerify (built on DocuGuard AI) — FastAPI Application Entry Point.

Run with:
    uvicorn src.api.main:app --reload --port 8000

Then visit:
    - App UI (if frontend/dist is built): http://localhost:8000/
    - API docs: http://localhost:8000/docs
    - Health check: http://localhost:8000/health
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.api.schemas import HealthResponse
from src.api.verify_routes import verify_router
from src.config import PROJECT_ROOT, get_config, load_config, setup_logging
from src.services.document_pipeline import get_runtime_capabilities
from src.services.history_store import HistoryStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize configuration, logging, and SQLite schema on startup."""
    setup_logging()
    config = load_config()
    HistoryStore()  # Ensure SQLite schema exists
    logger.info("DocuVerify API starting up (config sections: %s)", list(config.keys()))
    yield
    logger.info("DocuVerify API shutting down...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    config = get_config()
    cors_cfg = config.get("api", {}).get("cors", {})
    env_origins = os.getenv("DOCUVERIFY_CORS_ORIGINS")
    allow_origins = (
        [o.strip() for o in env_origins.split(",") if o.strip()]
        if env_origins
        else cors_cfg.get("allow_origins", ["*"])
    )

    app = FastAPI(
        title="DocuVerify",
        description=(
            "AI-powered document authenticity and verification platform "
            "(preserving DocuGuard AI ML/OCR/ELA pipelines).\n\n"
            "## Capabilities\n"
            "1. **Document Verification** — Forgery CNN (when trained), ELA forensics, OCR/PDF extraction, deterministic rule checks\n"
            "2. **Explainable Verification Report** — Audit-ready evidence breakdown + downloadable PDF export\n"
            "3. **Document Comparison** — Cross-document consistency check reusing shared extraction pipeline\n"
            "4. **History & Dashboard** — SQLite-backed persistence with real statistics"
        ),
        version="2.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=allow_origins != ["*"],
        allow_methods=cors_cfg.get("allow_methods", ["*"]),
        allow_headers=cors_cfg.get("allow_headers", ["*"]),
        expose_headers=["Content-Disposition"],
    )

    # Register existing & extended routers
    app.include_router(router)
    app.include_router(verify_router)

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Health check",
    )
    async def health_check():
        """Check API health, model availability, and runtime engine status."""
        runtime = get_runtime_capabilities()
        return HealthResponse(
            status="healthy",
            version="2.0.0",
            models_loaded=runtime["models_loaded"],
            runtime=runtime,
        )

    # Optionally serve built React SPA if frontend/dist exists
    frontend_dist = (PROJECT_ROOT / "frontend" / "dist").resolve()
    if frontend_dist.is_dir():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            from fastapi import HTTPException

            if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "health")):
                raise HTTPException(status_code=404, detail="Not found")
            # Reject path traversal attempts (including encoded %2e%2e)
            if ".." in full_path or "\\" in full_path:
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (frontend_dist / full_path).resolve()
            if not candidate.is_relative_to(frontend_dist):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            index_file = frontend_dist / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Frontend build not found.")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=True,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
