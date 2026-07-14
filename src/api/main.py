# ============================================================
# src/api/main.py
# ============================================================
# FastAPI application entry point.
#
# Responsibilities:
#   - Create and configure the FastAPI app instance
#   - Register all routers (triage, account_health)
#   - Configure CORS middleware
#   - Startup event: initialise RAG index and repositories
#   - Health check endpoint
#   - Global exception handlers
#   - Expose app for uvicorn
# ============================================================

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config.settings import get_settings
from src.api.routers import triage, account_health

logger = logging.getLogger(__name__)


# ============================================================
# Lifespan — startup and shutdown logic
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Startup:
        - Load settings and validate data files
        - Initialise ticket and account repositories
        - Build or load the FAISS vector index
        - Log readiness

    Shutdown:
        - Log graceful shutdown message
    """
    settings = get_settings()

    logger.info("=" * 60)
    logger.info(f"Starting {settings.api_title} v{settings.api_version}")
    logger.info(f"Model         : {settings.openai_model}")
    logger.info(f"Prompt Version: {settings.prompt_version}")
    logger.info(f"Log Level     : {settings.log_level}")
    logger.info("=" * 60)

    # ── Validate data files ───────────────────────────────────
    errors = settings.validate_data_files_exist()
    if errors:
        for error in errors:
            logger.error(f"Data file error: {error}")
        logger.warning(
            "Some data files are missing. "
            "Endpoints may return errors until files are available."
        )
    else:
        logger.info("✅ All data files validated")

    # ── Initialise repositories (loads JSON into memory) ─────
    try:
        from src.data.ticket_repository import get_ticket_repository
        from src.data.account_repository import get_account_repository

        ticket_repo  = get_ticket_repository()
        account_repo = get_account_repository()

        logger.info(
            f"✅ Repositories ready | "
            f"tickets={ticket_repo.total_count} | "
            f"accounts={account_repo.total_count}"
        )
    except Exception as e:
        logger.error(f"Failed to initialise repositories: {e}")

    # ── Initialise FAISS index ────────────────────────────────
    try:
        from src.rag.embedder import get_embedder

        embedder = get_embedder()
        logger.info(
            f"✅ FAISS index ready | "
            f"documents={embedder.document_count}"
        )
    except Exception as e:
        logger.error(
            f"Failed to initialise FAISS index: {e}. "
            "RAG features will be degraded."
        )

    logger.info("✅ Application startup complete — ready to serve requests")

    # ── Hand control to FastAPI ───────────────────────────────
    yield

    # ── Shutdown ──────────────────────────────────────────────
    logger.info("Application shutting down gracefully")


# ============================================================
# App Factory
# ============================================================

def create_app() -> FastAPI:
    """
    Application factory — creates and configures the FastAPI app.

    Returns:
        Configured FastAPI application instance.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=(
            "Production-grade AI Support System.\n\n"
            "## Features\n"
            "- **Ticket Triage**: Intelligent classification, RAG retrieval, "
            "and draft response generation\n"
            "- **Account Health**: TAM account health summarization with "
            "escalation detection\n\n"
            "## Notes\n"
            "- All LLM calls use `temperature=0` for deterministic output\n"
            "- All data sourced exclusively from the provided repository\n"
            f"- Prompt version: `{settings.prompt_version}`"
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS Middleware ───────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],       # Tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request Timing Middleware ─────────────────────────────
    @app.middleware("http")
    async def add_process_time_header(
        request: Request, call_next
    ):
        """
        Add X-Process-Time header to every response.
        Useful for latency monitoring.
        """
        start = time.time()
        response = await call_next(request)
        elapsed = time.time() - start
        response.headers["X-Process-Time"] = f"{elapsed:.4f}s"
        logger.debug(
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} "
            f"({elapsed:.4f}s)"
        )
        return response

    # ── Register Routers ──────────────────────────────────────
    app.include_router(
        triage.router,
        prefix="/api/v1",
        tags=["Ticket Triage"],
    )

    app.include_router(
        account_health.router,
        prefix="/api/v1",
        tags=["Account Health"],
    )

    # ── Root Endpoint ─────────────────────────────────────────
    @app.get(
        "/",
        tags=["System"],
        summary="Root",
        response_description="Welcome message and API info",
    )
    async def root() -> dict[str, Any]:
        """
        Root endpoint. Returns basic API information.
        """
        return {
            "name": settings.api_title,
            "version": settings.api_version,
            "prompt_version": settings.prompt_version,
            "status": "operational",
            "docs": "/docs",
            "endpoints": {
                "triage": "POST /api/v1/triage",
                "account_health": "POST /api/v1/account-health",
                "health_check": "GET /api/v1/health",
            },
        }

    # ── Health Check Endpoint ─────────────────────────────────
    @app.get(
        "/api/v1/health",
        tags=["System"],
        summary="Health Check",
        response_description="System health status",
    )
    async def health_check() -> dict[str, Any]:
        """
        Health check endpoint for load balancers and monitoring.

        Checks:
        - API is running
        - Data repositories are loaded
        - FAISS index is ready
        - OpenAI API key is configured
        """
        from src.data.ticket_repository import get_ticket_repository
        from src.data.account_repository import get_account_repository
        from src.rag.embedder import get_embedder

        checks: dict[str, Any] = {}
        overall_healthy = True

        # Check repositories
        try:
            ticket_repo  = get_ticket_repository()
            account_repo = get_account_repository()
            checks["ticket_repository"] = {
                "status": "healthy",
                "ticket_count": ticket_repo.total_count,
            }
            checks["account_repository"] = {
                "status": "healthy",
                "account_count": account_repo.total_count,
            }
        except Exception as e:
            checks["repositories"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            overall_healthy = False

        # Check FAISS index
        try:
            embedder = get_embedder()
            checks["faiss_index"] = {
                "status": "healthy" if embedder.is_ready else "not_ready",
                "document_count": embedder.document_count,
            }
            if not embedder.is_ready:
                overall_healthy = False
        except Exception as e:
            checks["faiss_index"] = {
                "status": "unhealthy",
                "error": str(e),
            }
            overall_healthy = False

        # Check OpenAI key
        openai_key_set = bool(
            settings.openai_api_key
            and not settings.openai_api_key.startswith("sk-your")
        )
        checks["openai_api_key"] = {
            "status": "configured" if openai_key_set else "not_configured",
        }
        if not openai_key_set:
            overall_healthy = False

        return {
            "status": "healthy" if overall_healthy else "degraded",
            "version": settings.api_version,
            "prompt_version": settings.prompt_version,
            "model": settings.openai_model,
            "checks": checks,
        }

    # ── Global Exception Handlers ─────────────────────────────

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request, exc: ValueError
    ) -> JSONResponse:
        """Handle validation errors with a clean 400 response."""
        logger.warning(
            f"ValueError on {request.method} {request.url.path}: {exc}"
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error_code": "VALIDATION_ERROR",
                "error_message": str(exc),
                "path": str(request.url.path),
            },
        )

    @app.exception_handler(KeyError)
    async def key_error_handler(
        request: Request, exc: KeyError
    ) -> JSONResponse:
        """Handle missing key errors with a clean 404 response."""
        logger.warning(
            f"KeyError on {request.method} {request.url.path}: {exc}"
        )
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "error_code": "NOT_FOUND",
                "error_message": f"Resource not found: {exc}",
                "path": str(request.url.path),
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """
        Catch-all exception handler.
        Returns 500 without exposing internal details.
        """
        logger.error(
            f"Unhandled exception on "
            f"{request.method} {request.url.path}: "
            f"{type(exc).__name__}: {exc}",
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "error_message": (
                    "An unexpected error occurred. "
                    "Please try again or contact support."
                ),
                "path": str(request.url.path),
            },
        )

    logger.info(
        f"FastAPI app created | "
        f"title={settings.api_title} | "
        f"version={settings.api_version}"
    )

    return app


# ============================================================
# App instance — used by uvicorn
# ============================================================

app = create_app()


# ============================================================
# Entry point — run directly with: python src/api/main.py
# ============================================================

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()

    logger.info(
        f"Starting uvicorn server on "
        f"{settings.api_host}:{settings.api_port}"
    )

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_debug,
        log_level=settings.log_level.lower(),
    )