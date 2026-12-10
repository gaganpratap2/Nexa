
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.api.v1.router import router
from app.core.config import get_settings
from app.core.database import check_database_connection
from app.core.logging_config import configure_logging
from app.core.request_middleware import RequestCorrelationMiddleware


configure_logging()

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Autonomous Unified Reasoning and Analytics Platform",
    lifespan=lifespan,
)
app.add_middleware(RequestCorrelationMiddleware)

app.include_router(
    router,
    prefix=settings.API_V1_PREFIX,
)


@app.get("/")
def root():
    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "message": "Nexa API is running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


@app.get("/health/database")
def database_health():
    try:
        check_database_connection()

        return {
            "status": "healthy",
            "database": "connected",
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "database": "unavailable",
            },
        )
