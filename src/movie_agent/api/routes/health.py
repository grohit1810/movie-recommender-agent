"""
Health check route endpoint for Movie Recommender Chatbot API.

Provides a health check endpoint that verifies database, cache,
and agent operational status with Prometheus metrics tracking.
"""

from fastapi import APIRouter

from movie_agent.api import app as app_module
from movie_agent.api.db import get_user
from movie_agent.api.metrics import update_service_health
from movie_agent.api.schemas import HealthResponse
from movie_agent.logging.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Enhanced health check endpoint with metrics tracking.

    Verifies that database, cache, and agent are operational.
    Updates Prometheus health gauges for monitoring.
    """
    health_status = {
        "status": "healthy",
        "database": "unknown",
        "cache": "unknown",
        "agent": "unknown",
    }

    # Check database
    try:
        await get_user("health_check_dummy")
        health_status["database"] = "connected"
        update_service_health("database", True)
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        health_status["database"] = "error"
        health_status["status"] = "degraded"
        update_service_health("database", False)

    # Check Redis
    try:
        if app_module.redis_client:
            await app_module.redis_client.ping()  # type: ignore
            health_status["cache"] = "connected"
            update_service_health("cache", True)
        else:
            health_status["cache"] = "not_initialized"
            health_status["status"] = "degraded"
            update_service_health("cache", False)
    except Exception as e:
        logger.error(f"Redis health check failed: {e}")
        health_status["cache"] = "error"
        health_status["status"] = "degraded"
        update_service_health("cache", False)

    # Check agent
    if app_module.movie_agent:
        health_status["agent"] = "initialized"
        update_service_health("agent", True)
    else:
        health_status["agent"] = "not_initialized"
        health_status["status"] = "degraded"
        update_service_health("agent", False)

    return health_status
