"""
FastAPI REST API for Movie Recommender Chatbot.

Provides endpoints for conversational movie recommendations using
LLM-powered agent with structured data retrieval from SQLite.
"""

from contextlib import asynccontextmanager

import redis.asyncio as redis
import uvicorn
from fastapi import APIRouter, FastAPI

from movie_agent.agent.agent import MovieAgent
from movie_agent.api.cache import close_redis, init_redis
from movie_agent.api.db import close_db, init_db
from movie_agent.api.metrics import setup_metrics
from movie_agent.config.settings import (
    API_HOST,
    API_PORT,
    LLM_CONFIG,
    MCP_SERVER_CONFIG,
)
from movie_agent.logging.logger import get_logger

logger = get_logger(__name__)

# Global state managed via lifespan
redis_client: redis.Redis | None = None
movie_agent: MovieAgent | None = None


# Application lifespan management


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown lifecycle.

    Initializes database, Redis cache, and movie agent on startup.
    Ensures proper cleanup of all resources on shutdown.
    """
    global redis_client, movie_agent

    # Startup
    try:
        logger.info("Starting Movie Recommender Chatbot API")

        # Initialize database
        await init_db()
        logger.info("Database initialized")

        # Initialize Redis
        redis_client = await init_redis()
        logger.info("Redis cache initialized")

        # Initialize movie agent
        mcp_url = (
            f"http://{MCP_SERVER_CONFIG['mcp_server_host']}:"
            f"{MCP_SERVER_CONFIG['mcp_server_port']}"
            f"{MCP_SERVER_CONFIG['mcp_http_path']}"
        )
        movie_agent = MovieAgent(
            llm_memory_db=str(LLM_CONFIG["conversation_checkpoint_db"]),
            mcp_url=mcp_url,
            llm_host=LLM_CONFIG["host"],
            llm_model=LLM_CONFIG["model"],
        )
        logger.info("Movie agent initialized")

        logger.info("Application startup complete")

    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        raise

    yield

    # Shutdown
    try:
        logger.info("Shutting down Movie Recommender Chatbot API")

        if movie_agent:
            await movie_agent.close()
            logger.info("Movie agent closed")

        if redis_client:
            await close_redis(redis_client)
            logger.info("Redis connections closed")

        await close_db()
        logger.info("Database connection closed")

        logger.info("Application shutdown complete")

    except Exception as e:
        logger.error(f"Error during shutdown: {e}")


# FastAPI app initialization

app = FastAPI(
    title="Movie Recommender Chatbot",
    description=(
        "REST API for conversational movie recommendations using LLM-powered agent "
        "with structured data retrieval from movie database."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Initialize Prometheus metrics
setup_metrics(app)
logger.info("Prometheus metrics instrumentation configured")

# Import routers after app creation to avoid circular imports
from movie_agent.api.routes import chat as chat_routes  # noqa: E402
from movie_agent.api.routes import health as health_routes  # noqa: E402

# mypy can't resolve router types (circular import: chat/health import app_module)
_chat_router: APIRouter = chat_routes.router  # type: ignore[has-type]
_health_router: APIRouter = health_routes.router  # type: ignore[has-type]
app.include_router(_chat_router)
app.include_router(_health_router)


# Root endpoint


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information."""
    return {
        "service": "Movie Recommender Chatbot",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "metrics": "/metrics",
            "chat": "/chat",
            "history": "/chat/history",
            "archive": "/chat/archive",
            "unarchive": "/chat/unarchive",
        },
    }


def main():
    uvicorn.run("movie_agent.api.app:app", host=API_HOST, port=API_PORT, reload=True)


if __name__ == "__main__":
    main()
