"""
Vector Query Tool - MCP Tool Definition and Execution
"""

from typing import Any

from movie_agent.logging.logger import get_logger
from movie_agent.tools.handlers.vector_handler import VectorQueryHandler

logger = get_logger(__name__)


class VectorQueryTool:
    """Vector Query MCP Tool."""

    def __init__(self):
        """Initialize vector tool."""
        self.handler = VectorQueryHandler()
        logger.info("Vector Query Tool initialized")

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Execute vector query tool.

        Args:
            arguments: Tool arguments
                - query_text: str (required) - Scene description or query
                - top_k: int (optional, default: 5) - Number of results

        Returns:
            Search results
        """
        logger.debug(f"Vector Tool execute: {arguments}")

        try:
            query_text = arguments.get("query_text")
            if not query_text:
                return {
                    "success": False,
                    "error": "query_text is required",
                    "count": 0,
                    "movies": [],
                }

            result = self.handler.execute_search(
                query_text=query_text, top_k=arguments["top_k"]
            )

            logger.debug(f"Vector Tool result: {result['count']} movies found")
            return dict(result)

        except Exception as e:
            logger.error(f"Vector Tool execution failed: {str(e)}")
            return {"success": False, "error": str(e), "count": 0, "movies": []}
