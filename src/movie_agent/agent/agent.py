from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import AbstractAsyncContextManager
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from movie_agent.agent.middleware import (
    log_tools,
    sanitize_sql_args,
    tool_errors_to_message,
)
from movie_agent.agent.prompts import SYSTEM_PROMPT
from movie_agent.config.settings import LLM_CONFIG
from movie_agent.logging.logger import get_logger

logger = get_logger(__name__)


class MovieAgent:
    """
    Conversational agent for answering movie-related queries and recommendations.
    """

    def __init__(
        self,
        *,
        llm_memory_db: str = "checkpoints.db",
        llm_host: str = "http://localhost:11434",
        llm_model: str = "llama3.2",
        temperature: float = 0.3,
        mcp_url: str = "http://localhost:8765/mcp",
        verbose: bool = True,
    ) -> None:

        self.llm_memory_db = llm_memory_db
        self.verbose = verbose
        self.mcp_url = mcp_url

        self._model = ChatOllama(
            base_url=llm_host,
            model=llm_model,
            temperature=temperature,
        )

        self._tools: list[BaseTool] | None = None
        self._agent: CompiledStateGraph[Any, Any, Any, Any] | None = None
        self._saver: AsyncSqliteSaver | None = None
        self._saver_context: AbstractAsyncContextManager[AsyncSqliteSaver] | None = None
        self._middleware = [sanitize_sql_args, tool_errors_to_message]
        if self.verbose:
            self._middleware.append(log_tools)

        # Per-thread locks to prevent concurrent writes to same conversation
        self._thread_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._lock_cleanup_lock = asyncio.Lock()  # Protects the locks dict itself

        logger.info(
            f"MovieAgent initialized with llm_memory_db={self.llm_memory_db}, "
            f"mcp_url={self.mcp_url}, llm_model={llm_model}"
        )

    async def _load_mcp_tools(self) -> None:
        """Load tools from MCP server."""
        client = MultiServerMCPClient(
            {"movies": {"transport": "streamable_http", "url": self.mcp_url}}
        )
        self._tools = await client.get_tools()
        logger.info(f"Loaded {len(self._tools)} tools from MCP server")
        if len(self._tools) > 0:
            logger.info(f"Tools description: {self.tool_descriptions()}")

    async def _initialize_agent(self) -> None:
        """Initialize the agent with tools and checkpointer."""
        if self._tools is None:
            await self._load_mcp_tools()
        if self._tools is None:
            raise RuntimeError("MCP tools failed to load")

        if self._saver is None:
            # Create the context manager
            saver_context = AsyncSqliteSaver.from_conn_string(self.llm_memory_db)
            # Enter the context and get the actual saver object
            self._saver = await saver_context.__aenter__()
            # Store the context manager for cleanup
            self._saver_context = saver_context

        if self._agent is None:
            self._agent = create_agent(
                model=self._model,
                tools=self._tools,
                system_prompt=SYSTEM_PROMPT,
                checkpointer=self._saver,  # Actual saver, not the context manager
                middleware=self._middleware,
            )
            logger.info("Agent created and ready")

    async def answer(
        self, text: str, thread_id: str
    ) -> str | list[str | dict[Any, Any]] | None:
        """Handle a single turn: use the existing agent, return assistant text."""
        if self._agent is None:
            await self._initialize_agent()
        if self._agent is None:
            raise RuntimeError("Agent failed to initialize")

        # Acquire lock for this specific thread to prevent concurrent modifications
        async with self._thread_locks[thread_id]:
            logger.info(
                f"Generating AI response for query - text: {text}, "
                f"thread_id: {thread_id}"
            )

            result = await self._agent.ainvoke(
                {"messages": [HumanMessage(content=text)]},
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": int(LLM_CONFIG.get("max_recursion_limit", 25)),
                },
            )

            # Extract final assistant message
            last_ai_response: str | list[str | dict[Any, Any]] = ""
            msgs = result.get("messages") if isinstance(result, dict) else None
            if isinstance(msgs, list):
                for msg in reversed(msgs):
                    if isinstance(msg, AIMessage):
                        last_ai_response = msg.content or ""
                        break

            return last_ai_response

    async def ahistory(self, thread_id: str | None = None) -> list[dict[str, str]]:
        """Read latest messages for a thread directly from the SQLite saver."""
        if self._saver is None:
            await self._initialize_agent()
        if self._saver is None:
            raise RuntimeError("Saver failed to initialize")

        # Reading can happen concurrently, but we still use the lock
        # to avoid reading while a write is in progress for the same thread
        lock_key = thread_id or "__no_thread__"
        async with self._thread_locks[lock_key]:
            snap = await self._saver.aget({"configurable": {"thread_id": thread_id}})

        if not snap or not isinstance(snap, dict):
            return []

        channel_values = snap.get("channel_values")
        if not channel_values or not isinstance(channel_values, dict):
            return []

        messages = channel_values.get("messages")
        if not messages or not isinstance(messages, list):
            return []

        out: list[dict[Any, Any]] = []
        for msg in messages:
            msg_type = getattr(msg, "type", None)
            msg_content = getattr(msg, "content", None)
            if not msg_content:
                continue
            if msg_type == "human":
                out.append({"role": "user", "content": msg_content})
            elif msg_type == "ai":
                out.append({"role": "assistant", "content": msg_content})
        return out

    async def close(self) -> None:
        """Clean up resources."""
        if self._saver is not None and self._saver_context is not None:
            # Exit the context manager properly
            await self._saver_context.__aexit__(None, None, None)
            self._saver = None
            self._saver_context = None
            logger.info("Saver closed")

        # Clear locks
        async with self._lock_cleanup_lock:
            self._thread_locks.clear()

    def tool_names(self) -> list[str]:
        tools: list[BaseTool] = self._tools or []
        return [t.name for t in tools]

    def tool_descriptions(self) -> dict[str, str]:
        tools: list[BaseTool] = self._tools or []
        return {t.name: t.description for t in tools}
