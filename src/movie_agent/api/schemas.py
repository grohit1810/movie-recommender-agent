"""
Pydantic models for request/response validation in Movie Recommender Chatbot API.
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    user_id: str | None = Field(
        None,
        description="User identifier. If not provided, a new user will be created.",
    )
    chat_id: str | None = Field(
        None,
        description=(
            "Chat session identifier. If not provided, a new chat will be created."
        ),
    )
    message: str = Field(..., description="User's movie-related query")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    user_id: str = Field(..., description="User identifier")
    chat_id: str = Field(..., description="Chat session identifier")
    message: str = Field(..., description="User's original message")
    reply: str = Field(..., description="Agent's response")
    is_new_user: bool = Field(..., description="Whether a new user was created")
    is_new_chat: bool = Field(..., description="Whether a new chat was created")


class ChatStatusRequest(BaseModel):
    """Request model for archive/unarchive endpoints."""

    user_id: str = Field(..., description="User identifier")
    chat_id: str = Field(..., description="Chat session identifier")


class ChatStatusResponse(BaseModel):
    """Response model for archive/unarchive endpoints."""

    message: str = Field(..., description="Status message")
    user_id: str = Field(..., description="User identifier")
    chat_id: str = Field(..., description="Chat identifier")
    status: str = Field(..., description="New chat status")


class HistoryRequest(BaseModel):
    """Request model for chat history endpoint."""

    user_id: str = Field(..., description="User identifier")
    chat_id: str = Field(..., description="Chat session identifier")


class HistoryResponse(BaseModel):
    """Response model for chat history endpoint."""

    user_id: str = Field(..., description="User identifier")
    chat_id: str = Field(..., description="Chat identifier")
    conversation_history: list[dict] = Field(
        ..., description="Chat conversation history"
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""

    status: str = Field(..., description="Service health status")
    database: str = Field(..., description="Database connection status")
    cache: str = Field(..., description="Redis cache status")
    agent: str = Field(..., description="Movie agent status")
