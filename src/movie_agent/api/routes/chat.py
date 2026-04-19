"""
Chat route endpoints for Movie Recommender Chatbot API.

Provides endpoints for conversational movie recommendations,
chat history retrieval, and chat session management (archive/unarchive).
"""

from fastapi import APIRouter, HTTPException, status

from movie_agent.api import app as app_module
from movie_agent.api.cache import (
    cache_get_chat_pair,
    cache_get_user,
    cache_set_chat_pair,
    cache_set_user,
)
from movie_agent.api.db import (
    ChatStatus,
    create_chat,
    create_user,
    get_chat,
    get_user,
    update_chat_status,
)
from movie_agent.api.schemas import (
    ChatRequest,
    ChatResponse,
    ChatStatusRequest,
    ChatStatusResponse,
    HistoryRequest,
    HistoryResponse,
)
from movie_agent.logging.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


# Helper functions for business logic


async def validate_or_create_user(user_id: str | None) -> tuple[str, bool]:
    """
    Validate existing user or create a new one.

    Args:
        user_id: Optional user identifier

    Returns:
        tuple[str, bool]: (user_id, is_new_user)

    Raises:
        HTTPException: If user validation fails
    """
    is_new_user = False
    if not app_module.redis_client:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize redis cache",
        )

    if not user_id:
        # Create new user
        try:
            user_id = await create_user()
            await cache_set_user(app_module.redis_client, user_id)
            is_new_user = True
            logger.info(f"Created new user: {user_id}")

        except Exception as e:
            logger.error(f"Failed to create user: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create user",
            ) from e
    else:
        # Validate existing user
        try:
            # Check cache first
            user_exists = await cache_get_user(app_module.redis_client, user_id)

            if not user_exists:
                # Cache miss - check database
                user = await get_user(user_id)
                if not user:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"User not found: {user_id}",
                    )
                # Update cache
                await cache_set_user(app_module.redis_client, user_id)

            logger.debug(f"Validated existing user: {user_id}")

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to validate user {user_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to validate user",
            ) from e

    return user_id, is_new_user


async def validate_chat_pair(user_id: str, chat_id: str) -> str:
    """
    Validate that (user_id, chat_id) pair exists and chat is active.

    Args:
        user_id: User identifier
        chat_id: Chat identifier

    Returns:
        str: Chat status

    Raises:
        HTTPException: If validation fails
    """
    if not app_module.redis_client:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize redis cache",
        )
    try:
        # Check cache first
        cached_status = await cache_get_chat_pair(
            app_module.redis_client, user_id, chat_id
        )

        if cached_status:
            logger.debug(f"Validated chat pair from cache: ({user_id}, {chat_id})")
            return cached_status

        # Cache miss - check database
        chat = await get_chat(chat_id, user_id)

        if not chat:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat not found or unauthorized: {chat_id}",
            )

        # Update cache
        chat_status_value: str = chat["status"]
        await cache_set_chat_pair(
            app_module.redis_client, user_id, chat_id, chat_status_value
        )
        logger.debug(f"Validated chat pair from database: ({user_id}, {chat_id})")

        return chat_status_value

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to validate chat pair ({user_id}, {chat_id}): {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to validate chat session",
        ) from e


# API Endpoints


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint for movie recommendations.

    Handles user validation, chat session management, and routes
    queries to the movie agent for LLM-powered responses.

    Request validation logic:
    - No user_id, no chat_id: Create both
    - Only user_id: Create chat
    - Only chat_id: Invalid request (user_id required with chat_id)
    - Both user_id and chat_id: Validate pair and check status

    Args:
        request: ChatRequest containing user_id, chat_id, and message

    Returns:
        ChatResponse with user info, chat info, and agent reply

    Raises:
        HTTPException: For validation errors or processing failures
    """
    logger.info(
        f"Received chat request: user={request.user_id}, chat={request.chat_id}"
    )

    is_new_user = False
    is_new_chat = False

    if not app_module.redis_client:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize redis cache",
        )

    # Case 1: No user_id and no chat_id -> create both
    if not request.user_id and not request.chat_id:
        user_id, is_new_user = await validate_or_create_user(None)

        # Create new chat for new user
        try:
            chat_id = await create_chat(user_id)
            await cache_set_chat_pair(
                app_module.redis_client, user_id, chat_id, ChatStatus.ACTIVE.value
            )
            is_new_chat = True
            logger.info(f"Created new chat {chat_id} for new user {user_id}")
        except Exception as e:
            logger.error(f"Failed to create chat for user {user_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create chat session",
            ) from e

    # Case 2: Only user_id -> create chat
    elif request.user_id and not request.chat_id:
        user_id, is_new_user = await validate_or_create_user(request.user_id)

        # Create new chat for existing user
        try:
            chat_id = await create_chat(user_id)
            await cache_set_chat_pair(
                app_module.redis_client, user_id, chat_id, ChatStatus.ACTIVE.value
            )
            is_new_chat = True
            logger.info(f"Created new chat {chat_id} for user {user_id}")
        except Exception as e:
            logger.error(f"Failed to create chat for user {user_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to create chat session",
            ) from e

    # Case 3: Only chat_id -> invalid request
    elif not request.user_id and request.chat_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="user_id is required when chat_id is provided",
        )

    # Case 4: Both user_id and chat_id -> validate pair
    else:
        if request.user_id is None or request.chat_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="user_id and chat_id are both required",
            )
        user_id = request.user_id
        chat_id = request.chat_id

        # Validate user exists
        user_id, is_new_user = await validate_or_create_user(user_id)

        # Validate (user_id, chat_id) pair and check status
        chat_status = await validate_chat_pair(user_id, chat_id)

        if chat_status != ChatStatus.ACTIVE.value:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Chat is not active: {chat_id} (status: {chat_status})",
            )

        logger.debug(f"Validated chat pair: ({user_id}, {chat_id})")

    # Process message with movie agent
    if not app_module.movie_agent:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Movie agent not initialized",
        )

    try:
        logger.info(
            f"Processing message for user {user_id}, chat id {chat_id}: "
            f"{request.message}"
        )
        raw_reply = await app_module.movie_agent.answer(request.message, chat_id)
        # Coerce to str for API response (agent may return list or None)
        if isinstance(raw_reply, list):
            reply = " ".join(str(part) for part in raw_reply)
        else:
            reply = str(raw_reply) if raw_reply is not None else ""
        logger.info(f"Generated reply for chat {chat_id}")
        return ChatResponse(
            user_id=user_id,
            chat_id=chat_id,
            message=request.message,
            reply=reply,
            is_new_user=is_new_user,
            is_new_chat=is_new_chat,
        )

    except Exception as e:
        logger.error(f"Movie agent failed to process message: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate response",
        ) from e


@router.post("/chat/history", response_model=HistoryResponse)
async def get_chat_history(request: HistoryRequest):
    """
    Get conversation history for a chat session.

    Validates that the (user_id, chat_id) pair exists and chat is active,
    then retrieves the conversation history from the agent.

    Args:
        request: HistoryRequest containing user_id and chat_id

    Returns:
        HistoryResponse with conversation history

    Raises:
        HTTPException: If validation fails or history retrieval fails
    """
    logger.info(
        f"Retrieving history for chat {request.chat_id}, user {request.user_id}"
    )

    # Validate (user_id, chat_id) pair
    chat_status = await validate_chat_pair(request.user_id, request.chat_id)

    # Check if chat is active
    if chat_status != ChatStatus.ACTIVE.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot retrieve history: chat is {chat_status}",
        )

    # Retrieve history from agent
    if not app_module.movie_agent:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Movie agent not initialized",
        )

    try:
        history = await app_module.movie_agent.ahistory(request.chat_id)
        logger.info(f"Retrieved history for chat {request.chat_id}")

        return HistoryResponse(
            user_id=request.user_id,
            chat_id=request.chat_id,
            conversation_history=history,
        )

    except Exception as e:
        logger.error(f"Failed to retrieve history for chat {request.chat_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation history",
        ) from e


@router.post("/chat/archive", response_model=ChatStatusResponse)
async def archive_chat(request: ChatStatusRequest):
    """
    Archive a chat session.

    Validates that the (user_id, chat_id) pair exists, then sets
    chat status to 'archived' and invalidates cache.

    Args:
        request: ChatStatusRequest containing user_id and chat_id

    Returns:
        ChatStatusResponse confirming the archived chat

    Raises:
        HTTPException: If validation or archival fails
    """
    logger.info(f"Archiving chat {request.chat_id} for user {request.user_id}")

    if not app_module.redis_client:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize redis cache",
        )

    # Validate (user_id, chat_id) pair exists
    await validate_chat_pair(request.user_id, request.chat_id)

    # Update status to archived
    try:
        success = await update_chat_status(
            request.chat_id, request.user_id, ChatStatus.ARCHIVED
        )

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat not found or unauthorized: {request.chat_id}",
            )

        # Invalidate cache
        await cache_set_chat_pair(
            app_module.redis_client,
            request.user_id,
            request.chat_id,
            ChatStatus.ARCHIVED.value,
        )

        logger.info(f"Successfully archived chat {request.chat_id}")

        return ChatStatusResponse(
            message="Chat archived successfully",
            user_id=request.user_id,
            chat_id=request.chat_id,
            status=ChatStatus.ARCHIVED.value,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to archive chat {request.chat_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to archive chat",
        ) from e


@router.post("/chat/unarchive", response_model=ChatStatusResponse)
async def unarchive_chat(request: ChatStatusRequest):
    """
    Unarchive a chat session.

    Validates that the (user_id, chat_id) pair exists, then sets
    chat status to 'active' and invalidates cache.

    Args:
        request: ChatStatusRequest containing user_id and chat_id

    Returns:
        ChatStatusResponse confirming the unarchived chat

    Raises:
        HTTPException: If validation or unarchival fails
    """
    logger.info(f"Unarchiving chat {request.chat_id} for user {request.user_id}")

    if not app_module.redis_client:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initialize redis cache",
        )

    # Validate (user_id, chat_id) pair exists
    await validate_chat_pair(request.user_id, request.chat_id)

    # Update status to active
    try:
        success = await update_chat_status(
            request.chat_id, request.user_id, ChatStatus.ACTIVE
        )

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat not found or unauthorized: {request.chat_id}",
            )

        # Set user and chat pair in cache
        await cache_set_chat_pair(
            app_module.redis_client,
            request.user_id,
            request.chat_id,
            ChatStatus.ACTIVE.value,
        )

        logger.info(f"Successfully unarchived chat {request.chat_id}")

        return ChatStatusResponse(
            message="Chat unarchived successfully",
            user_id=request.user_id,
            chat_id=request.chat_id,
            status=ChatStatus.ACTIVE.value,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to unarchive chat {request.chat_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to unarchive chat",
        ) from e
