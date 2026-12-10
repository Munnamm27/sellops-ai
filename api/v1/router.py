from fastapi import APIRouter

from api.v1.chat.route import chat_router

v1_router = APIRouter(prefix="/api/v1")
v1_router.include_router(chat_router)
