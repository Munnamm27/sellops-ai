"""Gateway service: receives chat messages from every channel and sends the agent's replies back."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gateway.config import settings
from gateway.webhook import webhook_router

app = FastAPI(title="SellOps AI gateway", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health_check")
def health_check():
    return {"status": "ok"}


app.include_router(webhook_router)
