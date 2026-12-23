import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.api import router


def get_allowed_origins() -> list[str]:
    configured_origins = os.getenv("WEBMIND_CORS_ORIGINS")
    if configured_origins is None:
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
        ]
    return [origin.strip() for origin in configured_origins.split(",") if origin.strip()]


app = FastAPI(
    title="WebMind AI API",
    description="Website crawling, grounded retrieval, and website-specific chat API for WebMind AI.",
    version="0.7.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router)
