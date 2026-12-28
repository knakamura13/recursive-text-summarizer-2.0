from fastapi import APIRouter

from summarizer_web.api.v1 import (
    activity,
    anthropic,
    documents,
    exports,
    health,
    llamacpp,
    ollama,
    openrouter,
    preflight,
    run_views,
    runs,
    settings,
    sources,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(settings.router)
api_router.include_router(ollama.router)
api_router.include_router(llamacpp.router)
api_router.include_router(openrouter.router)
api_router.include_router(anthropic.router)
api_router.include_router(documents.router)
api_router.include_router(sources.router)
api_router.include_router(preflight.router)
api_router.include_router(runs.router)
api_router.include_router(run_views.router)
api_router.include_router(exports.router)
api_router.include_router(activity.router)
