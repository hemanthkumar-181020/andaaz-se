from fastapi import APIRouter

from app.api.v1 import jobs
from app.core.config import get_settings

router = APIRouter(tags=["v1"])
router.include_router(jobs.router)


@router.get("/status")
def get_status() -> dict[str, str]:
    """Return versioned API service metadata."""
    settings = get_settings()
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "status": "ok",
    }
