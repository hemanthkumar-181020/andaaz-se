import asyncio
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.aws import (
    create_job_record,
    create_presigned_upload_url,
    download_s3_object,
    get_job_record,
    update_job_status,
)
from app.services.language import get_language_detector

router = APIRouter(prefix="/jobs", tags=["jobs"])


class UploadUrlRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255, examples=["halwa.mp4"])
    content_type: str = Field(default="video/mp4", examples=["video/mp4"])


class UploadUrlResponse(BaseModel):
    job_id: str
    s3_key: str
    upload_url: str
    status: str


class StartJobResponse(BaseModel):
    job_id: str
    status: str


def run_language_detection_for_s3_key(s3_key: str) -> dict[str, Any]:
    """Download an uploaded S3 video to a temp workspace and detect spoken languages."""
    suffix = Path(s3_key).suffix or ".mp4"
    with tempfile.TemporaryDirectory(prefix="andaaz_job_lid_") as tmp_dir:
        local_video = Path(tmp_dir) / f"source{suffix}"
        download_s3_object(s3_key, local_video)
        result = get_language_detector().detect_segments(local_video)
        return result.model_dump()


async def _run_stub_pipeline(job_id: str) -> None:
    try:
        update_job_status(job_id, "PROCESSING")
        settings = get_settings()
        language_detection: dict[str, Any] | None = None

        if settings.language_job_integration_enabled:
            record = get_job_record(job_id)
            if record and record.get("s3_key"):
                language_detection = await asyncio.to_thread(
                    run_language_detection_for_s3_key,
                    str(record["s3_key"]),
                )
        else:
            await asyncio.sleep(2)

        stub_recipe = {
            "title": "Sample Recipe (Pipeline Stub)",
            "notes": "Upload & polling pipeline verified. AI extraction connects next.",
            "steps": [],
        }
        update_job_status(
            job_id,
            "DONE",
            recipe=stub_recipe,
            language_detection=language_detection,
        )
    except Exception as exc:
        update_job_status(job_id, "FAILED", error=str(exc))


@router.post(
    "/upload-url",
    response_model=UploadUrlResponse,
    status_code=status.HTTP_201_CREATED,
)
def request_upload_url(payload: UploadUrlRequest) -> UploadUrlResponse:
    job_id = str(uuid4())
    ext = Path(payload.filename).suffix.lower() or ".mp4"
    s3_key = f"uploads/{job_id}/source{ext}"

    upload_url = create_presigned_upload_url(
        s3_key=s3_key,
        content_type=payload.content_type,
    )
    record = create_job_record(
        job_id=job_id,
        s3_key=s3_key,
        filename=payload.filename,
        content_type=payload.content_type,
    )
    return UploadUrlResponse(
        job_id=job_id,
        s3_key=s3_key,
        upload_url=upload_url,
        status=record["status"],
    )


@router.post("/{job_id}/start", response_model=StartJobResponse)
def start_job(job_id: str, background_tasks: BackgroundTasks) -> StartJobResponse:
    record = get_job_record(job_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found")
    background_tasks.add_task(_run_stub_pipeline, job_id)
    return StartJobResponse(job_id=job_id, status="PROCESSING")


@router.get("/{job_id}")
def get_job(job_id: str) -> dict:
    record = get_job_record(job_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found")
    return record
