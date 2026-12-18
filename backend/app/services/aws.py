from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from app.core.config import get_settings


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@lru_cache
def get_s3_client():
    settings = get_settings()
    return boto3.client(
        "s3",
        region_name=settings.aws_region,
        config=Config(signature_version="s3v4"),
    )


@lru_cache
def get_dynamodb_table():
    settings = get_settings()
    dynamodb = boto3.resource("dynamodb", region_name=settings.aws_region)
    return dynamodb.Table(settings.dynamodb_table)


def create_presigned_upload_url(
    s3_key: str,
    content_type: str = "video/mp4",
    expires_in: int = 900,
) -> str:
    settings = get_settings()
    s3_client = get_s3_client()
    return s3_client.generate_presigned_url(
        ClientMethod="put_object",
        Params={
            "Bucket": settings.s3_bucket,
            "Key": s3_key,
            "ContentType": content_type,
        },
        ExpiresIn=expires_in,
    )


def download_s3_object(s3_key: str, destination_path: str | Path) -> Path:
    """Download an object from the configured S3 bucket to a local file path."""
    settings = get_settings()
    s3_client = get_s3_client()
    dst = Path(destination_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    s3_client.download_file(settings.s3_bucket, s3_key, str(dst))
    return dst


def create_job_record(
    job_id: str,
    s3_key: str,
    filename: str,
    content_type: str,
) -> dict[str, Any]:
    settings = get_settings()
    table = get_dynamodb_table()
    now = _utc_now_iso()

    item: dict[str, Any] = {
        "job_id": job_id,
        "status": "UPLOADED",
        "s3_bucket": settings.s3_bucket,
        "s3_key": s3_key,
        "filename": filename,
        "content_type": content_type,
        "created_at": now,
        "updated_at": now,
        "recipe": None,
        "error": None,
    }
    table.put_item(Item=item)
    return item


def get_job_record(job_id: str) -> dict[str, Any] | None:
    table = get_dynamodb_table()
    response = table.get_item(Key={"job_id": job_id})
    return response.get("Item")


def update_job_status(
    job_id: str,
    status: str,
    *,
    recipe: dict[str, Any] | None = None,
    language_detection: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    table = get_dynamodb_table()
    now = _utc_now_iso()

    update_expr_parts = ["#status = :status", "updated_at = :updated_at"]
    expr_attr_names = {"#status": "status"}
    expr_attr_values: dict[str, Any] = {
        ":status": status,
        ":updated_at": now,
    }

    if recipe is not None:
        update_expr_parts.append("recipe = :recipe")
        expr_attr_values[":recipe"] = recipe

    if language_detection is not None:
        update_expr_parts.append("language_detection = :language_detection")
        expr_attr_values[":language_detection"] = language_detection

    if error is not None:
        update_expr_parts.append("#error = :error")
        expr_attr_names["#error"] = "error"
        expr_attr_values[":error"] = error

    response = table.update_item(
        Key={"job_id": job_id},
        UpdateExpression="SET " + ", ".join(update_expr_parts),
        ExpressionAttributeNames=expr_attr_names,
        ExpressionAttributeValues=expr_attr_values,
        ReturnValues="ALL_NEW",
    )
    return response["Attributes"]
