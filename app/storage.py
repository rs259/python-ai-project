import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
import boto3
from botocore.exceptions import ClientError


R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
R2_ENDPOINT = (os.getenv("R2_ENDPOINT") or "").strip().strip('"').strip("'").rstrip("/")
R2_ACCESS_KEY_ID = (os.getenv("R2_ACCESS_KEY_ID") or "").strip()
R2_SECRET_ACCESS_KEY = (os.getenv("R2_SECRET_ACCESS_KEY") or "").strip()


def is_r2_configured() -> bool:
    return all([
        R2_BUCKET_NAME,
        R2_ENDPOINT,
        R2_ACCESS_KEY_ID,
        R2_SECRET_ACCESS_KEY,
    ])


def get_r2_client():
    if not is_r2_configured():
        return None

    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        region_name="auto",
    )


def upload_file_to_r2(local_path: str, object_key: str) -> bool:
    client = get_r2_client()

    if client is None:
        return False

    try:
        client.upload_file(local_path, R2_BUCKET_NAME, object_key)
        return True
    except ClientError as error:
        raise RuntimeError(f"R2 upload failed: {error}") from error


def download_file_from_r2(object_key: str, local_path: str) -> bool:
    client = get_r2_client()

    if client is None:
        return False

    try:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        client.download_file(R2_BUCKET_NAME, object_key, local_path)
        return True
    except ClientError as error:
        raise RuntimeError(f"R2 download failed: {error}") from error


def delete_file_from_r2(object_key: str) -> bool:
    client = get_r2_client()

    if client is None:
        return False

    try:
        client.delete_object(Bucket=R2_BUCKET_NAME, Key=object_key)
        return True
    except ClientError as error:
        raise RuntimeError(f"R2 delete failed: {error}") from error


def file_exists_in_r2(object_key: str) -> bool:
    client = get_r2_client()

    if client is None:
        return False

    try:
        client.head_object(Bucket=R2_BUCKET_NAME, Key=object_key)
        return True
    except ClientError as error:
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
            return False
        raise RuntimeError(f"R2 check failed: {error}") from error
