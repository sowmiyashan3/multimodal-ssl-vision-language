"""S3 helpers. Credentials come from the IAM role attached to the EC2 instance."""
from pathlib import Path
from urllib.parse import urlparse

import boto3


def upload_file(local_path, bucket, prefix):
    key = f"{prefix.strip('/')}/{Path(local_path).name}"
    boto3.client("s3").upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def fetch(path, cache_dir):
    """Return a local path, downloading first if path is an s3:// URI."""
    if not str(path).startswith("s3://"):
        return Path(path)
    uri = urlparse(str(path))
    local_path = Path(cache_dir) / uri.netloc / uri.path.lstrip("/")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path} ...")
    boto3.client("s3").download_file(uri.netloc, uri.path.lstrip("/"), str(local_path))
    return local_path
