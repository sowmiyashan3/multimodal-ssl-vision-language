"""Download the training CSV and the images from S3, skipping files that already exist."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config


def download(s3, key, local_path):
    """Download one object. Returns its size in bytes, or 0 if it was already there."""
    if local_path.exists():
        return 0
    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(config.S3_BUCKET, key, str(local_path))
    return local_path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val", "all"], default="train")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()

    s3 = boto3.client("s3", config=Config(max_pool_connections=args.threads))
    splits = ["train", "val"] if args.split == "all" else [args.split]

    if "train" in splits:
        download(s3, config.S3_TRAIN_CSV_KEY, config.TRAIN_CSV)
        print(f"Training CSV is at {config.TRAIN_CSV}")

    num_files = 0
    total_bytes = 0
    paginator = s3.get_paginator("list_objects_v2")
    with ThreadPoolExecutor(args.threads) as pool, tqdm(desc="Images", unit="img") as progress:
        for split in splits:
            for page in paginator.paginate(Bucket=config.S3_BUCKET,
                                           Prefix=config.S3_IMAGE_PREFIXES[split]):
                keys = [obj["Key"] for obj in page.get("Contents", [])
                        if not obj["Key"].endswith("/")]  # skip folders
                for size in pool.map(lambda key: download(s3, key, config.IMAGE_ROOT / key), keys):
                    num_files += size > 0
                    total_bytes += size
                    progress.update()

    print(f"Downloaded {num_files} new images ({total_bytes / 1024**2:.2f} MB)")


if __name__ == "__main__":
    main()
