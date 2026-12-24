"""Paths and settings for the project.

Images, checkpoints and logs live under /data/ssl-project on the EC2 instance.
Any default can be overridden with the environment variable named next to it.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env_name, default):
    return Path(os.environ.get(env_name, default))


# ---------------- S3 ----------------
S3_BUCKET = os.environ.get("SSL_S3_BUCKET", "sowmi-ssl-project-images")
S3_MODEL_PREFIX = os.environ.get("SSL_S3_MODEL_PREFIX", "models")
S3_TRAIN_CSV_KEY = "resized_224/cc_1m_split_train.csv"
S3_IMAGE_PREFIXES = {
    "train": "train/resized_224/",
    "val": "val/resized_224/",
}

# ---------------- Data, checkpoints and logs ----------------
DATA_ROOT = _path("SSL_DATA_ROOT", "/data/ssl-project")
TRAIN_CSV = _path("SSL_TRAIN_CSV", DATA_ROOT / "data" / "cc_1m_split_train.csv")
IMAGE_ROOT = _path("SSL_IMAGE_ROOT", DATA_ROOT / "data" / "images")
MODEL_DIR = _path("SSL_MODEL_DIR", DATA_ROOT / "models")
LOG_FILE = _path("SSL_LOG_FILE", DATA_ROOT / "logs" / "train.log")

# ---------------- Files kept in the repository ----------------
VAL_CSV = PROJECT_ROOT / "data" / "cc_1m_split_val.csv"
VAL_EMBEDDINGS = PROJECT_ROOT / "data" / "val_embeddings.pt"
FAISS_INDEX = PROJECT_ROOT / "retrieval" / "faiss.index"

# ---------------- Text encoder ----------------
BERT_NAME = "bert-base-uncased"
MAX_CAPTION_TOKENS = 64
