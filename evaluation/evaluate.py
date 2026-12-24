"""Measure retrieval quality and brute-force search latency on the saved embeddings."""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config
from multimodal_ssl.metrics import print_metrics, retrieval_metrics


def measure_latency(queries, items, num_queries=100, k=10):
    """Average seconds to score one query against every item and take the top k."""
    start = time.perf_counter()
    for query in queries[:num_queries]:
        (items @ query).topk(k)
    return (time.perf_counter() - start) / min(num_queries, len(queries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", default=config.VAL_EMBEDDINGS)
    args = parser.parse_args()

    data = torch.load(args.embeddings, map_location="cpu")
    img_embeds = F.normalize(data["image_embeds"], dim=1)
    txt_embeds = F.normalize(data["text_embeds"], dim=1)

    print_metrics("Image to caption:", retrieval_metrics(img_embeds, txt_embeds))
    print_metrics("Caption to image:", retrieval_metrics(txt_embeds, img_embeds))

    latency = measure_latency(txt_embeds, img_embeds)
    print(f"Latency per query (flat brute-force): {latency * 1000:.4f} ms")


if __name__ == "__main__":
    main()
