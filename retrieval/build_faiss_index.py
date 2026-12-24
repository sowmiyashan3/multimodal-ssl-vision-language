"""Build a FAISS IVF index over the image embeddings."""
import argparse
import sys
from pathlib import Path

import faiss
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", default=config.VAL_EMBEDDINGS)
    parser.add_argument("--output", default=config.FAISS_INDEX)
    parser.add_argument("--nlist", type=int, default=100, help="number of clusters")
    args = parser.parse_args()

    data = torch.load(args.embeddings, map_location="cpu")
    image_embeds = data["image_embeds"].numpy().astype("float32")
    faiss.normalize_L2(image_embeds)  # inner product now equals cosine similarity

    d = image_embeds.shape[1]
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, args.nlist, faiss.METRIC_INNER_PRODUCT)

    print("Training FAISS index...")
    index.train(image_embeds)
    index.add(image_embeds)
    print("Total vectors in index:", index.ntotal)

    faiss.write_index(index, str(args.output))
    print("Index saved to", args.output)


if __name__ == "__main__":
    main()
