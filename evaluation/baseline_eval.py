"""Baseline: retrieval with pretrained ViT and BERT, before any contrastive training."""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm
from transformers import BertModel, BertTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config
from multimodal_ssl.dataset import ImageCaptionDataset, build_transform
from multimodal_ssl.metrics import print_metrics, retrieval_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=config.VAL_CSV)
    parser.add_argument("--image-root", default=config.IMAGE_ROOT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = ImageCaptionDataset(args.csv, args.image_root, build_transform())
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    vit = models.vit_b_16(weights="IMAGENET1K_V1")
    vit.heads = torch.nn.Identity()  # remove classifier
    vit.to(DEVICE).eval()

    tokenizer = BertTokenizer.from_pretrained(config.BERT_NAME)
    bert = BertModel.from_pretrained(config.BERT_NAME).to(DEVICE).eval()

    all_img_embeds = []
    all_txt_embeds = []
    with torch.no_grad():
        for images, captions in tqdm(dataloader, desc="Computing embeddings"):
            all_img_embeds.append(F.normalize(vit(images.to(DEVICE)), dim=-1).cpu())

            enc = tokenizer(list(captions), padding=True, truncation=True,
                            max_length=config.MAX_CAPTION_TOKENS, return_tensors="pt").to(DEVICE)
            cls = bert(input_ids=enc.input_ids,
                       attention_mask=enc.attention_mask).last_hidden_state[:, 0, :]
            all_txt_embeds.append(F.normalize(cls, dim=-1).cpu())

    metrics = retrieval_metrics(torch.cat(all_txt_embeds), torch.cat(all_img_embeds))
    print_metrics("ViT+BERT baseline, caption to image:", metrics)


if __name__ == "__main__":
    main()
