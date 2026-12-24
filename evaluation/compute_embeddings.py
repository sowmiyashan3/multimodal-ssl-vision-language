"""Encode the validation images and captions with a trained checkpoint."""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config
from multimodal_ssl.dataset import ImageCaptionDataset, build_transform
from multimodal_ssl.model import ImageTextModel
from multimodal_ssl.storage import fetch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(config.MODEL_DIR / "latest.pt"),
                        help="local path or s3:// URI")
    parser.add_argument("--csv", default=config.VAL_CSV)
    parser.add_argument("--image-root", default=config.IMAGE_ROOT)
    parser.add_argument("--output", default=config.VAL_EMBEDDINGS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = ImageCaptionDataset(args.csv, args.image_root, build_transform())
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    tokenizer = BertTokenizer.from_pretrained(config.BERT_NAME)

    model = ImageTextModel()
    ckpt = torch.load(fetch(args.checkpoint, config.MODEL_DIR), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()

    all_img_embeds = []
    all_txt_embeds = []
    with torch.no_grad():
        for images, captions in tqdm(dataloader, desc="Computing embeddings"):
            enc = tokenizer(list(captions), padding=True, truncation=True,
                            max_length=config.MAX_CAPTION_TOKENS, return_tensors="pt").to(DEVICE)
            img_embeds, txt_embeds = model(images.to(DEVICE), enc.input_ids, enc.attention_mask)
            all_img_embeds.append(img_embeds.cpu())
            all_txt_embeds.append(txt_embeds.cpu())

    torch.save({"image_embeds": torch.cat(all_img_embeds),
                "text_embeds": torch.cat(all_txt_embeds)}, args.output)
    print(f"Saved embeddings to {args.output}")


if __name__ == "__main__":
    main()
