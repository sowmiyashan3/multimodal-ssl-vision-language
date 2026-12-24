"""Train the dual-encoder model with a contrastive loss."""
import argparse
import os
import sys
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import BertTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config
from multimodal_ssl.dataset import ImageCaptionDataset, build_transform
from multimodal_ssl.losses import contrastive_loss
from multimodal_ssl.model import ImageTextModel
from multimodal_ssl.storage import upload_file

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOG_EVERY = 1000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--limit", type=int, help="use only the first N pairs, for a quick check")
    parser.add_argument("--no-upload", action="store_true", help="keep checkpoints local")
    return parser.parse_args()


def log(message):
    tqdm.write(message)
    with open(config.LOG_FILE, "a") as f:
        f.write(message + "\n")


def save_checkpoint(state, path):
    # Write to a temporary file first so an interruption never leaves a broken checkpoint
    tmp_path = path.with_suffix(".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def upload_checkpoints(paths):
    for path in paths:
        try:
            log(f"Uploaded {upload_file(path, config.S3_BUCKET, config.S3_MODEL_PREFIX)}")
        except Exception as error:  # an S3 problem should not end a long training run
            log(f"WARNING: could not upload {path}: {error}")


def main():
    args = parse_args()
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    if DEVICE == "cuda":
        log(f"Training on {torch.cuda.get_device_name()}")
    else:
        log("WARNING: no GPU found, training on the CPU will be very slow")

    # ---------------- DATA ----------------
    tokenizer = BertTokenizer.from_pretrained(config.BERT_NAME)
    dataset = ImageCaptionDataset(config.TRAIN_CSV, config.IMAGE_ROOT, build_transform())
    if args.limit:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=DEVICE == "cuda")

    # ---------------- MODEL ----------------
    model = ImageTextModel().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # ---------------- RESUME ----------------
    start_epoch = 0
    latest_ckpt = config.MODEL_DIR / "latest.pt"
    if latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        log(f"Resuming from epoch {start_epoch}")
        if start_epoch >= args.epochs:
            log(f"Nothing to train: {latest_ckpt} already finished {start_epoch} epochs")

    # ---------------- TRAIN ----------------
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0

        for step, (images, captions) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}"), 1):
            images = images.to(DEVICE, non_blocking=True)
            enc = tokenizer(list(captions), padding=True, truncation=True,
                            max_length=config.MAX_CAPTION_TOKENS, return_tensors="pt").to(DEVICE)

            optimizer.zero_grad()
            img_embeds, txt_embeds = model(images, enc.input_ids, enc.attention_mask)
            loss = contrastive_loss(img_embeds, txt_embeds, model.logit_scale)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            if step % LOG_EVERY == 0:
                log(f"Epoch {epoch}, Step {step}, Loss: {total_loss / step:.4f}")

        log(f"Epoch {epoch} finished, Loss: {total_loss / len(dataloader):.4f}")

        # Save a checkpoint after each epoch
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}
        epoch_ckpt = config.MODEL_DIR / f"model_epoch_{epoch}.pt"
        save_checkpoint(state, epoch_ckpt)
        save_checkpoint(state, latest_ckpt)

        if not args.no_upload:
            upload_checkpoints([epoch_ckpt, latest_ckpt])


if __name__ == "__main__":
    main()
