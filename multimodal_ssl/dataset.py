"""Image-caption dataset shared by training and evaluation."""
import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_transform():
    """Resize to 224x224 and normalize with ImageNet statistics."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class ImageCaptionDataset(Dataset):
    def __init__(self, csv_file, image_root, transform=None):
        """
        Args:
            csv_file (str): Path to CSV with columns: s3_key, caption and, optionally, local_path
            image_root (str): Folder that mirrors the S3 bucket, so images are at image_root/s3_key
            transform (callable, optional): Optional transform to be applied on an image
        """
        self.df = pd.read_csv(csv_file)
        self.image_root = str(image_root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _image_path(self, row):
        # local_path is only valid on the machine that wrote the CSV,
        # so fall back to the S3 layout when it does not exist here.
        local_path = row.get("local_path")
        if isinstance(local_path, str) and os.path.exists(local_path):
            return local_path
        if "s3_key" in row:
            return os.path.join(self.image_root, row["s3_key"])
        raise FileNotFoundError(f"Image not found: {local_path}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self._image_path(row)).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, row["caption"]
