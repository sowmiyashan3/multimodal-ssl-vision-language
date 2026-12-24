"""Keep only the validation rows whose image has been downloaded."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=config.VAL_CSV)
    parser.add_argument("--image-root", default=config.IMAGE_ROOT)
    parser.add_argument("--output", default=config.VAL_CSV.with_name("cc_1m_split_val_clean.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    image_root = Path(args.image_root)
    exists = [(image_root / key).exists() for key in df["s3_key"]]
    df_clean = df[exists].reset_index(drop=True)

    df_clean.to_csv(args.output, index=False)
    print(f"Cleaned CSV saved to {args.output}")
    print(f"{len(df_clean)} images available out of {len(df)}")


if __name__ == "__main__":
    main()
