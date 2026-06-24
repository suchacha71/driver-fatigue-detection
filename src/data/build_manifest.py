import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(data_root: Path, class_names: list[str]) -> pd.DataFrame:
    rows = []
    for label, class_name in enumerate(class_names):
        class_dir = data_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for path in class_dir.rglob("*"):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                rows.append(
                    {
                        "path": str(path.resolve()),
                        "label": label,
                        "class_name": class_name,
                    }
                )

    if not rows:
        raise RuntimeError(f"No images found under {data_root}")
    return pd.DataFrame(rows)


def add_splits(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int) -> pd.DataFrame:
    train_df, temp_df = train_test_split(
        df,
        test_size=val_ratio + test_ratio,
        stratify=df["label"],
        random_state=seed,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    return pd.concat([train_df, val_df, test_df], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build image classification manifest.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = collect_images(args.data_root, args.classes)
    df = add_splits(df, args.val_ratio, args.test_ratio, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Saved {len(df)} samples to {args.output}")
    print(df.groupby(["split", "class_name"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()

