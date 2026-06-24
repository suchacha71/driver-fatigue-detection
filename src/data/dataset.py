from pathlib import Path

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset


class ImageManifestDataset(Dataset):
    def __init__(self, manifest_path: str | Path, split: str, transform=None):
        self.df = pd.read_csv(manifest_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples found for split={split}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = cv2.imread(row["path"])
        if image is None:
            raise FileNotFoundError(row["path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return image, label

