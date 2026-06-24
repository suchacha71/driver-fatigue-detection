import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.dataset import ImageManifestDataset
from src.data.transforms import build_eval_transform, build_train_transform
from src.models.classifier import build_classifier
from src.utils.config import ensure_dir, load_yaml
from src.utils.seed import seed_everything


def build_sampler(manifest_path: str, split: str):
    df = pd.read_csv(manifest_path)
    df = df[df["split"] == split]
    class_counts = df["label"].value_counts().to_dict()
    weights = df["label"].map(lambda label: 1.0 / class_counts[label]).to_numpy()
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    losses = []
    preds = []
    labels = []

    for images, targets in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)

        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        losses.append(loss.item())
        preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
        labels.extend(targets.detach().cpu().tolist())

    return {
        "loss": sum(losses) / len(losses),
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train image state classifier.")
    parser.add_argument("--config", default="configs/eye_mobilenet.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = cfg["data"]["manifest"]
    image_size = cfg["data"]["image_size"]
    train_dataset = ImageManifestDataset(manifest, "train", build_train_transform(image_size))
    val_dataset = ImageManifestDataset(manifest, "val", build_eval_transform(image_size))

    sampler = build_sampler(manifest, "train") if cfg["train"]["use_class_weights"] else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["train"]["batch_size"],
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=cfg["data"]["num_workers"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = build_classifier(
        cfg["train"]["model_name"],
        cfg["num_classes"],
        cfg["train"]["pretrained"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["learning_rate"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    checkpoint_dir = ensure_dir(cfg["outputs"]["checkpoint_dir"])
    report_dir = ensure_dir(cfg["outputs"]["report_dir"])
    best_f1 = -1.0
    stale_epochs = 0
    history = []

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_metrics["macro_f1"])

        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "class_names": cfg["class_names"],
                    "val_macro_f1": best_f1,
                },
                checkpoint_dir / f"{cfg['task_name']}_best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= cfg["train"]["patience"]:
                print("Early stopping triggered.")
                break

    pd.DataFrame(history).to_csv(report_dir / f"{cfg['task_name']}_history.csv", index=False)


if __name__ == "__main__":
    main()

