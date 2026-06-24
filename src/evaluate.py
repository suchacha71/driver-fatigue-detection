import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import ImageManifestDataset
from src.data.transforms import build_eval_transform
from src.models.classifier import build_classifier
from src.utils.config import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained classifier.")
    parser.add_argument("--config", default="configs/eye_mobilenet.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/eye_state_best.pt")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ImageManifestDataset(
        cfg["data"]["manifest"],
        args.split,
        build_eval_transform(cfg["data"]["image_size"]),
    )
    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False)

    model = build_classifier(cfg["train"]["model_name"], cfg["num_classes"], pretrained=False)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    preds = []
    labels = []
    with torch.no_grad():
        for images, targets in tqdm(loader):
            logits = model(images.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(targets.tolist())

    report = classification_report(
        labels,
        preds,
        target_names=cfg["class_names"],
        output_dict=True,
        zero_division=0,
    )
    report_dir = ensure_dir(cfg["outputs"]["report_dir"])
    with (report_dir / f"{cfg['task_name']}_{args.split}_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=cfg["class_names"], yticklabels=cfg["class_names"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(report_dir / f"{cfg['task_name']}_{args.split}_confusion_matrix.png", dpi=180)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

