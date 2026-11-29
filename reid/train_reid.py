#!/usr/bin/env python3
"""Frozen-protocol ReID classifier trainer: pure cross-entropy, no PK sampling, no triplet loss."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from unified_reid.checkpoint import export_torchscript, save_checkpoint
from unified_reid.data import (
    FishReIDDataset,
    build_transforms,
    create_split_manifest,
    load_split_manifest,
    seed_worker,
)
from unified_reid.metrics import classification_metrics, collect_outputs, retrieval_metrics
from unified_reid.models import SUPPORTED_BACKBONES, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(samples, transform, batch_size, workers, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        FishReIDDataset(samples, transform=transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=workers > 0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=SUPPORTED_BACKBONES)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", default=None, help="Shared split manifest reused by every backbone")
    parser.add_argument("--split-mode", choices=("group", "random"), default="random")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        manifest_path = output_dir / "split_manifest.json"
        shutil.copyfile(args.manifest, manifest_path)
        splits, class_to_idx, manifest_payload = load_split_manifest(manifest_path, args.data_dir)
        effective_split_mode = manifest_payload.get("split_mode", args.split_mode)
    else:
        manifest_path = output_dir / "split_manifest.json"
        splits, class_to_idx = create_split_manifest(
            args.data_dir,
            manifest_path,
            split_mode=args.split_mode,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        effective_split_mode = args.split_mode

    print("Split sizes:", {name: len(values) for name, values in splits.items()}, flush=True)
    print("Classes:", class_to_idx, flush=True)

    train_loader = make_loader(
        splits["train"], build_transforms(True), args.batch_size, args.workers, True, args.seed
    )
    has_validation = bool(splits["val"])
    val_loader = (
        make_loader(
            splits["val"], build_transforms(False), args.batch_size, args.workers, False, args.seed
        )
        if has_validation
        else None
    )
    model = build_model(
        args.backbone,
        len(class_to_idx),
        feature_dim=args.feature_dim,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    epochs = 2 if args.smoke_test else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    metadata = {
        "backbone": args.backbone,
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "feature_dim": args.feature_dim,
        "dropout": args.dropout,
        "image_size": [256, 128],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "split_mode": effective_split_mode,
        "split_manifest": str(manifest_path),
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "checkpoint_selection": "val_accuracy" if has_validation else "train_loss",
        "loss": "CrossEntropyLoss(label_smoothing=0.1); no PK sampling, no triplet loss",
        "label_base": 0,
    }
    history_path = output_dir / "history.csv"
    best_score = float("-inf")
    best_value = None
    best_epoch = None
    stale_epochs = 0
    history_rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for batch_index, (images, labels, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, _ = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * len(labels)
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_total += len(labels)
            if args.smoke_test:
                break
        scheduler.step()

        train_loss = train_loss_sum / max(1, train_total)
        train_accuracy = train_correct / max(1, train_total)
        if val_loader is not None:
            val_logits, val_embeddings, val_labels, val_paths, val_loss = collect_outputs(
                model, val_loader, device
            )
            classification = classification_metrics(val_logits, val_labels, len(class_to_idx))
            retrieval = retrieval_metrics(val_embeddings, val_labels, val_paths, seed=args.seed)
            epoch_metrics = {
                "val_loss": val_loss,
                "classification": classification,
                "retrieval": retrieval,
            }
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": classification["accuracy"],
                "val_macro_accuracy": classification["macro_accuracy"],
                "val_map": retrieval["mAP"],
                "val_rank1": retrieval["rank1"],
                "lr": optimizer.param_groups[0]["lr"],
            }
            selection_name = "val_accuracy"
            selection_value = classification["accuracy"]
            selection_score = selection_value
        else:
            epoch_metrics = {
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "selection_metric": "train_loss",
            }
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": float("nan"),
                "val_accuracy": float("nan"),
                "val_macro_accuracy": float("nan"),
                "val_map": float("nan"),
                "val_rank1": float("nan"),
                "lr": optimizer.param_groups[0]["lr"],
            }
            selection_name = "train_loss"
            selection_value = train_loss
            selection_score = -train_loss
        history_rows.append(row)
        if val_loader is not None:
            print(
                f"Epoch {epoch:03d}/{epochs}: train_loss={train_loss:.4f} "
                f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} "
                f"val_acc={classification['accuracy']:.4f} "
                f"val_macro={classification['macro_accuracy']:.4f} "
                f"mAP={retrieval['mAP']:.4f} Rank-1={retrieval['rank1']:.4f}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:03d}/{epochs}: train_loss={train_loss:.4f} "
                f"train_acc={train_accuracy:.4f} (two-way split)",
                flush=True,
            )

        if selection_score > best_score:
            best_score = selection_score
            best_value = selection_value
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(output_dir / "best.pth", model, optimizer, epoch, epoch_metrics, metadata)
            export_torchscript(model, output_dir / f"resnet50_fish_{args.backbone}.torchscript")
            print(f"Saved new best checkpoint ({selection_name}={selection_value:.4f})", flush=True)
        else:
            stale_epochs += 1

        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(history_rows)
        if not args.smoke_test and stale_epochs >= args.patience:
            print(f"Early stopping after {stale_epochs} epochs without improvement", flush=True)
            break

    run_config = {
        "backbone": args.backbone,
        "data_dir": args.data_dir,
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "split_mode": effective_split_mode,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_value,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "feature_dim": args.feature_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "seed": args.seed,
        "pretrained": not args.no_pretrained,
        "loss": "CrossEntropyLoss(label_smoothing=0.1)",
        "sampler": "plain shuffled DataLoader (no PK sampling)",
        "triplet": "disabled",
        "selection": "val_accuracy",
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Best {selection_name}: {best_value:.6f}", flush=True)
    print(f"Checkpoint: {output_dir / 'best.pth'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
