#!/usr/bin/env python3
"""Evaluate classification accuracy and ReID retrieval metrics from one checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from unified_reid.checkpoint import load_checkpoint
from unified_reid.data import FishReIDDataset, build_transforms, load_split_manifest
from unified_reid.metrics import (
    classification_metrics,
    collect_outputs,
    retrieval_metrics,
    save_evaluation_reports,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--data-dir", default=None, help="Optional relocated dataset root")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device="cpu")
    metadata = checkpoint["metadata"]
    manifest = args.manifest or metadata.get("split_manifest")
    if not manifest:
        manifest = str(Path(args.checkpoint).with_name("split_manifest.json"))
    splits, class_to_idx, manifest_payload = load_split_manifest(manifest, args.data_dir)
    loader = DataLoader(
        FishReIDDataset(splits[args.split], transform=build_transforms(False)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    model = model.to(device)
    logits, embeddings, labels, paths, loss = collect_outputs(model, loader, device)
    classification = classification_metrics(logits, labels, len(class_to_idx))
    retrieval = retrieval_metrics(embeddings, labels, paths, seed=args.seed)
    metrics = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "backbone": metadata["backbone"],
        "split": args.split,
        "split_mode": manifest_payload["split_mode"],
        "loss": loss,
        "classification": classification,
        "retrieval": retrieval,
    }
    output_dir = Path(args.output_dir or Path(args.checkpoint).parent / f"evaluation_{args.split}")
    save_evaluation_reports(output_dir, metrics, class_to_idx)

    print("=== Classification ===")
    print(f"Samples:        {classification['num_samples']}")
    print(f"Accuracy:       {classification['accuracy']:.6f}")
    print(f"Macro accuracy: {classification['macro_accuracy']:.6f}")
    print(f"Top-5 accuracy: {classification['top5_accuracy']:.6f}")
    for name, index in sorted(class_to_idx.items(), key=lambda item: item[1]):
        print(
            f"  {name}: {classification['per_class_accuracy'][index]:.6f} "
            f"(n={classification['per_class_support'][index]})"
        )
    print("=== Retrieval ===")
    print(f"mAP:     {retrieval['mAP']:.6f}")
    print(f"Rank-1:  {retrieval['rank1']:.6f}")
    print(f"Rank-5:  {retrieval['rank5']:.6f}")
    print(f"Rank-10: {retrieval['rank10']:.6f}")
    print(f"Reports: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
