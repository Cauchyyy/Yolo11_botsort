"""Classification and retrieval metrics for fish ReID."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import torch


@torch.no_grad()
def collect_outputs(model, loader, device: torch.device):
    """Collect logits, normalized embeddings, labels, paths, and mean CE loss."""

    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    logits_parts = []
    embedding_parts = []
    label_parts = []
    paths = []
    loss_sum = 0.0
    for images, labels, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, embeddings = model(images)
        loss_sum += float(criterion(logits, labels).item())
        logits_parts.append(logits.cpu().numpy())
        embedding_parts.append(embeddings.cpu().numpy())
        label_parts.append(labels.cpu().numpy())
        paths.extend(batch_paths)
    labels = np.concatenate(label_parts) if label_parts else np.empty((0,), dtype=np.int64)
    logits = np.concatenate(logits_parts) if logits_parts else np.empty((0, 0), dtype=np.float32)
    embeddings = (
        np.concatenate(embedding_parts) if embedding_parts else np.empty((0, 0), dtype=np.float32)
    )
    return logits, embeddings, labels, paths, loss_sum / max(1, len(labels))


def classification_metrics(logits: np.ndarray, labels: np.ndarray, num_classes: int) -> Dict:
    """Compute overall, macro, top-k, per-class accuracy, and confusion matrix."""

    if len(labels) == 0:
        raise ValueError("Cannot evaluate an empty classification split")
    predictions = np.argmax(logits, axis=1)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(labels.tolist(), predictions.tolist()):
        confusion[int(truth), int(prediction)] += 1
    support = confusion.sum(axis=1)
    correct = np.diag(confusion)
    per_class = np.divide(correct, support, out=np.zeros_like(correct, dtype=float), where=support > 0)
    topk = {}
    ordering = np.argsort(-logits, axis=1)
    for k in (1, 5):
        effective_k = min(k, logits.shape[1])
        topk[f"top{k}_accuracy"] = float(
            np.mean(np.any(ordering[:, :effective_k] == labels[:, None], axis=1))
        )
    return {
        "accuracy": float(correct.sum() / support.sum()),
        "macro_accuracy": float(per_class.mean()),
        **topk,
        "num_samples": int(len(labels)),
        "per_class_accuracy": per_class.tolist(),
        "per_class_support": support.astype(int).tolist(),
        "confusion_matrix": confusion.astype(int).tolist(),
    }


def retrieval_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    paths: Sequence[str],
    query_ratio: float = 0.2,
    seed: int = 42,
    ranks=(1, 5, 10),
) -> Dict:
    """Compute cosine-distance mAP and CMC without query self-matches."""

    query_indices = []
    gallery_indices = []
    for pid in sorted(np.unique(labels).tolist()):
        indices = np.flatnonzero(labels == pid).tolist()
        random.Random(seed + int(pid)).shuffle(indices)
        n_query = max(1, int(round(len(indices) * query_ratio)))
        n_query = min(n_query, len(indices) - 1)
        if n_query < 1:
            continue
        query_indices.extend(indices[:n_query])
        gallery_indices.extend(indices[n_query:])
    if not query_indices or not gallery_indices:
        raise ValueError("Retrieval evaluation needs at least two images per identity")

    query_features = embeddings[query_indices]
    gallery_features = embeddings[gallery_indices]
    query_labels = labels[query_indices]
    gallery_labels = labels[gallery_indices]
    query_paths = [paths[index] for index in query_indices]
    gallery_paths = [paths[index] for index in gallery_indices]
    distance = 1.0 - np.matmul(query_features, gallery_features.T)

    average_precisions = []
    rank_hits = {rank: 0 for rank in ranks}
    valid_queries = 0
    for index in range(len(query_indices)):
        order = np.argsort(distance[index])
        order = np.asarray(
            [gallery_index for gallery_index in order if gallery_paths[gallery_index] != query_paths[index]],
            dtype=np.int64,
        )
        matches = (gallery_labels[order] == query_labels[index]).astype(np.int64)
        relevant = int(matches.sum())
        if relevant == 0:
            continue
        valid_queries += 1
        cumulative = np.cumsum(matches)
        precision = cumulative / (np.arange(len(matches)) + 1)
        average_precisions.append(float(np.sum(precision * matches) / relevant))
        for rank in ranks:
            rank_hits[rank] += int(matches[:rank].any())
    if valid_queries == 0:
        raise ValueError("No query identity has a corresponding gallery image")
    return {
        "mAP": float(np.mean(average_precisions)),
        **{f"rank{rank}": float(rank_hits[rank] / valid_queries) for rank in ranks},
        "num_queries": int(len(query_indices)),
        "num_gallery": int(len(gallery_indices)),
        "valid_queries": int(valid_queries),
    }


def save_evaluation_reports(output_dir: str | Path, metrics: Dict, class_to_idx: Dict[str, int]) -> None:
    """Write JSON, per-class CSV, and confusion-matrix CSV reports."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    index_to_class = {index: name for name, index in class_to_idx.items()}
    classification = metrics["classification"]
    with (output / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "class_name", "accuracy", "support"])
        for index, accuracy in enumerate(classification["per_class_accuracy"]):
            writer.writerow(
                [index, index_to_class[index], f"{accuracy:.8f}", classification["per_class_support"][index]]
            )
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        names = [index_to_class[index] for index in range(len(index_to_class))]
        writer.writerow(["true\\pred", *names])
        for name, row in zip(names, classification["confusion_matrix"]):
            writer.writerow([name, *row])
