#!/usr/bin/env python3
"""Validate the four-variant, nine-video tracking export."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2


VARIANTS = ("original", "s1", "s1_4", "s1_4_2")
MODIFIED_VARIANTS = ("s1", "s1_4", "s1_4_2")


def video_frames(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return -1
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return frames


def inspect_mot(path: Path, expected_frames: int) -> dict[str, int]:
    rows = 0
    bad_columns = 0
    bad_frames = 0
    frames: set[int] = set()
    identities: set[int] = set()
    frame_identity_counts: defaultdict[tuple[int, int], int] = defaultdict(int)

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows += 1
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 10:
                bad_columns += 1
                continue
            frame = int(float(parts[0]))
            identity = int(float(parts[1]))
            if frame < 1 or frame > expected_frames:
                bad_frames += 1
            frames.add(frame)
            identities.add(identity)
            frame_identity_counts[(frame, identity)] += 1

    duplicates = sum(count - 1 for count in frame_identity_counts.values() if count > 1)
    return {
        "mot_rows": rows,
        "covered_frames": len(frames),
        "unique_ids": len(identities),
        "same_frame_duplicate_rows": duplicates,
        "bad_column_rows": bad_columns,
        "bad_frame_rows": bad_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    videos = sorted(input_dir.glob("*.mp4"), key=lambda path: path.name)
    source_frames = {video.stem: video_frames(video) for video in videos}

    rows: list[dict[str, object]] = []
    errors: list[str] = []

    for variant in VARIANTS:
        for video in videos:
            expected_frames = source_frames[video.stem]
            output_video = output_root / variant / "videos" / video.name
            output_video_frames = video_frames(output_video) if output_video.exists() else -1
            output_video_bytes = output_video.stat().st_size if output_video.exists() else 0
            if output_video_frames != expected_frames:
                errors.append(
                    f"{variant}/{video.name}: output video frames "
                    f"{output_video_frames} != {expected_frames}"
                )

            id_types = ("track_id",)
            if variant in MODIFIED_VARIANTS:
                id_types = ("track_id", "display_id")

            for id_type in id_types:
                mot_path = output_root / variant / "txt" / id_type / f"{video.stem}.txt"
                if not mot_path.exists() or mot_path.stat().st_size == 0:
                    errors.append(f"{variant}/{id_type}/{video.stem}.txt: missing or empty")
                    stats = {
                        "mot_rows": 0,
                        "covered_frames": 0,
                        "unique_ids": 0,
                        "same_frame_duplicate_rows": 0,
                        "bad_column_rows": 0,
                        "bad_frame_rows": 0,
                    }
                else:
                    stats = inspect_mot(mot_path, expected_frames)
                    if stats["bad_column_rows"]:
                        errors.append(f"{mot_path}: non-10-column rows")
                    if stats["bad_frame_rows"]:
                        errors.append(f"{mot_path}: frame indices outside source range")
                    if stats["same_frame_duplicate_rows"]:
                        errors.append(f"{mot_path}: duplicate IDs in the same frame")

                rows.append(
                    {
                        "variant": variant,
                        "video": video.name,
                        "id_type": id_type,
                        "source_frames": expected_frames,
                        "output_video_frames": output_video_frames,
                        "output_video_bytes": output_video_bytes,
                        **stats,
                    }
                )

    csv_path = output_root / "output_validation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    status_path = output_root / "VALIDATION_STATUS.txt"
    with status_path.open("w", encoding="utf-8") as handle:
        handle.write(f"videos={len(videos)}\n")
        handle.write(f"variants={len(VARIANTS)}\n")
        handle.write(f"validation_rows={len(rows)}\n")
        handle.write(f"errors={len(errors)}\n")
        for error in errors:
            handle.write(f"ERROR: {error}\n")

    print(f"videos={len(videos)}")
    print(f"variants={len(VARIANTS)}")
    print(f"validation_rows={len(rows)}")
    print(f"errors={len(errors)}")
    print(f"csv={csv_path}")
    print(f"status={status_path}")
    for error in errors:
        print(f"ERROR: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
