#!/usr/bin/env python3
"""Run the repository's unmodified canonical BoT-SORT and export MOT files."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".flv"}
PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.trackers.bot_sort import BOTSORT  # noqa: E402


def list_videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            (
                path
                for path in input_path.iterdir()
                if path.is_file() and path.suffix.lower() in VIDEO_EXTS
            ),
            key=lambda path: path.name,
        )
    return []


def load_tracker_args(config_path: Path, args: argparse.Namespace) -> SimpleNamespace:
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    overrides = {
        "track_high_thresh": args.track_high_thresh,
        "track_low_thresh": args.track_low_thresh,
        "new_track_thresh": args.new_track_thresh,
        "track_buffer": args.track_buffer,
        "match_thresh": args.match_thresh,
        "gmc_method": args.gmc_method,
        "proximity_thresh": args.proximity_thresh,
        "appearance_thresh": args.appearance_thresh,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value

    config["fuse_score"] = bool(args.fuse_score)
    # This is the untouched repository baseline. Its canonical BOTSORT class has
    # no external fish ReID encoder, so semantic display IDs are not produced.
    config["with_reid"] = False
    return SimpleNamespace(**config)


def draw_tracks(frame: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    output = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = map(int, track[:4])
        track_id = int(track[4])
        score = float(track[5])
        color = (
            (track_id * 37) % 255,
            (track_id * 91) % 255,
            (track_id * 53) % 255,
        )
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output,
            f"Track:{track_id} {score:.2f}",
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run unmodified canonical BoT-SORT with complete MOT export"
    )
    parser.add_argument("--input", required=True, help="Input video or directory")
    parser.add_argument("--out_dir", required=True, help="Output root")
    parser.add_argument("--weights", required=True, help="YOLO detector weights")
    parser.add_argument(
        "--tracker_cfg",
        default=str(PROJECT_ROOT / "ultralytics/cfg/trackers/botsort.yaml"),
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--track_high_thresh", type=float)
    parser.add_argument("--track_low_thresh", type=float)
    parser.add_argument("--new_track_thresh", type=float)
    parser.add_argument("--track_buffer", type=int)
    parser.add_argument("--match_thresh", type=float)
    parser.add_argument("--fuse_score", action="store_true")
    parser.add_argument("--gmc_method")
    parser.add_argument("--proximity_thresh", type=float)
    parser.add_argument("--appearance_thresh", type=float)
    parser.add_argument(
        "--no_video", action="store_true", help="Export MOT text only"
    )
    args = parser.parse_args()

    videos = list_videos(Path(args.input))
    if not videos:
        print(f"No video found at: {args.input}")
        return 1

    output_root = Path(args.out_dir)
    video_dir = output_root / "videos"
    track_dir = output_root / "txt" / "track_id"
    video_dir.mkdir(parents=True, exist_ok=True)
    track_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    tracker_args = load_tracker_args(Path(args.tracker_cfg), args)
    print(f"Loaded YOLO: {args.weights}")
    print("Tracker: canonical ultralytics.trackers.bot_sort.BOTSORT")
    print("External fish ReID: disabled (original repository baseline)")

    for video_path in videos:
        print(f"\n=== Processing video: {video_path} ===")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        output_video = video_dir / f"{video_path.stem}.mp4"
        if not args.no_video:
            writer = cv2.VideoWriter(
                str(output_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create {output_video}")

        output_txt = track_dir / f"{video_path.stem}.txt"
        tracker = BOTSORT(args=tracker_args, frame_rate=fps)
        started = time.time()
        frame_index = 0
        mot_rows = 0

        with output_txt.open("w", encoding="utf-8", newline="") as mot_file:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                prediction = model.predict(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=args.device,
                    verbose=False,
                )
                boxes = prediction[0].boxes.cpu().numpy() if prediction else None
                tracks = (
                    tracker.update(boxes, frame)
                    if boxes is not None
                    else np.zeros((0, 8), dtype=float)
                )
                if tracks is None:
                    tracks = np.zeros((0, 8), dtype=float)

                if writer is not None:
                    writer.write(draw_tracks(frame, tracks) if len(tracks) else frame)

                frame_id = frame_index + 1
                for track in tracks:
                    x1, y1, x2, y2 = map(float, track[:4])
                    track_id = int(track[4])
                    score = float(track[5])
                    mot_file.write(
                        f"{frame_id},{track_id},{x1:.2f},{y1:.2f},"
                        f"{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},-1,-1,-1\n"
                    )
                    mot_rows += 1

                frame_index += 1
                if frame_index % 100 == 0:
                    print(
                        f"  Processed {frame_index}/{frame_total} frames, "
                        f"elapsed {time.time() - started:.1f}s"
                    )

        capture.release()
        if writer is not None:
            writer.release()

        if frame_total > 0 and frame_index != frame_total:
            raise RuntimeError(
                f"Incomplete video {video_path.name}: {frame_index}/{frame_total} frames"
            )
        print(
            f"Done: frames={frame_index}, MOT rows={mot_rows}, txt={output_txt}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
