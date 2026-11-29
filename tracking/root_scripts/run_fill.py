#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runner for the S1_4 + fill-only variant (switches exposed as CLI flags).

Outputs the same layout as the original runners:
  <out_dir>/txt/display_id/<stem>.txt
  <out_dir>/txt/track_id/<stem>.txt
  <out_dir>/videos/<stem>.mp4          (only with --save_video)
"""
import argparse
import importlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import cv2
import numpy as np
import yaml

PROJ_DIR = Path("/home/waas/yolo11_track_luyu")
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from ultralytics import YOLO  # noqa: E402

# ---- pick the algorithm package: --algo s1_fill | s1_4_fill | s1_4_fixed_fill | s1_4_2_fixed_fill ----
_ALGO = "s1_4_fill"
_argv = sys.argv[1:]
for _i, _a in enumerate(_argv):
    if _a == "--algo" and _i + 1 < len(_argv):
        _ALGO = _argv[_i + 1]
    elif _a.startswith("--algo="):
        _ALGO = _a.split("=", 1)[1]
BOTSORT = importlib.import_module("ultralytics.trackers_%s.bot_sort" % _ALGO).BOTSORT

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".flv"}


def list_videos(p: Path) -> List[Path]:
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted([q for q in p.iterdir() if q.is_file() and q.suffix.lower() in VIDEO_EXTS],
                      key=lambda x: x.name)
    return []


def _merge_tracker_cfg(base: dict, args) -> SimpleNamespace:
    cfg = dict(base)
    overrides = {
        "track_high_thresh": args.track_high_thresh,
        "track_low_thresh": args.track_low_thresh,
        "new_track_thresh": args.new_track_thresh,
        "track_buffer": args.track_buffer,
        "track_buffer_perm": args.track_buffer_perm,
        "match_thresh": args.match_thresh,
        "fuse_score": args.fuse_score,
        "gmc_method": args.gmc_method,
        "proximity_thresh": args.proximity_thresh,
        "appearance_thresh": args.appearance_thresh,
        "reid_weights": args.reid_weights,
        "reid_device": args.reid_device,
        # ---- new fill-only switches ----
        "fill_mode": args.fill_mode,
        "relax_hits": args.relax_hits,
        "relax_min_votes": args.relax_min_votes,
        "sticky_ttl": args.sticky_ttl,
        "sticky_thr": args.sticky_thr,
        "protect_incumbent": args.protect_incumbent,
        # ---- S1_4 own params (kept, so the S1_4 layer is not silently changed) ----
        "stable_frames": args.stable_frames,
        "min_votes": args.min_votes,
        "takeover_hits_margin": args.takeover_hits_margin,
        "vote_window": args.vote_window,
        "min_reid_conf": args.min_reid_conf,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg["with_reid"] = bool(args.reid_weights) and args.with_reid
    return SimpleNamespace(**cfg)


def _dedup_by_id(tracks: np.ndarray, id_index: int) -> Dict[int, List[float]]:
    best = {}
    for t in tracks:
        tid = int(t[id_index])
        if tid not in best or float(t[5]) > float(best[tid][5]):
            best[tid] = t
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tracker_cfg",
                    default=str(PROJ_DIR / "ultralytics/cfg/trackers/botsort.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_video", action="store_true", help="write annotated mp4 (slow)")

    ap.add_argument("--with_reid", dest="with_reid", action="store_true")
    ap.add_argument("--no_reid", dest="with_reid", action="store_false")
    ap.set_defaults(with_reid=True)
    ap.add_argument("--reid_weights", default=None)
    ap.add_argument("--reid_device", default="cuda")

    ap.add_argument("--track_high_thresh", type=float)
    ap.add_argument("--track_low_thresh", type=float)
    ap.add_argument("--new_track_thresh", type=float)
    ap.add_argument("--track_buffer", type=int)
    ap.add_argument("--track_buffer_perm", type=int, default=None)
    ap.add_argument("--match_thresh", type=float)
    ap.add_argument("--fuse_score", action="store_true")
    ap.add_argument("--gmc_method", default=None)
    ap.add_argument("--proximity_thresh", type=float)
    ap.add_argument("--appearance_thresh", type=float)

    ap.add_argument("--stable_frames", type=int, default=None)
    ap.add_argument("--min_votes", type=int, default=None)
    ap.add_argument("--takeover_hits_margin", type=int, default=None)
    ap.add_argument("--vote_window", type=int, default=None)
    ap.add_argument("--min_reid_conf", type=float, default=None)

    ap.add_argument("--fill_mode", type=int, default=0)
    ap.add_argument("--relax_hits", type=int, default=1)
    ap.add_argument("--relax_min_votes", type=int, default=1)
    ap.add_argument("--sticky_ttl", type=int, default=90)
    ap.add_argument("--sticky_thr", type=float, default=0.5)
    ap.add_argument("--protect_incumbent", type=int, default=0)
    ap.add_argument("--algo", default="s1_4_fill", choices=["s1_fill", "s1_4_fill", "s1_4_fixed_fill", "s1_4_2_fixed_fill"])

    args = ap.parse_args()

    out = Path(args.out_dir)
    txt_disp = out / "txt" / "display_id"
    txt_trk = out / "txt" / "track_id"
    txt_disp.mkdir(parents=True, exist_ok=True)
    txt_trk.mkdir(parents=True, exist_ok=True)
    if args.save_video:
        (out / "videos").mkdir(parents=True, exist_ok=True)

    vids = list_videos(Path(args.input))
    if not vids:
        print("no video at", args.input)
        return 1

    model = YOLO(args.weights)
    cfg = yaml.safe_load(open(args.tracker_cfg, encoding="utf-8"))
    targs = _merge_tracker_cfg(cfg, args)
    print("[fill-only] fill_mode=%d relax=%d/%d sticky_ttl=%d thr=%.2f protect=%d | "
          "stable_frames=%s min_votes=%s bperm=%s"
          % (targs.fill_mode, targs.relax_hits, targs.relax_min_votes,
             targs.sticky_ttl, targs.sticky_thr, targs.protect_incumbent,
             getattr(targs, "stable_frames", None), getattr(targs, "min_votes", None),
             getattr(targs, "track_buffer_perm", None)), flush=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for vp in vids:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print("cannot open", vp)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stem = vp.stem
        fd = open(txt_disp / (stem + ".txt"), "w")
        ft = open(txt_trk / (stem + ".txt"), "w")
        writer = cv2.VideoWriter(str(out / "videos" / (stem + ".mp4")), fourcc, fps, (w, h)) \
            if args.save_video else None

        tracker = BOTSORT(args=targs, frame_rate=fps)
        frame_idx = 0
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                                device=args.device, verbose=False)
            boxes = res[0].boxes.cpu().numpy() if len(res) else None
            tracks = tracker.update(boxes, frame) if boxes is not None else np.zeros((0, 10))
            if tracks is None:
                tracks = np.zeros((0, 10))
            if writer is not None:
                vis = frame.copy()
                for t in tracks:
                    x1, y1, x2, y2 = map(int, t[:4])
                    did = int(t[4])
                    col = ((did * 37) % 255, (did * 91) % 255, (did * 53) % 255)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(vis, "ID:%d" % did, (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                writer.write(vis)

            if len(tracks):
                fid = frame_idx + 1
                for t in _dedup_by_id(tracks, 4).values():
                    x1, y1, x2, y2, did, sc = t[0], t[1], t[2], t[3], t[4], t[5]
                    fd.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,-1,-1,-1\n"
                             % (fid, int(did), x1, y1, x2 - x1, y2 - y1, float(sc)))
                for t in _dedup_by_id(tracks, 9).values():
                    x1, y1, x2, y2, tid, sc = t[0], t[1], t[2], t[3], t[9], t[5]
                    ft.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,-1,-1,-1\n"
                             % (fid, int(tid), x1, y1, x2 - x1, y2 - y1, float(sc)))
            frame_idx += 1
        cap.release()
        if writer is not None:
            writer.release()
        fd.close()
        ft.close()
        nf = getattr(tracker, "n_filled_total", 0)
        print("  %s done: %d frames, %.1fs, slot-fills=%d"
              % (stem, frame_idx, time.time() - t0, nf), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
