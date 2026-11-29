#!/usr/bin/env python3
"""Run one of the three byte-identical migrated BoT-SORT variants."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
ALGORITHM_ROOT = PROJECT_ROOT / "ultralytics" / "trackers" / "修改文件_BOT_SORT"

VARIANTS = {
    "s1": (
        "ultralytics.trackers_s1.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_S1.py",
    ),
    "s1_sticky": (
        "ultralytics.trackers_s1_sticky.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_S1.py",
    ),
    "s1_4": (
        "ultralytics.trackers_s1_4.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_fixed": (
        "ultralytics.trackers_s1_4_fixed.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_2_fixed": (
        "ultralytics.trackers_s1_4_2_fixed.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_2_FINAL.py",
    ),
    "s1_4_v2": (
        "ultralytics.trackers_s1_4_v2.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_v3": (
        "ultralytics.trackers_s1_4_v3.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_v4": (
        "ultralytics.trackers_s1_4_v4.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_v5": (
        "ultralytics.trackers_s1_4_v5.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_FINAL.py",
    ),
    "s1_4_vote": (
        "ultralytics.trackers_s1_4_vote.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_vote.py",
    ),
    "s1_4_2_vote": (
        "ultralytics.trackers_s1_4_2_vote.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_2_vote.py",
    ),
    "s1_4_2_hung2": (
        "ultralytics.trackers_s1_4_2_hung2.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_2_FINAL.py",
    ),
    "s1_4_2_hungarian": (
        "ultralytics.trackers_s1_4_2_hungarian.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_2_FINAL.py",
    ),
    "s1_4_2": (
        "ultralytics.trackers_s1_4_2.bot_sort",
        ALGORITHM_ROOT / "run_bort_dis_track_s1_4_2_FINAL.py",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    selected, remaining = parser.parse_known_args()

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    tracker_module_name, runner_path = VARIANTS[selected.variant]
    tracker_module = importlib.import_module(tracker_module_name)

    spec = importlib.util.spec_from_file_location(
        f"migrated_runner_{selected.variant}", runner_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load runner: {runner_path}")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    # The original runners import the canonical tracker. Replace only that
    # runtime reference; the copied algorithm sources remain byte-identical.
    runner.BOTSORT = tracker_module.BOTSORT
    sys.argv = [str(runner_path), *remaining]
    return int(runner.main())


if __name__ == "__main__":
    raise SystemExit(main())
