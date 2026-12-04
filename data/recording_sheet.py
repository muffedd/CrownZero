"""Generate the 5-person match recording sheet (CSV) for the Slice 1 data sprint.

    python data/recording_sheet.py --out data/recording_sheet.csv
Target: 35-50 clean matches; 6-10 per person; 5 people.
"""
from __future__ import annotations

import argparse
import csv

PEOPLE = ["Sutharshan", "Navin", "Barath", "Bowsick", "Yazhini"]
COLUMNS = ["match_id", "recorder", "start_time_ist", "mode", "opponent_deck_note", "duration_s",
           "result", "taps_logged", "frames_logged", "clean_y_n", "reject_reason", "notes"]


def rows(per_person: int = 10):
    n = 0
    for p in PEOPLE:
        for _ in range(per_person):
            n += 1
            yield {"match_id": f"match_{n:04d}", "recorder": p, "mode": "training_camp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/recording_sheet.csv")
    ap.add_argument("--per-person", type=int, default=10)
    a = ap.parse_args()
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows(a.per_person):
            w.writerow(r)


if __name__ == "__main__":
    main()
