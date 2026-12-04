"""Wait-vs-play class-balance diagnostics + sampling weights for behavioural cloning.

Input: .npz shards, each with integer array `action_card_slot` (0 = wait, 1..4 = hand slot)
and optional `action_zone_xy` ([row, col] per step). Output JSON with class counts, wait/play
ratio, and inverse-frequency weights. Exit code 1 if no data.

    python data/class_balance.py --root data/dataset_store/human_matches --out class_weights.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_CLASSES = 5


def load_slots(root: Path) -> np.ndarray:
    parts = []
    for p in sorted(Path(root).rglob("*.npz")):
        with np.load(p) as z:
            if "action_card_slot" not in z:
                continue
            parts.append(np.asarray(z["action_card_slot"]).reshape(-1).astype(np.int64))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def diagnostics(slots: np.ndarray) -> dict:
    if slots.size == 0:
        raise ValueError("no actions found")
    if slots.min() < 0 or slots.max() >= N_CLASSES:
        raise ValueError("action_card_slot outside 0..4")
    counts = np.bincount(slots, minlength=N_CLASSES)
    total = int(counts.sum())
    plays = total - int(counts[0])
    weights = np.where(counts > 0, total / (N_CLASSES * np.maximum(counts, 1)), 0.0)
    return {
        "total_steps": total,
        "counts": counts.tolist(),
        "wait_fraction": float(counts[0] / total),
        "play_fraction": float(plays / total),
        "wait_to_play_ratio": float(counts[0] / plays) if plays else None,
        "class_weights": [float(w) for w in weights],
        "warning": "wait >= 90% of steps: BC will collapse to wait without weights" if counts[0] / total >= 0.9 else None,
    }


def sample_weights(slots: np.ndarray) -> np.ndarray:
    """Per-step balanced sampling weights (inverse class frequency, mean 1.0) for a WeightedRandomSampler."""
    d = diagnostics(slots)
    w = np.asarray(d["class_weights"])[slots]
    return (w / w.mean()).astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="class_weights.json")
    a = ap.parse_args()
    try:
        d = diagnostics(load_slots(Path(a.root)))
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    Path(a.out).write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(json.dumps(d, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
