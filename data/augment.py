"""Left-right mirror augmentation for (state, action) trajectories (SLICE_PROMPTS Card 3).

Shard format (.npz), N steps, schema 1.1.0:
  spatial            float32 [N,14,16,12]   (x axis = last axis, flipped)
  global_vector      float32 [N,20]         (ally L/R tower hp 13<->14, enemy L/R 16<->17 swapped)
  action_card_slot   int     [N]            (unchanged)
  action_zone_xy     int     [N,2] [row,col] (col -> 11 - col)
  legal_tile_mask    uint8   [N,8,12]       optional (flipped on last axis)
Any other keys are copied unchanged. Shards with `spatial_grid` (no `spatial`) also accepted.
Wait steps (slot 0) keep their zone mirrored too; it is ignored by the loss.

    python data/augment.py --root data/dataset_store/human_matches --out data/dataset_store/augmented
    python data/augment.py --verify-flip-symmetry --samples 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

COLS = 12
SWAPS = ((13, 14), (16, 17))  # ally L/R, enemy L/R tower hp in global_vector
SPATIAL_KEYS = ("spatial", "spatial_grid")


def flip_spatial(x: np.ndarray) -> np.ndarray:
    if x.shape[-1] != COLS:
        raise ValueError(f"last axis must be {COLS}, got {x.shape}")
    return np.ascontiguousarray(x[..., ::-1])


def flip_global(g: np.ndarray) -> np.ndarray:
    if g.shape[-1] != 20:
        raise ValueError(f"global vector must have 20 fields, got {g.shape}")
    out = g.copy()
    for a, b in SWAPS:
        out[..., [a, b]] = g[..., [b, a]]
    return out


def flip_zone(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    if z.shape[-1] != 2:
        raise ValueError("action_zone_xy must be [row, col]")
    out = z.copy()
    out[..., 1] = COLS - 1 - z[..., 1]
    return out


def flip_sample(d: dict) -> dict:
    out = dict(d)
    for k in SPATIAL_KEYS:
        if k in d:
            out[k] = flip_spatial(np.asarray(d[k]))
    if "global_vector" in d:
        out["global_vector"] = flip_global(np.asarray(d["global_vector"]))
    if "action_zone_xy" in d:
        out["action_zone_xy"] = flip_zone(d["action_zone_xy"])
    if "legal_tile_mask" in d:
        out["legal_tile_mask"] = flip_spatial(np.asarray(d["legal_tile_mask"]))
    return out


def augment_shard(src: Path, dst: Path) -> int:
    """Write dst containing original + mirrored steps concatenated. Returns steps written."""
    with np.load(src) as z:
        d = {k: z[k] for k in z.files}
    m = flip_sample(d)
    n = None
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(d.get("action_card_slot", v)):
            out[k] = np.concatenate([v, m[k]], axis=0)
        else:
            out[k] = v
    n = len(out.get("action_card_slot", []))
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **out)
    return n


def verify(samples: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(samples):
        d = {
            "spatial": rng.random((14, 16, 12), dtype=np.float32),
            "global_vector": rng.random(20).astype(np.float32),
            "action_zone_xy": np.array([rng.integers(0, 8), rng.integers(0, 12)]),
            "legal_tile_mask": rng.integers(0, 2, (8, 12)).astype(np.uint8),
        }
        m = flip_sample(d)
        assert np.array_equal(m["spatial"][:, :, 0], d["spatial"][:, :, 11]), f"{i}: x flip"
        assert m["global_vector"][13] == d["global_vector"][14] and m["global_vector"][14] == d["global_vector"][13]
        assert m["global_vector"][16] == d["global_vector"][17] and m["global_vector"][17] == d["global_vector"][16]
        keep = [j for j in range(20) if j not in (13, 14, 16, 17)]
        assert np.array_equal(m["global_vector"][keep], d["global_vector"][keep]), f"{i}: other globals changed"
        assert m["action_zone_xy"][0] == d["action_zone_xy"][0]
        assert m["action_zone_xy"][1] == 11 - d["action_zone_xy"][1]
        # tile mask and zone must stay consistent
        assert m["legal_tile_mask"][d["action_zone_xy"][0], 11 - d["action_zone_xy"][1]] == \
            d["legal_tile_mask"][d["action_zone_xy"][0], d["action_zone_xy"][1]]
        back = flip_sample(m)
        for k in d:
            assert np.array_equal(back[k], d[k]), f"{i}: double flip != identity for {k}"
    print(f"flip symmetry OK on {samples} samples")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--verify-flip-symmetry", action="store_true")
    ap.add_argument("--samples", type=int, default=20)
    a = ap.parse_args()
    if a.verify_flip_symmetry:
        verify(a.samples)
        return 0
    if not a.root or not a.out:
        ap.error("--root and --out required")
    shards = sorted(Path(a.root).rglob("*.npz"))
    if not shards:
        print("ERROR: no shards", file=sys.stderr)
        return 1
    total = 0
    for s in shards:
        total += augment_shard(s, Path(a.out) / s.relative_to(a.root))
    print(f"{len(shards)} shards, {total} steps written (original + mirrored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
