import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import augment, class_balance
from data.youtube_pipeline import manifest_tool as mt

def test_verify_cli():
    r = subprocess.run([sys.executable, "data/augment.py", "--verify-flip-symmetry", "--samples", "20"],
                       capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr

def test_augment_shard_doubles(tmp_path):
    n = 5
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "a.npz", spatial=rng.random((n,14,16,12), dtype=np.float32),
             global_vector=rng.random((n,20)).astype(np.float32),
             action_card_slot=np.array([0,1,0,2,0]), action_zone_xy=rng.integers(0,8,(n,2)))
    out = tmp_path / "o.npz"
    assert augment.augment_shard(tmp_path / "a.npz", out) == 2*n
    z = np.load(out)
    assert z["spatial"].shape[0] == 2*n and (z["action_card_slot"][:n] == z["action_card_slot"][n:]).all()
    assert np.array_equal(z["spatial"][n:], z["spatial"][:n][..., ::-1])

def test_bad_shapes():
    with pytest.raises(ValueError): augment.flip_spatial(np.zeros((14,16,10)))
    with pytest.raises(ValueError): augment.flip_global(np.zeros(19))

def test_sample_weights():
    s = np.array([0]*90 + [1]*5 + [2]*5)
    w = class_balance.sample_weights(s)
    assert abs(w.mean()-1) < 1e-9
    # each present class gets equal total mass
    tot = [w[s==c].sum() for c in (0,1,2)]
    assert tot[0] == pytest.approx(tot[1]) == pytest.approx(tot[2])

def good(i=0):
    return {"url": f"https://www.youtube.com/watch?v=abcdefghi{i:02d}", "title": "t", "deck_match_count": 6,
            "resolution": "1280x720", "verified_no_facecam": True}

def test_manifest():
    assert mt.check([good(i) for i in range(25)]) == []
    assert mt.check([good(i) for i in range(24)])
    bad = good(1); bad["verified_no_facecam"] = False
    assert any("facecam" in e for e in mt.check([good(0), bad], 2))
    assert mt.validate_entry({"url": "http://x"})
    assert any("duplicate" in e for e in mt.check([good(0), good(0)], 2))
