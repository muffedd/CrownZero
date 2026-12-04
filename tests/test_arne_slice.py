import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SCHEMA = ROOT / "contracts" / "state_schema.json"

from data import archetypes, class_balance, recording_sheet  # noqa: E402
from bench import benchmark as bm  # noqa: E402


@pytest.mark.skipif(not SCHEMA.exists(), reason="schema not present")
def test_archetype_table():
    t = archetypes.build_table(SCHEMA)
    assert archetypes.check_table(t, SCHEMA) == []
    assert len(t) == 28


def test_recording_sheet(tmp_path):
    out = tmp_path / "s.csv"
    sys.argv = ["x", "--out", str(out)]
    recording_sheet.main()
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 50 and {r["recorder"] for r in rows} == set(recording_sheet.PEOPLE)


def test_class_balance(tmp_path):
    np.savez(tmp_path / "a.npz", action_card_slot=np.array([0] * 90 + [1] * 6 + [2] * 4))
    d = class_balance.diagnostics(class_balance.load_slots(tmp_path))
    assert d["counts"] == [90, 6, 4, 0, 0] and d["wait_to_play_ratio"] == 9.0
    assert d["warning"] is not None and d["class_weights"][1] > d["class_weights"][0]
    with pytest.raises(ValueError):
        class_balance.diagnostics(np.array([7]))


def test_benchmark():
    rs = [bm.EpisodeResult(True, 2, 1, 1.0, 10.0), bm.EpisodeResult(False, 0, 1, 3.0, 10.0)]
    s = bm.summarize(rs)
    assert s["win_rate"] == 0.5 and s["avg_crown_margin"] == 0.0 and s["elixir_leak_rate"] == 0.2
    with pytest.raises(ValueError):
        bm.summarize([])
    rows = bm.run({"v1": 1}, {"random": 2}, lambda a, o, seed: rs[seed % 2], episodes=4)
    assert rows[0]["episodes"] == 4
