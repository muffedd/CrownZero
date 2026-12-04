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


def test_people_and_no_placeholder():
    assert recording_sheet.PEOPLE == ["Sutharshan", "Navin", "Barath", "Bowsick", "Yazhini"]
    assert "musketeer_alt_ice_wizard" not in archetypes.OPPONENT_CARDS_UNVERIFIED


class _FakeEnv:
    """Same surface as sim.env_wrapper.ClashEnv: reset(seed)->(obs,info), step(action)->5-tuple, info keys."""
    def __init__(self, opponent=None):
        self.opponent, self.t = opponent, 0
        self.obs = {"global_vector": np.zeros(20, np.float32)}

    def reset(self, seed=None):
        self.t = 0
        return self.obs, {}

    def step(self, action):
        self.t += 1
        self.obs = {"global_vector": np.array([1.0] + [0] * 19, np.float32)}
        over = self.t >= 3
        return self.obs, 0.0, over, False, {"outcome": 1.0 if over else 0.0, "crowns": [2, 1]}


class _Wait:
    def act(self, obs):
        return {"action_card_slot": 0, "action_zone_xy": [0, 0]}


def test_sim_wiring_with_fake_env():
    r = bm.play_episode_sim(_Wait(), None, 0, env_factory=_FakeEnv)
    assert r.won and (r.own_crowns, r.enemy_crowns) == (2, 1)
    assert r.elixir_wasted == 2 and r.elixir_total == 3
