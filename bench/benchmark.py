"""Benchmark harness skeleton: compare checkpoints vs Random/Scripted baselines.

Metrics per (agent, opponent): win rate, average crown margin, elixir leak rate.
`play_episode(agent, opponent, seed) -> EpisodeResult` is injected so this file has no
dependency on sim/ or ml/ (wire it to sim.env_wrapper once those are on dev).
Results go to a CSV benchmark sheet. Never fabricates numbers: zero episodes -> error.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True)
class EpisodeResult:
    won: bool
    own_crowns: int
    enemy_crowns: int
    elixir_wasted: float   # elixir generated while at the 10 cap
    elixir_total: float    # total elixir generated


def summarize(results: list[EpisodeResult]) -> dict:
    if not results:
        raise ValueError("no episodes")
    n = len(results)
    total = sum(r.elixir_total for r in results)
    return {
        "episodes": n,
        "win_rate": sum(r.won for r in results) / n,
        "avg_crown_margin": sum(r.own_crowns - r.enemy_crowns for r in results) / n,
        "elixir_leak_rate": (sum(r.elixir_wasted for r in results) / total) if total else None,
    }


def run(agents: dict[str, object], opponents: dict[str, object],
        play_episode: Callable[[object, object, int], EpisodeResult],
        episodes: int = 100, seed0: int = 0) -> list[dict]:
    rows = []
    for an, a in agents.items():
        for on, o in opponents.items():
            res = [play_episode(a, o, seed0 + i) for i in range(episodes)]
            rows.append({"agent": an, "opponent": on, **summarize(res)})
    return rows


FIELDS = ["agent", "opponent", "episodes", "win_rate", "avg_crown_margin", "elixir_leak_rate"]


def write_csv(rows: Iterable[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
