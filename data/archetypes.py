"""Card-to-archetype lookup for the 8-card team deck + 20 common opponent cards.

Deck cards are read from contracts/state_schema.json (single source of truth).
Opponent cards are a hand-written table using the schema's universal_archetypes.
Costs and archetypes for opponent cards are from game knowledge: VERIFY in-game
before relying on them for training labels (see OPPONENT_CARDS_UNVERIFIED).
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "contracts" / "state_schema.json"

# name -> (cost, archetype, is_spell)
OPPONENT_CARDS_UNVERIFIED: dict[str, tuple[int, str, bool]] = {
    "hog_rider": (4, "building_targeter", False),
    "golem": (8, "building_targeter", False),
    "pekka": (7, "ground_tank", False),
    "mini_pekka": (4, "ground_tank", False),
    "prince": (5, "ground_tank", False),
    "baby_dragon": (4, "air_unit", False),
    "balloon": (5, "air_unit", False),
    "skeleton_army": (3, "swarm", False),
    "goblins": (2, "swarm", False),
    "barbarians": (5, "swarm", False),
    "skeletons": (1, "swarm", False),
    "wizard": (5, "ranged_dps", False),
    "witch": (5, "ranged_dps", False),
    "musketeer_alt_ice_wizard": (3, "ranged_dps", False),
    "cannon": (3, "building_or_spawner", False),
    "tesla": (4, "building_or_spawner", False),
    "inferno_tower": (5, "building_or_spawner", False),
    "goblin_hut": (5, "building_or_spawner", False),
    "zap": (2, "spell", True),
    "lightning": (6, "spell", True),
}


def load_deck(schema_path: Path = SCHEMA_PATH) -> list[dict]:
    return json.loads(Path(schema_path).read_text(encoding="utf-8"))["deck_config"]["cards"]


def universal_archetypes(schema_path: Path = SCHEMA_PATH) -> list[str]:
    return json.loads(Path(schema_path).read_text(encoding="utf-8"))["deck_config"]["universal_archetypes"]


def build_table(schema_path: Path = SCHEMA_PATH) -> list[dict]:
    rows = [
        {"name": c["name"], "cost": c["cost"], "archetype": c["archetype"],
         "is_spell": c["is_spell"], "team": True, "verified": True, "id": c["id"]}
        for c in load_deck(schema_path)
    ]
    for name, (cost, arch, spell) in OPPONENT_CARDS_UNVERIFIED.items():
        rows.append({"name": name, "cost": cost, "archetype": arch, "is_spell": spell,
                     "team": False, "verified": False, "id": None})
    return rows


def check_table(rows: list[dict], schema_path: Path = SCHEMA_PATH) -> list[str]:
    """Return a list of problems (empty = OK)."""
    allowed = set(universal_archetypes(schema_path))
    problems: list[str] = []
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        problems.append("duplicate card names")
    for r in rows:
        if r["archetype"] not in allowed:
            problems.append(f"{r['name']}: unknown archetype {r['archetype']}")
        if (r["archetype"] == "spell") != bool(r["is_spell"]):
            problems.append(f"{r['name']}: is_spell disagrees with archetype")
        if not 1 <= r["cost"] <= 10:
            problems.append(f"{r['name']}: cost out of range")
    if sum(r["team"] for r in rows) != 8:
        problems.append("team deck must have 8 cards")
    if sum(not r["team"] for r in rows) != 20:
        problems.append("need exactly 20 opponent cards")
    return problems


if __name__ == "__main__":
    t = build_table()
    print(json.dumps({"problems": check_table(t), "rows": t}, indent=1))
