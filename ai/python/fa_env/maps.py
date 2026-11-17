"""The map pool for general (multi-map, both-sides) games: built-in 1v1-able land maps of 5, 10 and 20 km.

Each entry lists the start-slot pairs a 1v1 uses (GameConfig.slots = (ours, the AI's)): both ways round on
2-player maps, the two farthest-apart pairs (both ways) on the 4-player 20 km maps, whose other slots stay empty.
Games get a time limit by map size: T3 armies need time to cross a bigger map.

    from fa_env.maps import MAP_POOL, sample_map
    map_id, slots, minutes = sample_map(random.Random(1))
"""
from __future__ import annotations

import random

MINUTES_BY_KM = {5: 60.0, 10: 75.0, 20: 90.0}

MAP_POOL: dict[str, dict] = {
    # 5 km, 2 players
    "SCMP_016": {"name": "Canis River", "km": 5, "slots": [(1, 2), (2, 1)]},
    "SCMP_012": {"name": "Theta Passage", "km": 5, "slots": [(1, 2), (2, 1)]},
    "SCMP_013": {"name": "Winter Duel", "km": 5, "slots": [(1, 2), (2, 1)]},
    "X1MP_001": {"name": "Crag Dunes", "km": 5, "slots": [(1, 2), (2, 1)]},
    "X1MP_002": {"name": "Williamson", "km": 5, "slots": [(1, 2), (2, 1)]},
    # 5 km, 3 and 4 start positions, land only (2026-11-11: with 11 maps the network learnt maps, not the game --
    # 67 % against M28 x0.75 on the five 5 km maps, 28 % against the easy AIs on four 10 km maps new to it)
    "SCMP_018": {"name": "Sentry Point", "km": 5, "slots": [(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)]},
    "SCMP_036": {"name": "Blasted Rock", "km": 5, "slots": [(1, 2), (2, 1), (3, 4), (4, 3)]},
    "SCMP_038": {"name": "Ambush Pass", "km": 5, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    # 10 km, 2 players
    "SCMP_019": {"name": "Finn", "km": 10, "slots": [(1, 2), (2, 1)]},
    "SCMP_023": {"name": "Varga Pass", "km": 10, "slots": [(1, 2), (2, 1)]},
    # 10 km, more start positions: the farthest balanced pairs, the other slots empty (2026-11-09: 10 km maps are where
    # the network is weakest, and two maps were not enough variety)
    "SCMP_017": {"name": "Syrtis Major", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "X1MP_005": {"name": "The Dark Heart", "km": 10, "slots": [(1, 6), (6, 1), (3, 5), (5, 3), (2, 4), (4, 2)]},
    "X1MP_006": {"name": "Daroza's Sanctuary", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "X1MP_017": {"name": "Eye of the Storm", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    # 10 km, land only, the farthest pairs (2026-11-11)
    "SCMP_007": {"name": "Open Palms", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1), (5, 6), (6, 5)]},
    "SCMP_015": {"name": "Fields of Isis", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "SCMP_022": {"name": "Arctic Refuge", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "SCMP_026": {"name": "Vya-3 Protectorate", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "SCMP_031": {"name": "Four-Leaf Clover", "km": 10, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    # 20 km, 4 players: the farthest pairs
    "SCMP_003": {"name": "Drake", "km": 20, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "SCMP_004": {"name": "Emerald Crater", "km": 20, "slots": [(3, 4), (4, 3), (1, 2), (2, 1)]},
    "SCMP_006": {"name": "Ian", "km": 20, "slots": [(1, 2), (2, 1), (3, 4), (4, 3)]},
    "X1MP_007": {"name": "Strip Mine", "km": 20, "slots": [(1, 3), (3, 1), (2, 4), (4, 2)]},
    # FAF vault maps used by 1v1 ladder games, 2 players (2026-11-11). Their folders go into the game's vault
    # maps folder (Documents/My Games/Gas Powered Games/Supreme Commander Forged Alliance/Maps), which FAF's
    # init mounts; "path" is the scenario file, as /map takes it (the folder is versioned, the file is not).
    # Most carry no AI markers: M28 needs none, the scripted AIs play them worse
    "apchui.v0003": {"name": "Apchui", "km": 5, "slots": [(1, 2), (2, 1)],
                    "path": "/maps/apchui.v0003/apchui_scenario.lua"},
    "bjarg.v0002": {"name": "Bjarg", "km": 5, "slots": [(1, 2), (2, 1)],
                   "path": "/maps/bjarg.v0002/bjarg_scenario.lua"},
    "black_winter_night.v0011": {"name": "Black Winter Night", "km": 5, "slots": [(1, 2), (2, 1)],
                                "path": "/maps/black_winter_night.v0011/black_winter_night_scenario.lua"},
    "floralis.v0003": {"name": "Floralis", "km": 5, "slots": [(1, 2), (2, 1)],
                      "path": "/maps/floralis.v0003/Floralis_scenario.lua"},
    "monaki.v0003": {"name": "Monaki", "km": 5, "slots": [(1, 2), (2, 1)],
                    "path": "/maps/monaki.v0003/Monaki_scenario.lua"},
    "sandstorm.v0003": {"name": "Sandstorm", "km": 5, "slots": [(1, 2), (2, 1)],
                       "path": "/maps/sandstorm.v0003/sandstorm_scenario.lua"},
    "ultra.v0008": {"name": "Ultra", "km": 5, "slots": [(1, 2), (2, 1)],
                   "path": "/maps/ultra.v0008/ultra_scenario.lua"},
    "abhor.v0004": {"name": "Abhor", "km": 10, "slots": [(1, 2), (2, 1)],
                   "path": "/maps/abhor.v0004/abhor_scenario.lua"},
    "arcane.v0001": {"name": "Arcane", "km": 10, "slots": [(1, 2), (2, 1)],
                    "path": "/maps/arcane.v0001/Arcane_scenario.lua"},
    "auburn_canyon.v0001": {"name": "Auburn Canyon", "km": 10, "slots": [(1, 2), (2, 1)],
                           "path": "/maps/auburn_canyon.v0001/Auburn_Canyon_scenario.lua"},
    "azalea_gardens.v0004": {"name": "Azalea Gardens", "km": 10, "slots": [(1, 2), (2, 1)],
                            "path": "/maps/azalea_gardens.v0004/Azalea_Gardens_scenario.lua"},
    "emerald_cliffs.v0001": {"name": "Emerald Cliffs", "km": 10, "slots": [(1, 2), (2, 1)],
                            "path": "/maps/emerald_cliffs.v0001/Emerald_Cliffs_scenario.lua"},
    "festea_vii.v0011": {"name": "Festea VII", "km": 10, "slots": [(1, 2), (2, 1)],
                        "path": "/maps/festea_vii.v0011/festea_vii_scenario.lua"},
    "rotun.v0008": {"name": "Rotun", "km": 10, "slots": [(1, 2), (2, 1)],
                   "path": "/maps/rotun.v0008/Rotun_scenario.lua"},
}


def map_argument(map_id: str) -> str:
    """What the game's /map switch gets for a map: a stock map's id, a vault map's scenario path."""
    return MAP_POOL.get(map_id, {}).get("path", map_id)


def sample_map(rng: random.Random, pool: dict[str, dict] | None = None, by_size: bool = True) -> tuple[str, tuple, float]:
    """(map, slots, minutes). `by_size`: each size is equally likely (then a map of that size), so the few
    10 km maps are not drowned out by the five 5 km ones."""
    pool = pool or MAP_POOL
    if by_size:
        km = rng.choice(sorted({m["km"] for m in pool.values()}))
        map_id = rng.choice(sorted(k for k, m in pool.items() if m["km"] == km))
    else:
        map_id = rng.choice(sorted(pool))
    entry = pool[map_id]
    return map_id, tuple(rng.choice(entry["slots"])), MINUTES_BY_KM[entry["km"]]
