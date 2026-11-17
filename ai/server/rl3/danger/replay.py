"""usage: [CODE=<ai/python>] replay.py MODEL.npz GAMES [THRESHOLD]

What the danger check would have done to the network's recorded commander moves on 10 km maps: share of outward
moves it would shorten, by outcome, and in lost games whether it would have shortened moves in the last 3 minutes."""
import gzip, json, math, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.environ.get("CODE") or os.path.expanduser("~/faf-neural-ai/ai/python"))
from fa_env.maps import MAP_POOL  # noqa: E402
from fa_env.tools import DANGER_NAMES, DangerModel, danger_features  # noqa: E402

cd = SimpleNamespace(DangerModel=DangerModel, NAMES=DANGER_NAMES, features=danger_features)

model = cd.DangerModel(sys.argv[1], float(sys.argv[3]) if len(sys.argv) > 3 else None)
SINCE, MAXG = "20261115T1950Z", int(sys.argv[2])
d = np.load(os.path.expanduser("~/fa/rl3/danger/d10.npz"))
cols = [list(d["names"]).index(n) for n in cd.NAMES]
p = model.probability(d["X"][:20000][:, cols])
print(f"dataset check: mean p {p.mean():.3f}, flagged {np.mean(p >= model.threshold):.1%} of 20000 rows")
stats = {"victory": [0, 0], "defeat": [0, 0]}; late = [0, 0]; games = 0
for r in sorted([*Path.home().glob("fa/player/rounds/lane*_2026111*"), *Path.home().glob("fa/rl3/rounds/lane*_2026111*")],
                key=lambda q: q.name, reverse=True):
    if games >= MAXG or r.name.split("_")[1] < SINCE or not (r / "raw").is_dir():
        continue
    try:
        eps = {(e["ai"], str(e["seed"])): e for e in map(json.loads, (r / "eval/episodes.jsonl").read_text().splitlines()) if e}
    except (OSError, ValueError):
        continue
    for raw in sorted((r / "raw").glob("*.jsonl.gz")):
        _, ai, seed = raw.name[:-9].split("_", 2)
        e = eps.get((ai, seed))
        if not e or e["outcome"] not in stats or MAP_POOL.get(e["map"], {}).get("km", 5) < 10 or ai.startswith("self"):
            continue
        lines = [l for l in gzip.open(raw, "rt").read().split("\n") if l]
        hello = json.loads(lines[0])["hello"]; armies = hello.get("armies") or []
        enemies = {a["index"] for a in armies if a.get("relation") == "enemy" and not a.get("civilian")}
        st = next((a["start"] for a in armies if a.get("relation") == "self"), None)
        en = next((a["start"] for a in armies if a.get("relation") == "enemy" and a.get("start") and not a.get("civilian")), None)
        if not st or not en:
            continue
        size = 51.2 * MAP_POOL[e["map"]]["km"]; km = MAP_POOL[e["map"]]["km"]
        games += 1; ob = None; rows = []
        for l in lines[1:]:
            j = json.loads(l)
            o = (j.get("msg") or {}).get("obs")
            if o:
                ob = o
            s = j.get("step")
            if not s or ob is None:
                continue
            me = ob["me"]
            acu = next((u for u in ob["units"] if u.get("army") == me and u.get("bp", "").endswith("0001")), None)
            if acu is None:
                continue
            for c in s.get("commands") or []:
                if c.get("verb") in ("commander_move", "commander_attack_move") and c.get("cell"):
                    tx, tz = (c["cell"][0] + 0.5) * size / 32, (c["cell"][1] + 0.5) * size / 32
                    if math.hypot(tx - st[0], tz - st[1]) <= math.hypot(acu["x"] - st[0], acu["z"] - st[1]):
                        continue
                    pts = [(acu["x"] + (tx - acu["x"]) * k / 8, acu["z"] + (tz - acu["z"]) * k / 8) for k in range(1, 9)]
                    pr = model.probability([cd.features(me, enemies, acu, ob["units"], st, en, ob["tick"] / 600, km, at=q) for q in pts])
                    rows.append((ob["tick"], bool((pr >= model.threshold).any())))
        end = rows[-1][0] if rows else 0
        for t, cut in rows:
            stats[e["outcome"]][0] += 1; stats[e["outcome"]][1] += cut
            if e["outcome"] == "defeat" and end - t <= 1800:
                late[0] += 1; late[1] += cut
        if games >= MAXG:
            break
for k, (n, c) in stats.items():
    print(f"{k}: {n} outward commander moves, the check would shorten {c / max(1, n):.0%}")
print(f"lost games, last 3 minutes of moves: {late[0]}, shortened {late[1] / max(1, late[0]):.0%}  ({games} games)")
