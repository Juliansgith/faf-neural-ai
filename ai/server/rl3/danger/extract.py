"""(Its feats() must stay equal to fa_env.tools.danger_features: the check reads the same inputs in play.)

Commander danger dataset from raw recordings: per sampled decision, what our side could see around the commander
(no privileged data) and whether the commander died / lost >= 40 % of its health within the next minute.

usage: extract.py OUT.npz SINCE MAX_GAMES [MIN_KM]   (uses ~/fa/{player,rl3}/rounds and ~/fa/rl3/archive/rounds_raw)"""
import gzip, json, math, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.expanduser("~/faf-neural-ai/ai/python"))
from fa_env.maps import MAP_POOL  # noqa: E402

OUT, SINCE, MAXG = sys.argv[1], sys.argv[2], int(sys.argv[3])
MIN_KM = int(sys.argv[4]) if len(sys.argv) > 4 else 10
WINDOW = 600            # ticks (10 per second): one minute
RADII = (30.0, 60.0, 100.0)
NAMES = (["hp", "minute", "km", "frac", "home_dist"] + [f"e_mob_{r:g}" for r in RADII] + [f"e_hp_{r:g}" for r in RADII]
         + ["e_def_60", "e_struct_60"] + [f"o_mob_{r:g}" for r in RADII] + [f"o_hp_{r:g}" for r in RADII]
         + ["o_def_60", "e_nearest"])


def feats(me, enemies, acu, units, start, enemy_start, minute, km):
    x, z = acu["x"], acu["z"]
    d = lambda u: math.hypot(u["x"] - x, u["z"] - z)
    em = [(d(u), u) for u in units if u.get("army") in enemies and not u.get("ghost") and u.get("bp", "  b")[2] != "b"]
    es = [(d(u), u) for u in units if u.get("army") in enemies and u.get("bp", "  x")[2] == "b"]
    om = [(d(u), u) for u in units if u.get("army") == me and u is not acu and u.get("bp", "  b")[2] in "las"]
    osd = [(d(u), u) for u in units if u.get("army") == me and u.get("bp", "  x")[2] == "b" and u.get("bp", "    ")[3] == "2"]
    span = math.hypot(enemy_start[0] - start[0], enemy_start[1] - start[1]) or 1.0
    home = math.hypot(x - start[0], z - start[1])
    f = [acu.get("hp", 0) / max(1.0, acu.get("maxhp", 1)), minute, km, home / span, home / 100.0]
    f += [sum(1 for r_, _ in em if r_ < r) for r in RADII]
    f += [sum(u.get("maxhp", 0) for r_, u in em if r_ < r) / 1000.0 for r in RADII]
    f += [sum(1 for r_, u in es if r_ < 60 and u.get("bp", "    ")[3] == "2"), sum(1 for r_, _ in es if r_ < 60)]
    f += [sum(1 for r_, _ in om if r_ < r) for r in RADII]
    f += [sum(u.get("maxhp", 0) for r_, u in om if r_ < r) / 1000.0 for r in RADII]
    f += [sum(1 for r_, _ in osd if r_ < 60), min([r_ for r_, _ in em] or [400.0]) / 100.0]
    return f


def one(job):
    raw, km, outcome, gid = job
    try:
        lines = [l for l in gzip.open(raw, "rt").read().split("\n") if l]
        hello = json.loads(lines[0])["hello"]
    except (OSError, EOFError, ValueError, KeyError):
        return None
    armies = hello.get("armies") or []
    enemies = {a["index"] for a in armies if a.get("relation") == "enemy" and not a.get("civilian")}
    me_start = next((a["start"] for a in armies if a.get("relation") == "self"), None)
    en_start = next((a["start"] for a in armies if a.get("relation") == "enemy" and a.get("start") and not a.get("civilian")), None)
    if not enemies or not me_start or not en_start:
        return None
    seen = []                                           # (tick, feats, hp)
    k = 0
    for l in lines[1:]:
        try:
            ob = (json.loads(l).get("msg") or {}).get("obs")
        except ValueError:
            continue
        if not ob:
            continue
        me, tick = ob["me"], ob.get("tick") or 0
        acu = next((u for u in ob["units"] if u.get("army") == me and u.get("bp", "").endswith("0001")), None)
        if acu is None:
            continue
        k += 1
        hp = acu.get("hp", 0) / max(1.0, acu.get("maxhp", 1))
        if tick < 1800 or k % 3:
            seen.append((tick, None, hp))
            continue
        seen.append((tick, feats(me, enemies, acu, ob["units"], me_start, en_start, tick / 600.0, km), hp))
    if not seen:
        return None
    last = seen[-1][0]
    died = outcome == "defeat"                        # assassination: a loss is the commander's death
    X, Y, D, G = [], [], [], []
    ticks = np.array([s[0] for s in seen]); hps = np.array([s[2] for s in seen])
    for i, (t, f, hp) in enumerate(seen):
        if f is None:
            continue
        if t + WINDOW > last and not died:            # the future is not known to the end of the window
            continue
        dead = died and last - t <= WINDOW
        j = np.searchsorted(ticks, t + WINDOW, side="right")
        drop = hp - hps[i:j].min() >= 0.4
        X.append(f); Y.append(dead); D.append(dead or drop); G.append(gid)
    return X, Y, D, G


if __name__ == "__main__":
    os.nice(15)
    jobs, gid = [], 0
    dirs = [*Path.home().glob("fa/player/rounds/lane*_2026111*"), *Path.home().glob("fa/rl3/rounds/lane*_2026111*")]
    arch = Path.home() / "fa/rl3/archive/rounds_raw"
    for r in sorted(dirs, key=lambda p: p.name.split("_")[1], reverse=True):
        if r.name.split("_")[1] < SINCE or len(jobs) >= MAXG:
            continue
        rawdir = r / "raw" if (r / "raw").is_dir() else arch / r.name / "raw"
        if not rawdir.is_dir():
            continue
        try:
            eps = {(e["ai"], str(e["seed"])): e for e in map(json.loads, (r / "eval/episodes.jsonl").read_text().splitlines()) if e}
        except (OSError, ValueError):
            eps = None
        for raw in sorted(rawdir.glob("*.jsonl.gz")):
            try:
                _, ai, seed = raw.name[:-9].split("_", 2)
            except ValueError:
                continue
            e = (eps or {}).get((ai, seed))
            if not e or e["outcome"] not in ("victory", "defeat"):
                continue
            km = MAP_POOL.get(e["map"], {}).get("km", 5)
            if km < MIN_KM:
                continue
            jobs.append((raw, km, e["outcome"], gid)); gid += 1
            if len(jobs) >= MAXG:
                break
    print(f"{len(jobs)} games", flush=True)
    X, Y, D, G = [], [], [], []
    with Pool(6) as p:
        for res in p.imap_unordered(one, jobs, chunksize=4):
            if res:
                X += res[0]; Y += res[1]; D += res[2]; G += res[3]
    np.savez_compressed(OUT, X=np.array(X, np.float32), dead=np.array(Y, bool), danger=np.array(D, bool),
                        game=np.array(G, np.int32), names=np.array(NAMES))
    print(f"{len(X)} samples, died within a minute {np.mean(Y):.2%}, died or lost 40 % health {np.mean(D):.2%}")
