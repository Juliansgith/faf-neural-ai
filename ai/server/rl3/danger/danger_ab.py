"""Danger-check A/B: lanes playing danger_test.pt (rl_018 + check) vs lane 5 champion.pt (rl_018, no check).
Outcomes per map size and opponent group, for finished rounds since SINCE."""
import collections, hashlib, json, math, os, sys
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/faf-neural-ai/ai/python"))
from fa_env.maps import MAP_POOL  # noqa: E402

SINCE = sys.argv[1] if len(sys.argv) > 1 else "20261116T1050"
H = Path.home() / "fa"
arms = {"3bb2e8e8": "check", "47efb0f1": "plain"}
tot = collections.defaultdict(collections.Counter)
walks = collections.defaultdict(list)
mins = collections.defaultdict(list)
rounds = collections.Counter()


def group(ai):
    return "self" if ai.startswith("self") else ("M28 " + ai.split("@")[1].split(":")[0]) if ai.startswith("m28") else "easy"


for r in sorted([*H.glob("player/rounds/lane*_2026*"), *H.glob("rl3/rounds/lane*_2026*")]):
    if r.name.split("_")[1] < SINCE:
        continue
    try:
        meta = json.loads((r / "round.json").read_text())
        eps = [json.loads(l) for l in (r / "eval" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        continue
    arm = arms.get((meta.get("checkpoint_sha256") or "")[:8])
    if not arm:
        continue
    rounds[arm] += 1
    for e in eps:
        g = group(e["ai"])
        if g == "self":
            continue
        km = MAP_POOL.get(e["map"], {}).get("km", 5)
        k = (f"{km:>2} km", g, arm)
        tot[k][e["outcome"]] += 1
        if "commander_danger_walks" in e:
            walks[k].append(e["commander_danger_walks"])
        mins[k].append(e.get("minutes") or 0)

print("rounds", dict(rounds))
print(f'{"map":6} {"opp":9} {"arm":6} {"n":>4} {"win%":>6} {"loss%":>6} {"draw/to%":>8} {"min":>5} {"walks":>6}')
for k in sorted(tot):
    c = tot[k]; n = sum(c.values())
    w = c["victory"] / n; l = c["defeat"] / n; t = (c["timeout"] + c["draw"]) / n
    se = math.sqrt(max(w * (1 - w), 1e-9) / n)
    wk = walks.get(k) or []
    print(f'{k[0]:6} {k[1]:9} {k[2]:6} {n:4} {100*w:5.1f}% {100*l:5.1f}% {100*t:7.1f}% {sum(mins[k])/n:5.1f} '
          f'{(sum(wk)/len(wk)) if wk else 0:6.1f}  (win ±{196*se:.0f})')
