"""Fit the commander danger model on extract.py's dataset: logistic regression and a small MLP on log1p features,
split by game (80/20). Reports AUC and, at a few thresholds, how many deaths are flagged against how often a
commander that survives the minute is flagged (false alarms).

usage: fit.py DATA.npz [LABEL=dead|danger] [OUT.pt]"""
import sys

import numpy as np
import torch

torch.set_num_threads(4)
d = np.load(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else "dead"
X, y, g, names = d["X"], d[label].astype(np.float32), d["game"], list(d["names"])
import os
keep = os.environ.get("FEATS")
if keep:
    idx = [names.index(n) for n in keep.split(",")]
    X, names = X[:, idx], [names[i] for i in idx]
X = np.log1p(np.maximum(X, 0)).astype(np.float32)
rng = np.random.default_rng(0)
games = np.unique(g); rng.shuffle(games)
test_g = set(games[: len(games) // 5].tolist())
te = np.array([x in test_g for x in g]); tr = ~te
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xn = (X - mu) / sd
print(f"{len(y)} samples ({tr.sum()} train / {te.sum()} test, {len(games)} games); positives {y.mean():.2%} ({label})")


def auc(s, t):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    pos = t > 0.5; n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0)


def train(model, epochs=30):
    xt, yt = torch.tensor(Xn[tr]), torch.tensor(y[tr])
    w = torch.tensor(float((1 - y[tr].mean()) / max(y[tr].mean(), 1e-6)))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 4096):
            b = perm[i:i + 4096]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt[b]).squeeze(-1), yt[b], pos_weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xn[te])).squeeze(-1)).numpy()


def report(name, p):
    t = y[te]
    print(f"\n{name}: AUC {auc(p, t):.3f}")
    for q in (0.5, 0.7, 0.8, 0.9):
        flagged = p >= q
        print(f"  p >= {q}: deaths flagged {flagged[t > 0.5].mean():.0%}, survivors flagged {flagged[t < 0.5].mean():.1%}")


lin = torch.nn.Linear(X.shape[1], 1)
report("logistic", train(lin))
print("  weights:", ", ".join(f"{n} {w:+.2f}" for n, w in sorted(zip(names, lin.weight[0].tolist()), key=lambda x: -abs(x[1]))[:10]))
torch.manual_seed(0)
mlp = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 32), torch.nn.ReLU(),
                          torch.nn.Linear(32, 1))
report("MLP 64-32", train(mlp))
if len(sys.argv) > 3:
    out = sys.argv[3]
    if out.endswith(".npz"):                       # fa_env.tools.DangerModel's format
        lin_layers = [m for m in mlp if isinstance(m, torch.nn.Linear)]
        arrays = {f"W{i}": l.weight.detach().numpy() for i, l in enumerate(lin_layers)}
        arrays.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(lin_layers)})
        np.savez(out, mu=mu, sd=sd, names=np.array(names), threshold=np.array(float(os.environ.get("THRESHOLD", 0.8))),
                 label=np.array(label), **arrays)
    else:
        torch.save({"state": mlp.state_dict(), "mu": mu, "sd": sd, "names": names, "label": label}, out)
    print("saved", out)
