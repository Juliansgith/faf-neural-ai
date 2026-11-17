from pathlib import Path

from fa_train.rl_loop import kl_anchor


def chain_of(*names):
    return [Path(f"/ck/{n}.pt") for n in names]


REF = Path("/ck/rl_000.pt")


def test_the_champion_alone_anchors_without_a_lag():
    chain = chain_of("rl_000", "rl_005", "rl_006", "rl_007", "rl_008", "rl_009")
    assert kl_anchor(chain, "rl_005", Path("/ck/rl_005.pt"), 0, True, REF).stem == "rl_005"


def test_with_a_lag_the_anchor_follows_once_past_the_champion():
    chain = chain_of("rl_000", "rl_005", "rl_006", "rl_007", "rl_008", "rl_009")
    assert kl_anchor(chain, "rl_005", Path("/ck/rl_005.pt"), 3, True, REF).stem == "rl_006"
    assert kl_anchor(chain[:4], "rl_005", Path("/ck/rl_005.pt"), 3, True, REF).stem == "rl_005"


def test_never_older_than_the_champion_after_a_fallback():
    chain = chain_of("rl_000", "rl_001", "rl_002", "rl_003", "rl_004", "rl_005")
    assert kl_anchor(chain, "rl_005", Path("/ck/rl_005.pt"), 3, True, REF).stem == "rl_005"


def test_the_lag_alone_and_the_fixed_reference():
    chain = chain_of("rl_000", "rl_001", "rl_002", "rl_003")
    assert kl_anchor(chain, "rl_000", None, 2, False, REF).stem == "rl_001"
    assert kl_anchor(chain, "rl_000", None, 0, False, REF) == REF
