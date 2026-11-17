import torch

from fa_env.tools import VERBS
from fa_train.learn_rl import commander_free_labels


def batch(B=2, T=3):
    ms = torch.zeros(B, len(VERBS), T, dtype=torch.bool)
    ms[:, VERBS.index("commander_move"), 0] = True            # token 0 is the commander
    return {"mask_subject": ms, "token_mask": torch.ones(B, T, dtype=torch.bool)}


def test_the_commander_lesson_goes_on_marked_rows_only():
    lab = {"uverb": torch.zeros(2, 3, dtype=torch.long)}
    out = commander_free_labels(lab, batch(), torch.tensor([1.0, 0.0]))
    assert out["uweight"].tolist() == [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]]


def test_existing_weights_are_kept_and_nothing_marked_is_a_no_op():
    lab = {"uverb": torch.zeros(2, 3, dtype=torch.long), "uweight": torch.full((2, 3), 2.0)}
    out = commander_free_labels(lab, batch(), torch.tensor([1.0, 1.0]))
    assert out["uweight"].tolist() == [[0.0, 2.0, 2.0], [0.0, 2.0, 2.0]]
    assert commander_free_labels(lab, batch(), torch.tensor([0.0, 0.0])) is lab
    assert commander_free_labels(lab, batch(), None) is lab
