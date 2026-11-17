"""The commander danger check: off by default, large maps only, outward moves walked to the last safe point."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fa_env.tools import DANGER_NAMES as NAMES, DangerModel, ToolKit, danger_features as features


def model_file(threshold=0.5):
    """A linear check: danger rises with the enemy units within 60 of the point (feature e_mob_60)."""
    n = len(NAMES)
    w = np.zeros((1, n)); w[0, NAMES.index("e_mob_60")] = 4.0
    f = Path(tempfile.mkdtemp()) / "danger.npz"
    np.savez(f, mu=np.zeros(n), sd=np.ones(n), W0=w, b0=np.array([-2.0]), names=np.array(NAMES),
             threshold=np.array(threshold))
    return str(f)


def kit(size):
    k = ToolKit({"map": {"width": size, "height": size, "deposits": []}}, {"acu": {"categories": ["COMMAND"]}})
    k.set_commander_danger(DangerModel(model_file()), (100.0, 100.0), (size - 100.0, size - 100.0), 1, [2])
    return k


ACU = {"id": "1", "army": 1, "bp": "uel0001", "x": 100.0, "z": 100.0, "hp": 10000, "maxhp": 10000}


def move(actions):
    return next(a for a in actions if a["type"] in ("move", "attack_move"))["pos"]


def enemies_at(x, z, n=5):
    return [{"id": f"e{i}", "army": 2, "bp": "uel0201", "x": x, "z": z, "hp": 300, "maxhp": 300} for i in range(n)]


class CommanderDangerTest(unittest.TestCase):
    def test_off_by_default_and_on_small_maps(self):
        k = ToolKit({"map": {"width": 1024.0, "height": 1024.0, "deposits": []}}, {})
        self.assertIsNone(k.danger)
        self.assertIsNone(kit(256.0).danger)
        self.assertIsNotNone(kit(512.0).danger)

    def test_features_match_the_names(self):
        f = features(1, {2}, ACU, [ACU, *enemies_at(130.0, 100.0)], (100.0, 100.0), (900.0, 900.0), 12.0, 20.0)
        self.assertEqual(len(f), len(NAMES))
        self.assertEqual(f[NAMES.index("e_mob_60")], 5)
        self.assertEqual(f[NAMES.index("e_mob_30")], 0)

    def test_an_outward_move_stops_before_the_enemy(self):
        k = kit(1024.0)
        view = {"units": [ACU, *enemies_at(500.0, 500.0)], "minute": 15.0}
        units = {"1": ACU}
        far = k.place(700.0, 700.0)
        actions, _, _ = k.plan([{"verb": "commander_move", "subject": ["1"], **far}], units, set(), None, view)
        x, z = move(actions)
        self.assertLess(x, 500.0 - 60.0 + 1)          # the last safe point is short of the enemy's 60
        self.assertGreater(x, 100.0)
        self.assertAlmostEqual(x, z, places=3)
        self.assertEqual(k.danger_walks, 1)

    def test_safe_moves_and_moves_home_are_unchanged(self):
        k = kit(1024.0)
        units = {"1": dict(ACU, x=600.0, z=600.0)}
        view = {"units": [units["1"], *enemies_at(300.0, 300.0)], "minute": 15.0}
        home = k.place(110.0, 110.0)                    # towards home, through the enemy: unchanged
        actions, _, _ = k.plan([{"verb": "commander_move", "subject": ["1"], **home}], units, set(), None, view)
        self.assertEqual(tuple(move(actions)), k.where(home["cell"], home.get("sub")))
        out = k.place(800.0, 800.0)                     # outward, nothing there: unchanged
        actions, _, _ = k.plan([{"verb": "commander_move", "subject": ["1"], **out}], units, set(), None, view)
        self.assertEqual(tuple(move(actions)), k.where(out["cell"], out.get("sub")))
        self.assertEqual(k.danger_walks, 0)

    def test_no_view_changes_nothing(self):
        k = kit(1024.0)
        far = k.place(700.0, 700.0)
        actions, _, _ = k.plan([{"verb": "commander_move", "subject": ["1"], **far}], {"1": ACU}, set())
        self.assertEqual(tuple(move(actions)), k.where(far["cell"], far.get("sub")))

    def test_the_spec_parses_a_threshold(self):
        from fa_env.tools_env import _danger_model
        f = model_file(0.5)
        self.assertEqual(_danger_model(f).threshold, 0.5)
        self.assertEqual(_danger_model(f + ":0.8").threshold, 0.8)


class SubsetModelTest(unittest.TestCase):
    def test_a_model_on_some_features_reads_only_those(self):
        f = Path(tempfile.mkdtemp()) / "sub.npz"
        np.savez(f, mu=np.zeros(2), sd=np.ones(2), W0=np.array([[0.0, 4.0]]), b0=np.array([-2.0]),
                 names=np.array(["hp", "e_mob_60"]), threshold=np.array(0.5))
        m = DangerModel(str(f))
        row = [0.0] * len(NAMES)
        self.assertLess(m.probability([row])[0], 0.5)
        row[NAMES.index("e_mob_60")] = 5
        self.assertGreater(m.probability([row])[0], 0.5)


if __name__ == "__main__":
    unittest.main()
