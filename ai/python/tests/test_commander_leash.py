"""The commander leash on maps of 10 km and more: an option, off by default (2026-10-17, architecture review
P2a; 10 km maps, builds and targets since 2026-11-11)."""
import math
import unittest

from fa_env.tools import LEASH_MIN_UNITS, ToolKit


class CommanderLeashTest(unittest.TestCase):
    def kit(self, size, fraction=0.5):
        k = ToolKit({"map": {"width": size, "height": size, "deposits": []}}, {"acu": {"categories": ["COMMAND"]}})
        k.set_commander_leash((100.0, 100.0), (size - 100.0, size - 100.0), fraction)
        return k

    def test_off_by_default(self):
        k = ToolKit({"map": {"width": 1024.0, "height": 1024.0, "deposits": []}}, {})
        self.assertIsNone(k.leash)
        self.assertEqual(k.leashed((900.0, 900.0)), [900.0, 900.0])

    def test_large_maps_only(self):
        self.assertIsNone(self.kit(256.0).leash)                          # 5 km: the commander goes anywhere
        self.assertIsNone(self.kit(1024.0, 0.0).leash)
        self.assertEqual(512.0, LEASH_MIN_UNITS)
        self.assertIsNotNone(self.kit(512.0).leash)                       # 10 km
        self.assertIsNotNone(self.kit(1024.0).leash)

    def test_commander_moves_end_at_the_leash(self):
        k = self.kit(1024.0)
        r = 0.5 * math.hypot(824.0, 824.0)
        units = {"1": {"id": "1", "bp": "acu", "x": 100.0, "z": 100.0}, "2": {"id": "2", "bp": "x", "x": 0, "z": 0}}
        far = k.place(1000.0, 1000.0)
        actions, _, _ = k.plan([{"verb": "commander_attack_move", "subject": ["1"], **far},
                                {"verb": "attack_move", "subject": ["2"], **far}], units, set())
        cmd = next(a for a in actions if a["type"] == "attack_move" and a["units"] == ["1"])
        self.assertAlmostEqual(math.hypot(cmd["pos"][0] - 100.0, cmd["pos"][1] - 100.0), r, places=3)
        self.assertAlmostEqual(cmd["pos"][0], cmd["pos"][1], places=3)                  # on the line from home
        army = next(a for a in actions if a["type"] == "attack_move" and a["units"] == ["2"])
        self.assertEqual(tuple(army["pos"]), k.where(far["cell"], far["sub"]))          # the army goes anywhere
        near = k.place(150.0, 120.0)
        actions, _, _ = k.plan([{"verb": "commander_move", "subject": ["1"], **near}], units, set())
        self.assertEqual(tuple(next(a for a in actions if a["type"] == "move")["pos"]),
                         k.where(near["cell"], near["sub"]))

    def test_commander_builds_inside_the_leash_only(self):
        k = ToolKit({"map": {"width": 512.0, "height": 512.0,
                             "deposits": [{"x": 120.0, "z": 110.0, "type": "mass"},
                                          {"x": 400.0, "z": 400.0, "type": "mass"}]}},
                    {"acu": {"categories": ["COMMAND"]}, "eng": {"categories": ["ENGINEER"]},
                     "mex": {"categories": ["STRUCTURE", "MASSEXTRACTION"]}, "pgen": {"categories": ["STRUCTURE"]}})
        k.set_commander_leash((100.0, 100.0), (412.0, 412.0), 0.5)
        units = {"1": {"id": "1", "bp": "acu", "x": 100.0, "z": 100.0, "can_build": ["mex", "pgen"]},
                 "2": {"id": "2", "bp": "eng", "x": 100.0, "z": 100.0, "can_build": ["mex", "pgen"]}}
        far, near = k.cell(400.0, 400.0), k.cell(120.0, 110.0)
        taken = set()
        actions, queries, pending = k.plan([{"verb": "build", "subject": ["1"], "bp": "mex", "cell": far},
                                            {"verb": "build", "subject": ["1"], "bp": "pgen", "place": "cell",
                                             "cell": far, "spot": (1, 1)}], units, taken)
        self.assertEqual((actions, queries, pending), ([], [], []))
        self.assertEqual(taken, set())                                    # the deposit stays free for an engineer
        actions, _, _ = k.plan([{"verb": "build", "subject": ["2"], "bp": "mex", "cell": far}], units, taken)
        self.assertEqual(actions[-1], {"type": "build", "units": ["2"], "bp": "mex", "pos": [400.0, 400.0]})
        actions, queries, _ = k.plan([{"verb": "build", "subject": ["1"], "bp": "mex", "cell": near},
                                      {"verb": "build", "subject": ["1"], "bp": "pgen", "place": "cell",
                                       "cell": near, "spot": (1, 1)}], units, set())
        self.assertEqual(actions[-1], {"type": "build", "units": ["1"], "bp": "mex", "pos": [120.0, 110.0]})
        self.assertEqual(len(queries), 1)

    def test_commander_leaves_targets_beyond_the_leash(self):
        k = self.kit(512.0)                                               # the leash: 220.6 from (100, 100)
        units = {"1": {"id": "1", "bp": "acu", "x": 100.0, "z": 100.0},
                 "2": {"id": "2", "bp": "x", "x": 100.0, "z": 100.0},
                 "3": {"id": "3", "bp": "x", "x": 400.0, "z": 400.0}}
        seen = {"9": (400.0, 400.0), "8": (265.0, 265.0)}
        def plan(*commands):               # what is sent, without the clear that goes before a replacing order
            return [a for a in k.plan(list(commands), units, set(), seen)[0] if a["type"] != "clear"]

        # an order that is not carried out does not end the commander's current one either
        self.assertEqual(k.plan([{"verb": "overcharge", "subject": ["1"], "target": "9"}], units, set(), seen)[0], [])
        self.assertEqual(plan({"verb": "overcharge", "subject": ["1"], "target": "9"}), [])
        self.assertEqual(plan({"verb": "overcharge", "subject": ["1"], "target": "8"}),      # 233 away: in reach
                         [{"type": "overcharge", "units": ["1"], "target": "8"}])
        self.assertEqual(plan({"verb": "overcharge", "subject": ["1"], "target": "7"}),      # not seen: as before
                         [{"type": "overcharge", "units": ["1"], "target": "7"}])
        self.assertEqual(plan({"verb": "assist", "subject": ["1", "2"], "target": "3"}),
                         [{"type": "guard", "units": ["2"], "target": "3"}])
        self.assertEqual(plan({"verb": "repair", "subject": ["1"], "target": "3"}), [])
        k.leash = None
        self.assertEqual(plan({"verb": "overcharge", "subject": ["1"], "target": "9"}),
                         [{"type": "overcharge", "units": ["1"], "target": "9"}])


if __name__ == "__main__":
    unittest.main()
