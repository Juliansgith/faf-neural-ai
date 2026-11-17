import json
import tempfile
import unittest
from pathlib import Path

from fa_train.rl_loop import local_config


class LocalConfigLanesTest(unittest.TestCase):
    def test_other_lanes_entries_stay(self):
        home = Path(tempfile.mkdtemp())
        (home / "config.json").write_text(json.dumps({"lane_networks": {"0": "danger_test.pt", "5": "old.pt"},
                                                       "lane_env": {"0": {"X": "1"}}, "network": "current.pt"}))
        local_config(home, {"lane_networks": {"5": "champion.pt"}, "network": "current.pt"})
        cfg = json.loads((home / "config.json").read_text())
        self.assertEqual(cfg["lane_networks"], {"0": "danger_test.pt", "5": "champion.pt"})
        self.assertEqual(cfg["lane_env"], {"0": {"X": "1"}})


if __name__ == "__main__":
    unittest.main()
