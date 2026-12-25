import json
import unittest

import torch

from evaluate_constrained_pilot import load_policy
from ijpr_analysis import ROOT
from ijpr_repair import Case, validate
from p05.events import initial
from p06b.events import simulate
from p06b.planner import choose_from_candidates, prefix_horizon


class P06BTests(unittest.TestCase):
    def test_h5_uses_only_first_five_pending_operations(self):
        case = Case(list(range(6)), [{i: 1} for i in range(5)] + [{5: 100, 6: 1}],
                    (0.,)*6, [[] for _ in range(7)])
        reference = [(i, 0., 1.) for i in range(5)] + [(5, 0., 100.)]
        short = list(reference)
        long = [(i, 1., 2.) for i in range(5)] + [(6, 0., 1.)]
        self.assertAlmostEqual(prefix_horizon(case, short, 0., {}), 1.)
        self.assertAlmostEqual(prefix_horizon(case, long, 0., {}), 2.)
        self.assertAlmostEqual(validate(case, short, reference)[1], 0.)
        self.assertLessEqual(validate(case, long, reference)[1], 1.7)
        candidates = [short]*19 + [long]
        prefix_winner = choose_from_candidates(candidates, case, 0., reference, {}, "prefix19")
        full_winner = choose_from_candidates(candidates, case, 0., reference, {}, "full19")
        self.assertIs(prefix_winner[0], short)
        self.assertIs(full_winner[0], long)

    def test_future_changes_do_not_change_earlier_prefix_decisions(self):
        torch.set_num_threads(1)
        cfg = json.loads((ROOT / "config.json").read_text())
        cpu = torch.device("cpu")
        graph = load_policy(cfg, cpu, ROOT / "checkpoints/main/main_seed_20260805.pt", 3)
        legacy = load_policy(cfg, cpu, ROOT / "checkpoints/base/reference_save_10_5.pt", 0)

        def prefix(release, repair, extra, later):
            world = Case([0, 0, 1, 1, 2], [{0: 6}, {1: 3}, {1: 4}, {0: 2}, {2: extra}],
                         (0., 0., release), [[(1., repair)], [(later, later+2)], [], [], []])
            ref = initial(legacy, world)
            run = simulate(world, ref, graph, "prefix19", [23])
            return [(h["time"], h["forecast_hash"], h["reference_hash"])
                    for h in run["history"] if h["time"] < 4.]

        expected = prefix(4., 5., 6, 7.)
        self.assertEqual([item[0] for item in expected], [0., 1., 3.])
        self.assertEqual(expected, prefix(6., 9., 1, 11.))


if __name__ == "__main__":
    unittest.main()
