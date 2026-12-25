import unittest

from fallback.policy import decide
from ijpr_analysis import candidate


def row(cost, model="main"):
    return candidate("case", 1, model, 0, 0, 10, cost)


class FallbackTests(unittest.TestCase):
    def test_no_extra_on_hit(self):
        selected, flag, ms = decide([row(1.7000001)], self.fail, 1)
        self.assertEqual((flag, ms, selected["hit_pct"]), ("not_triggered", 0., 100))

    def test_miss_rescued(self):
        chosen, flag, _ = decide([row(2)], lambda n: [row(1, "reroute")], 1)
        self.assertEqual((chosen["model"], flag), ("reroute", "rescued"))

    def test_both_miss(self):
        for c in (1.8, 3):
            chosen, _, _ = decide([row(2)], lambda n: [row(c, "reroute")], 1)
            self.assertEqual(chosen["stability_cost"], min(2, c))
            self.assertFalse(chosen["hit_pct"])

    def test_mismatched_scenario(self):
        with self.assertRaises(ValueError):
            decide([row(2)], lambda n: [dict(row(1), eval_seed=2)], 1)
