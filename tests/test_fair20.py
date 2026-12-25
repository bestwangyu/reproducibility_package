import unittest
from unittest.mock import patch

from fair20.run import choices
from ijpr_analysis import candidate


class CapTests(unittest.TestCase):
    def setUp(self):
        name = "job"
        key = (name,)
        self.routes = [candidate(name, 1, "reroute", 0, i, 9, 1.) for i in range(20)]
        self.main = [candidate(name, 1, "main", 4, i, 10, 2.) for i in range(20)]
        self.pools = {(0, 20): {key: self.routes}, (4, 20): {key: self.main},
                      (4, 18): {key: self.main[:18]}}

    def select(self):
        with patch("fair20.run.reserve_pool", return_value=self.routes[:2]) as build:
            result = {r["method"]: r for r in choices("job", 1, None, None, self.pools, [4])}
            self.assertEqual(len(result), 5)
            self.assertTrue(all(r["count"] <= 20 for r in result.values()))
            self.assertTrue(all(call.args[-1] == 2 for call in build.call_args_list))
            return result, build.call_count

    def test_only_pooled_builds_reserve_on_hit(self):
        self.main[0]["stability_cost"] = 1.
        result, calls = self.select()
        self.assertEqual(calls, 1)
        self.assertEqual(result["gated18_2"]["count"], 18)
        self.assertEqual(result["gated18_2"]["source"], "main")
        self.assertEqual(result["pooled18_2"]["source"], "reroute")

    def test_last_two_policy_samples_not_available_to_gated(self):
        self.main[18].update(stability_cost=0., makespan=3)
        result, calls = self.select()
        self.assertEqual(calls, 2)
        self.assertEqual(result["main20"]["makespan"], 3)
        self.assertEqual(result["gated18_2"]["count"], 20)
        self.assertEqual(result["gated18_2"]["outcome"], "rescued")
        self.assertEqual(result["gated18_2"]["makespan"], 9)

    def test_no_access_to_third_repair_on_miss(self):
        for r in self.routes[:2]:
            r["stability_cost"] = 1.8
        result, _ = self.select()
        self.assertEqual(result["gated18_2"]["hit_pct"], 0)
        self.assertEqual(result["pooled18_2"]["hit_pct"], 0)
        self.assertEqual(result["reroute20"]["hit_pct"], 100)

    def test_prefix_mismatch(self):
        self.main[0] = dict(self.main[0], makespan=1)
        with self.assertRaisesRegex(ValueError, "Random streams"):
            self.select()
