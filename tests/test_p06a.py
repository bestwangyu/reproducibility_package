import unittest
import csv
import tempfile
from pathlib import Path

from ijpr_repair import Case
from p06a.diagnose import (SUMMARY_METRICS, bootstrap_tables, compare_prefix,
                           event_type, graph_choice_reason)


class P06ADiagnosticTests(unittest.TestCase):
    def test_prefix_comparison(self):
        a = [(0, 1, 2.0), (2, 0, 4.0)]
        b = [(0, 1, 2.0), (2, 1, 4.0)]
        same, changed, selected_only, shift_only = compare_prefix(a, b)
        self.assertFalse(same)
        self.assertEqual((changed, selected_only, shift_only), (1, 0, 0))

    def test_event_types_can_be_composite(self):
        case = Case([0, 1], [{0: 2}, {0: 2}], (0.0, 3.0), [[(3.0, 20.0)]])
        self.assertEqual(event_type(case, 3.0, 1.0, False, True), "job_arrival+failure_start")
        self.assertEqual(event_type(case, 5.0, 3.0, True, True), "repair_forecast_expiry")

    def test_budget_first_choice_reason(self):
        self.assertEqual(graph_choice_reason(15., 1.6, 13., 1.8)[0], "graph_only_within_budget")
        self.assertEqual(graph_choice_reason(10., 1.4, 12., 1.5)[0],
                         "both_within_budget_graph_lower_predicted_makespan")

    def test_graph_cannot_beat_feasible_shift_when_over_budget(self):
        with self.assertRaises(ValueError):
            graph_choice_reason(10., 1.8, 11., 1.6)

    def test_bootstrap_keeps_method_labels_distinct(self):
        rows = []
        for i in range(100):
            for method, offset in (("main20", 0.), ("shift19", 2.)):
                for metric in SUMMARY_METRICS:
                    rows.append(dict(file_name=f"case_{i}", method=method,
                                     metric=metric, value=offset+i/1000))
        with tempfile.TemporaryDirectory() as tmp:
            bootstrap_tables(rows, Path(tmp))
            with (Path(tmp)/"cluster_bootstrap.csv").open(newline="") as handle:
                data = list(csv.DictReader(handle))
        lookup = {(r["comparison"], r["left"], r["metric"]): float(r["estimate"]) for r in data}
        for metric in SUMMARY_METRICS:
            self.assertAlmostEqual(lookup["within_method", "shift19", metric]
                                   - lookup["within_method", "main20", metric], 2.)
            self.assertAlmostEqual(lookup["paired_difference", "shift19", metric], 2.)


if __name__ == "__main__":
    unittest.main()
