from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from ijpr_analysis import candidate, choose, select, report, read_csv
from ijpr_repair import Case, repair, slot, validate, failure_only_check
from run_ijpr import pack, files_in, dump


class IJPRTests(unittest.TestCase):
    def test_repair_boundary(self):
        self.assertEqual(failure_only_check()["shift"], (13., .625))
        self.assertEqual(slot(0, 4, [(4, 7)]), (0, 4))
        self.assertEqual(slot(4, 4, [(4, 7)]), (7, 11))
        self.assertEqual(slot(0, 5, [(1, 2), (4, 7)]), (0, 9))

    def test_release_and_interruption(self):
        case = Case([0, 1], [{0: 5}, {0: 3}], (0., 8.), [[(2., 6.)]])
        ref = [(0, 0., 5.), (0, 8., 11.)]
        plan = repair(case, ref, 0, 0)
        self.assertEqual(plan, [(0, 0., 9.), (0, 9., 12.)])
        self.assertAlmostEqual(validate(case, plan, ref)[1], 1/6)
        with self.assertRaises(ValueError):
            validate(case, ref, ref)
        with self.assertRaises(ValueError):
            validate(case, [plan[0], (0, 8., 11.)], ref)

    def test_budget_fallback_and_duplicates(self):
        pool = [candidate("a", 1, "main", 1, i, 9+i, 2-i/2) for i in range(2)]
        self.assertEqual(choose(pool, "BF", 1.7)["repeat"], 1)
        self.assertEqual(choose(pool, "BF", 1.)["hit_pct"], 0)
        self.assertEqual(choose(pool, "MF", 1.7)["repeat"], 0)
        with self.assertRaises(ValueError):
            select([pool[0]] * 2, 2)

    def test_instance_clusters(self):
        pool = [candidate(f, e, "main", t, i, 9+i, 2-i/2)
                for f in ("a", "b") for e in (1, 2) for t in (3, 4) for i in range(2)]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = select(pool, 2)
            report(out, rows, (1, 2), ("a", "b"), ["main"], (3, 4), 100)
            result = read_csv(out / "contrasts.csv")[0]
            self.assertEqual(result["n_clusters"], "2")
            self.assertEqual(float(result["mean_delta"]), 1.)

    def test_pack_rejects_missing_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            for stage in ("smoke", "archive", "dev", "test"):
                target = root / stage
                target.mkdir(parents=True)
                dump(target / "metrics.json", {"k": 42})
                dump(target / "PASS.json", {"summary": {}, "lock": "mock", "files": files_in(target)})
            pack(root, "mock")
            with tarfile.open(root.parent / "trial_return.tar.gz") as tar:
                self.assertIn("trial/dev/metrics.json", tar.getnames())
            (target / "metrics.json").rename(target / "unexpected.json")
            with self.assertRaises(ValueError):
                pack(root, "mock")
