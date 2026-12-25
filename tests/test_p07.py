import unittest
from pathlib import Path

import numpy as np

from ijpr_repair import Case
from p05.events import observe
from p07.online import exact_active
from p07.run import jobs_for
from p07.stats import cube, holm


class P07Tests(unittest.TestCase):
    def test_only_active_end_revealed(self):
        x = Case([0,1],[{0:1}, {0:3}],(0.,8.),[[(1.,6.),(10.,12.)]])
        y = Case([0,1],[{0:1}, {0:9}],(0.,9.),[[(1.,6.),(11.,14.)]])
        self.assertEqual(exact_active(x,2.),exact_active(y,2.))
        self.assertEqual(exact_active(x,2.)[0].down,[[(1.,6.)]])
        self.assertEqual(observe(x,2.)[0].down,[[(1.,4.)]])
        self.assertEqual(exact_active(x,6.),observe(x,6.))

    def test_holm(self):
        np.testing.assert_allclose(holm([.02,.05,.01,.8]),[.06,.1,.04,.8])

    def test_pairing(self):
        row = dict(file_name="f", method="m",eval_seed=1,train_seed=2,
                   makespan=10,stability_cost=1,hit_pct=100,excess=0)
        args = (["m"],["f"],[1],[2])
        self.assertEqual(cube([row],*args)["m"].shape,(1,1,1,4))
        for rows in ([],[row,row]):
            with self.assertRaises(ValueError):
                cube(rows,*args)

    def test_grid(self):
        jobs = list(jobs_for(Path("."),"lock","formal",(100,0,[1,2,3],[4,5,6])))
        self.assertEqual(len(set(jobs)),3900)
        self.assertEqual(sum(job[-2]=="reward_only" for job in jobs),1800)
        self.assertEqual(sum(job[-1]=="shift" for job in jobs),300)
