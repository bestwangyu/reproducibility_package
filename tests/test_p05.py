import json
import unittest

import torch

from evaluate_constrained_pilot import load_policy
from ijpr_analysis import ROOT
from ijpr_repair import Case
from p05.events import observe, initial, simulate
from p05.planner import locked, publish_new


class ObservationTests(unittest.TestCase):
    def test_prefix(self):
        a = Case([0,1], [{0:5},{0:7}], (0.,3.), [[(1.,6.)]])
        b = Case([0,1], [{0:5},{0:9}], (0.,4.), [[(1.,8.)]])
        self.assertEqual(observe(a,2.), observe(b,2.))
        self.assertEqual(observe(a,2.)[0].down, [[(1.,4.)]])
        self.assertNotEqual(observe(a,3.), observe(b,3.))

    def test_interrupt(self):
        world = Case([0,0], [{0:7},{0:5}], (0.,), [[(3.,8.)]])
        ref = [(0,0.,7.), (0,7.,12.)]
        result = simulate(world,ref,None,"shift",[11])
        self.assertEqual(result["schedule"],[(0,0.,12.),(0,12.,17.)])
        self.assertEqual(locked(observe(world,3.)[0],{0:(0,0.)})[0][0], (0,0.,9.))

    def test_arrival_preserves_reference(self):
        known = Case([0,1], [{0:4},{0:2,1:3}], (0.,2.), [[],[]])
        ref = [(0,0.,4.)]
        self.assertEqual(publish_new(known,2.,ref), ref+[(1,2.,5.)])

    def test_counterfactual_prefix_with_actual_checkpoints(self):
        torch.set_num_threads(1)
        cfg = json.loads((ROOT/"config.json").read_text())
        cpu = torch.device("cpu")
        g = load_policy(cfg,cpu,ROOT/"checkpoints/main/main_seed_20260805.pt",3)
        base = load_policy(cfg,cpu,ROOT/"checkpoints/base/reference_save_10_5.pt",0)
        def prefix(release, repair, extra, later):
            world = Case([0,0,1,1,2], [{0:6},{1:3},{1:4},{0:2},{2:extra}],
                         (0.,0.,release), [[(1.,repair)],[(later,later+2)],[],[],[]])
            ref = initial(base,world)
            run = simulate(world,ref,g,"shift19",[23])
            return [(r["time"],r["forecast_hash"],r["reference_hash"])
                    for r in run["history"] if r["time"]<4.]
        first = prefix(4.,5.,6,7.)
        self.assertEqual([x[0] for x in first],[0.,1.,3.])
        self.assertEqual(first,prefix(6.,9.,1,11.))
