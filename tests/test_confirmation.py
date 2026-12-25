import unittest

from confirmation.design import select
from confirmation.rules import dispatch, RULES
from ijpr_analysis import candidate
from ijpr_repair import Case, validate


class ConfirmationTests(unittest.TestCase):
    def test_resume_uninterrupted_priority_and_queue(self):
        case = Case([0, 1, 2], [{0:5},{0:4},{0:1}], (0.,1.,3.), [[(2.,7.)]])
        ref = [(0,0,5),(0,5,9),(0,9,10)]
        for pair in RULES:
            result = dispatch(case, pair)
            self.assertEqual(result[0], (0,0.,10.))
            self.assertEqual(validate(case,result,ref)[0], 15)
            self.assertEqual(result[1][1],10 if pair=="FIFO_EA" else 11)

    def test_future_outage_does_not_change_first_route(self):
        case = Case([0], [{0:3,1:4}], (0.,), [[(1.,9.)],[]])
        self.assertEqual(dispatch(case,"SPT_CT"),[(0,0.,11.)])
        case.down = [[(0.,9.)],[]]
        self.assertEqual(dispatch(case,"SPT_CT"),[(1,0.,4.)])
        self.assertEqual(dispatch(case,"SPT_ET"),[(0,9.,12.)])

    def test_machine_wait_vs_duration(self):
        case = Case([0,1], [{0:4},{0:1,1:3}], (0.,0.), [[],[]])
        self.assertEqual(dispatch(case,"SPT_CT")[1], (1,0.,3.))
        self.assertEqual(dispatch(case,"SPT_ET")[1], (0,0.,1.))

    def test_prefixes(self):
        routes = [candidate("x", 1, "reroute", 0, i, 5-i, 1.) for i in range(2)]
        main = [candidate("x",1,"main",9,i,21-i,1.) for i in range(20)]
        pools = {("reroute",0):{("x",):routes}, ("main",9):{("x",):main}}
        results = {r["method"]:r for r in select("p03","x",1,pools,[9])}
        self.assertEqual(len(results),11)
        for name, expected in [("main20",2),("shift19",3),("pooled18_2",4)]:
            self.assertEqual(results[name]["count"],20)
            self.assertEqual(results[name]["makespan"],expected)

    def test_ineligible_repair_not_selected(self):
        routes = [candidate("x", 1, "reroute", 0, i, 1+i, 2.-i) for i in range(2)]
        main = [candidate("x",1,"main",9,i,30-i,1.) for i in range(20)]
        pools = {("reroute",0):{("x",):routes}, ("main",9):{("x",):main}}
        results = {r["method"]:r for r in select("p03","x",1,pools,[9])}
        self.assertEqual(results["shift19"]["source"],"main")
        self.assertEqual(results["pooled18_2"]["repeat"],1)
