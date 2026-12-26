import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hatrag.core import (
    adaptive, brute_budget, census_average, census_docs, coarse_score,
    coarse_survival, concentration_census, dp_budget, flat_topk,
    greedy_budget, hier, multihop_census, oracle_topk, query_error_recall,
    threshold, verifier_accuracy,
)

CANON = (
    ((1, 10), (0, 0), (0, 0), (0, 0)),
    ((0, 3), (0, 3), (0, 3), (0, 3)),
    ((0, 1), (0, 1), (0, 1), (0, 1)),
    ((0, 0), (0, 0), (0, 0), (0, 0)),
)

TRAP = (((0, 9), (0, 0), (0, 0), (0, 0)),
        ((5, 5), (5, 5), (0, 0), (0, 0)),
        ((5, 5), (5, 5), (0, 0), (0, 0)))


class TestCanonical(unittest.TestCase):
    def test_dilution_counterexample(self):
        # fine stage is perfect (gold has the top fine score) yet
        # mean-coarse g=1 loses it entirely; flat and max keep it
        self.assertEqual(flat_topk(CANON, 1)["recall"], 1)
        self.assertEqual(hier(CANON, 1, 1, "mean")["recall"], 0)
        self.assertEqual(hier(CANON, 1, 1, "max")["recall"], 1)
        self.assertEqual(hier(CANON, 2, 1, "mean")["recall"], 1)

    def test_cost_accounting(self):
        self.assertEqual(flat_topk(CANON, 1)["cost"], 16)
        self.assertEqual(hier(CANON, 1, 1)["cost"], 8)   # 4 coarse + 4 fine
        self.assertEqual(hier(CANON, 2, 1)["cost"], 12)

    def test_mean_equals_sum_for_equal_doc_sizes(self):
        for doc in CANON:
            self.assertEqual(coarse_score(doc, "sum"),
                             coarse_score(doc, "mean") * len(doc))

    def test_topg_scale_invariant_threshold_not(self):
        scaled = tuple(tuple((v, 2 * s) for v, s in doc) for doc in CANON)
        self.assertEqual(hier(CANON, 1, 1)["kept_docs"],
                         hier(scaled, 1, 1)["kept_docs"])
        self.assertEqual(threshold(CANON, F(11, 4), 1)["recall"], 0)
        self.assertEqual(threshold(scaled, F(11, 4), 1)["recall"], 1)

    def test_hier_all_docs_equals_flat_recall(self):
        for docs in list(census_docs(2, 2))[:50]:
            self.assertEqual(hier(docs, 2, 2)["recall"],
                             flat_topk(docs, 2)["recall"])


class TestCensus(unittest.TestCase):
    def test_census_count(self):
        # 3^9 assignments minus the 2^9 with no gold
        self.assertEqual(sum(1 for _ in census_docs()), 3 ** 9 - 2 ** 9)

    def test_hier_beats_flat_but_cuts_gold(self):
        flat = census_average(lambda d: flat_topk(d, 3))
        h1 = census_average(lambda d: hier(d, 1, 3, "mean"))
        oracle = census_average(lambda d: oracle_topk(d, 3))
        self.assertGreater(h1["recall"], flat["recall"])
        self.assertLess(h1["cost"], flat["cost"])
        self.assertGreater(h1["cut"], F(9, 10))
        self.assertGreater(oracle["recall"], h1["recall"])

    def test_max_agg_worse_than_mean_in_census(self):
        mean = census_average(lambda d: hier(d, 1, 3, "mean"))
        mx = census_average(lambda d: hier(d, 1, 3, "max"))
        self.assertGreater(mean["recall"], mx["recall"])

    def test_threshold_cliff_and_nonmonotone(self):
        r1 = census_average(lambda d: threshold(d, F(1), 3))
        r15 = census_average(lambda d: threshold(d, F(3, 2), 3))
        r3 = census_average(lambda d: threshold(d, F(3), 3))
        self.assertGreater(r15["recall"], r1["recall"])  # non-monotone
        self.assertEqual(r3["recall"], 0)  # mean 3 needs all distractors
        self.assertEqual(r3["cut"], 1)

    def test_adaptive_ordering(self):
        looks = census_average(lambda d: adaptive(d, 3, "looks"))
        true = census_average(lambda d: adaptive(d, 3, "true"))
        never = census_average(lambda d: adaptive(d, 3, "never"))
        flat = census_average(lambda d: flat_topk(d, 3))
        self.assertLess(looks["recall"], true["recall"])
        self.assertLess(looks["cost"], true["cost"])
        self.assertEqual(never["recall"], flat["recall"])
        self.assertGreater(never["cost"], flat["cost"])


class TestBudgetDP(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        for open_cost in (0, 1, 2, 3):
            for budget in range(0, 13):
                self.assertEqual(dp_budget(TRAP, budget, open_cost),
                                 brute_budget(TRAP, budget, open_cost))

    def test_greedy_pays_opening_cost_for_trap(self):
        self.assertEqual(dp_budget(TRAP, 6, 2), 10)
        self.assertEqual(greedy_budget(TRAP, 6, 2), 5)
        self.assertEqual(greedy_budget(TRAP, 4, 2), 0)
        self.assertEqual(dp_budget(TRAP, 4, 2), 10)

    def test_open_cost_monotone(self):
        vals = [dp_budget(TRAP, 8, oc) for oc in (0, 1, 2, 3, 5)]
        self.assertEqual(vals, sorted(vals, reverse=True))


class TestMultihop(unittest.TestCase):
    def test_cross_doc_g1_impossible(self):
        res = multihop_census(same_doc=False)
        self.assertEqual(res["hier_g1"][0], 0)  # P(complete) exactly 0
        self.assertGreater(res["hier_g2"][0], 0)

    def test_same_doc_hier_beats_flat(self):
        res = multihop_census(same_doc=True)
        self.assertGreater(res["hier_g1"][0], res["flat"][0])
        self.assertLess(res["hier_g1"][2], res["flat"][2])


class TestVerifier(unittest.TestCase):
    def test_accuracy_formula(self):
        self.assertEqual(verifier_accuracy(3, F(1, 2)), F(1, 8))
        self.assertEqual(verifier_accuracy(4, F(3, 4)), F(81, 256))
        self.assertEqual(verifier_accuracy(2, F(1), false_reject=F(1, 4)),
                         F(3, 4))

    def test_ceiling_when_gold_cut(self):
        for d in range(5):
            self.assertEqual(
                verifier_accuracy(d, F(1), gold_present=False), 0)


class TestConcentration(unittest.TestCase):
    def test_partition_recalls(self):
        cc = concentration_census()
        self.assertEqual(cc["count"], 1820)
        self.assertEqual(cc["by_partition"][(4, 0, 0, 0)], 1)
        self.assertEqual(cc["by_partition"][(2, 2, 0, 0)], 1)
        self.assertEqual(cc["by_partition"][(2, 1, 1, 0)], F(3, 4))
        self.assertEqual(cc["by_partition"][(1, 1, 1, 1)], F(1, 2))
        self.assertEqual(sum(cc["dist"].values()), 1)


class TestScale(unittest.TestCase):
    def test_survival_endpoints(self):
        self.assertEqual(coarse_survival(4, 4, F(1, 2)), 1)
        self.assertEqual(coarse_survival(4, 1, F(1, 2)), F(1, 8))
        self.assertEqual(coarse_survival(16, 1, F(0)), 1)

    def test_fixed_g_does_not_scale(self):
        # per-document false-alarm p fixed => survival -> 0 as G grows
        s4 = coarse_survival(4, 2, F(1, 4))
        s16 = coarse_survival(16, 2, F(1, 4))
        s64 = coarse_survival(64, 2, F(1, 4))
        self.assertGreater(s4, s16)
        self.assertGreater(s16, s64)
        # g proportional to p*G restores it
        self.assertGreater(coarse_survival(64, 24, F(1, 4)), F(49, 50))

    def test_query_error_linear(self):
        self.assertEqual(query_error_recall(F(1, 4), F(9, 10), F(1, 10)),
                         F(7, 10))


if __name__ == "__main__":
    unittest.main()
