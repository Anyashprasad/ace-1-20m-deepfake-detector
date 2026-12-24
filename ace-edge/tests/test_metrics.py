import math
import unittest

import numpy as np

from ace_edge.metrics import average_precision, binary_auc, coverage_selective_risk


class RankingMetricTests(unittest.TestCase):
    def test_known_ranking(self):
        # Reference values from sklearn's roc_auc_score / average_precision_score docs.
        truth, scores = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
        self.assertAlmostEqual(binary_auc(truth, scores), 0.75)
        self.assertAlmostEqual(average_precision(truth, scores), 5 / 6)

    def test_constant_scores_carry_no_information_in_any_row_order(self):
        for truth in ([1, 1, 0, 0], [0, 0, 1, 1]):
            self.assertAlmostEqual(binary_auc(truth, [0.5] * 4), 0.5)
            self.assertAlmostEqual(average_precision(truth, [0.5] * 4), 0.5)

    def test_single_class_is_undefined(self):
        self.assertTrue(math.isnan(binary_auc([0, 0], [0.1, 0.2])))
        self.assertTrue(math.isnan(average_precision([0, 0], [0.1, 0.2])))

    def test_selective_risk_drops_least_reliable_first(self):
        probabilities = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]])
        full, half = coverage_selective_risk([0, 0], probabilities, [0.9, 0.1], coverages=(1, 0.5))
        self.assertEqual(full["selective_risk"], 0.5)
        self.assertEqual(half["selective_risk"], 0.0)


if __name__ == "__main__":
    unittest.main()
