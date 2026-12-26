import unittest
import numpy as np
from experiment import auc, encode, losses, risk_groups, split, stats, strategies


class ExperimentTests(unittest.TestCase):
    def test_stratified_holdout(self):
        y = np.repeat([0, 1], [700, 300])
        train, test = split(y, 2026)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(1000))
        self.assertEqual(len(train), 700)
        self.assertEqual(y[test].sum(), 90)

    def test_train_only(self):
        train = np.array([['A', '1'], ['B', '3']])
        test = np.array([['C', '7']])
        # Остальные числовые колонки постоянны.
        train = np.column_stack((train, np.full((2, 18), '1')))
        test = np.column_stack((test, np.full((1, 18), '1')))
        X, T = encode(train, test)
        np.testing.assert_array_equal(X[:, 1], [-1, 1])
        np.testing.assert_array_equal(T[0, 1:10], [5, 0, 0, 0, 0, 0, 0, 0, 0])

    def test_auc_half_credit_for_ties(self):
        self.assertEqual(auc(np.array([1, 0, 0]), np.array([.5, .5, .3])), .75)

    def test_cost_direction(self):
        y = np.array([1, 1, 0, 0])
        flag = np.array([False, True, False, True])
        np.testing.assert_array_equal(losses(y, flag), [5, 0, 0, 1])
        self.assertEqual(stats(y, flag)['cost'], 6)

    def test_threshold_equality(self):
        p = np.array([0, 1 / 6, .3, .5, 1])
        q = 5 * p / (1 + 4 * p)
        rules = strategies(p, q)
        np.testing.assert_array_equal(rules['threshold'], [False, True, True, True, True])
        np.testing.assert_array_equal(rules['threshold'], rules['weighted'])

    def test_risk_groups_at_cutoffs(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, 1 / 6, .3, .5])
        groups = list(risk_groups(y, p))
        self.assertEqual([r['count'] for r in groups], [1, 2, 1])
        self.assertEqual([r['observed'] for r in groups], [0, .5, 1])
        self.assertAlmostEqual(groups[1]['predicted'], (1 / 6 + .3) / 2)
