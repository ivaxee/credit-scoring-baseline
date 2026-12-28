import csv
import unittest
from itertools import combinations

import numpy as np
from experiment import RESULTS, auc, encode, losses, read_data, risk_groups, split, stats, strategies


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


class PublishedResultsTests(unittest.TestCase):
    def test_repeat_decisions(self):
        _, y = read_data()
        data = np.genfromtxt(RESULTS / 'repeat_decisions.csv', delimiter=',', names=True,
                             dtype=None, encoding='utf-8')
        samples = []
        with (RESULTS / 'repeats.csv').open(encoding='utf-8') as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(data), 30 * 300)
        for run in runs:
            seed = int(run['seed'])
            group = data[data['seed'] == seed]
            rows = group['row'] - 1
            np.testing.assert_array_equal(rows, split(y, seed)[1])
            np.testing.assert_array_equal(group['y'], y[rows])
            samples.append(set(rows))
            rules = strategies(group['p'], group['q'])
            for name, flag in rules.items():
                if name != 'half':
                    np.testing.assert_array_equal(group[name], flag)
                self.assertEqual(losses(group['y'], flag).sum(), int(run[name]))
            diff = rules['threshold'] != rules['weighted']
            self.assertEqual(diff.sum(), int(run['disagreements']))
        overlaps = [len(a & b) for a, b in combinations(samples, 2)]
        self.assertEqual(len(overlaps), 435)
        self.assertAlmostEqual(np.mean(overlaps), 90.09, places=2)

    def test_equal_cost_example(self):
        with (RESULTS / 'repeat_decisions.csv').open(encoding='utf-8') as file:
            cases = [r for r in csv.DictReader(file)
                     if r['seed'] == '2038' and r['threshold'] != r['weighted']]
        self.assertEqual(len(cases), 10)
        for name, bad, good in [('threshold', {332, 475}, 6), ('weighted', {425}, 1)]:
            rejected = [r for r in cases if r[name] == '1']
            self.assertEqual({int(r['row']) for r in rejected if r['y'] == '1'}, bad)
            self.assertEqual(sum(r['y'] == '0' for r in rejected), good)
