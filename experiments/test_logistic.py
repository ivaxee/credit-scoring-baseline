import unittest
import numpy as np
from logistic import derivatives, fit, objective, sigmoid


class LogisticTests(unittest.TestCase):
    def test_derivatives(self):
        X = np.array([[1., 0, -1], [1., 1, -3], [1., -1, 2], [1., 1, 4]])
        y = np.array([0., 1, 1, 0])
        args = X, y, np.array([.1, .4, .4, .1]), .01
        b = np.array([.5, .2, -.8])
        grad, hess = derivatives(b, *args)
        h = 1e-5
        for j, d in enumerate(h * np.eye(len(b))):
            slope = (objective(b + d, *args) - objective(b - d, *args)) / (2 * h)
            curvature = (derivatives(b + d, *args)[0] - derivatives(b - d, *args)[0]) / (2 * h)
            self.assertAlmostEqual(grad[j], slope, places=8)
            np.testing.assert_allclose(hess[:, j], curvature, atol=1e-8)

    def test_intercept(self):
        X = np.ones((4, 1))
        y = [0, 0, 0, 1]
        self.assertAlmostEqual(sigmoid(fit(X, y)[0]), .25)
        self.assertAlmostEqual(sigmoid(fit(X, y, positive_weight=5)[0]), 5 / 8)

    def test_extreme_scores(self):
        np.testing.assert_allclose(sigmoid(np.array([-1e4, 0., 1e4])), [0, .5, 1])

    def test_collinear_features(self):
        X = np.array([[1, 0, 0], [1, 1, 1], [1, 2, 2], [1, 3, 3]])
        b = fit(X, [0, 0, 1, 1])
        self.assertAlmostEqual(b[1], b[2])
        self.assertGreater(b[1], 0)
