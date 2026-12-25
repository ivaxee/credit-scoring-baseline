"""Двоичная логистическая регрессия с L2-штрафом. Первый столбец X — единицы."""
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


def objective(beta, X, y, weights, lam):
    z = X @ beta
    loss = weights @ np.logaddexp(0.0, (1 - 2 * y) * z)
    return loss + 0.5 * lam * (beta[1:] @ beta[1:])


def derivatives(beta, X, y, weights, lam):
    p = sigmoid(X @ beta)
    grad = X.T @ (weights * (p - y))
    grad[1:] += lam * beta[1:]
    curvature = weights * p * (1 - p)
    hess = (X.T * curvature) @ X
    hess.flat[X.shape[1] + 1::X.shape[1] + 1] += lam
    return grad, hess


def fit(X, y, lam=0.005, positive_weight=1.0, tol=1e-8):
    """Метод Ньютона с дроблением шага по правилу Армихо."""
    y = np.asarray(y, dtype=float)
    if lam <= 0 or positive_weight <= 0 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Нужны два класса 0 и 1, положительные штраф и вес")
    if X.shape[0] != y.size or not np.all(X[:, 0] == 1):
        raise ValueError("Проверьте размер выборки и столбец свободного члена")
    weights = np.where(y == 1, positive_weight, 1.0)
    weights /= weights.sum()
    beta = np.zeros(X.shape[1])
    for _ in range(60):
        grad, hess = derivatives(beta, X, y, weights, lam)
        if np.max(np.abs(grad)) < tol:
            return beta
        direction = np.linalg.solve(hess, grad)
        loss = objective(beta, X, y, weights, lam)
        slope = grad @ direction
        step = 1.0
        while step > 2**-30:
            candidate = beta - step * direction
            if objective(candidate, X, y, weights, lam) <= loss - 1e-4 * step * slope:
                beta = candidate
                break
            step *= 0.5
        else:
            raise RuntimeError("Не удалось выбрать шаг")
    raise RuntimeError("Не достигнута заданная точность")
