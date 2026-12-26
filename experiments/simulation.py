"""Модельные данные с известным условным риском."""
from io import StringIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiment import COST, RESULTS, ROOT, write_csv
from logistic import fit, sigmoid


def population(rng, size):
    x1, x2 = rng.standard_normal((2, size))
    X = np.column_stack((np.ones(size), x1, x2, x1**2 - 1))
    logits = -1.5 + 1.2 * x1 - .8 * x2
    return X, sigmoid(logits), sigmoid(logits + 1.25 * X[:, 3])


def compare(X, y, T, risk):
    lam = 1 / len(y)
    a = sigmoid(T @ fit(X, y, lam)) >= 1 / (1 + COST)
    b = sigmoid(T @ fit(X, y, lam, positive_weight=COST)) >= .5
    optimum = np.minimum(COST * risk, 1 - risk)

    def excess(flag):
        expected = np.where(flag, 1 - risk, COST * risk)
        return 100 * (expected - optimum).mean()

    return dict(disagree_pct=100 * np.mean(a != b), excess_threshold=excess(a),
                excess_weighted=excess(b))


def export_samples(samples):
    """Сохранить общий контроль и первую пару обучающих выборок каждого размера."""
    with ZipFile(ROOT / 'synthetic.zip', 'w') as archive:
        for name, (header, values) in samples.items():
            buf = StringIO()
            np.savetxt(buf, values, delimiter=',', header=header, comments='', fmt='%.17g')
            archive.writestr(ZipInfo(name), buf.getvalue(), compress_type=ZIP_DEFLATED)


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(202612)
    T, linear_test, nonlinear_test = population(rng, 50_000)
    samples = {'control.csv': ('x1,x2,p_linear,p_quadratic',
                               np.column_stack((T[:, 1:3], linear_test, nonlinear_test)))}
    stats, full = [], []
    for n in (500, 20_000):
        by_case = {'linear': [], 'omitted': [], 'included': []}
        for rep in range(100):
            X, p, r = population(rng, n)
            u = rng.random(n)
            if rep == 0:
                samples[f'train_{n}.csv'] = ('x1,x2,y_linear,y_quadratic',
                                            np.column_stack((X[:, 1:3], u < p, u < r)))
            for name, cols, y, risk in (
                ('linear', 3, u < p, linear_test),
                ('omitted', 3, u < r, nonlinear_test),
                ('included', 4, u < r, nonlinear_test),
            ):
                row = compare(X[:, :cols], y, T[:, :cols], risk)
                by_case[name].append(row)
                full.append(dict(n=n, case=name, repeat=rep + 1, **row))
        for name, group in by_case.items():
            means = {k: np.mean([r[k] for r in group]) for k in group[0]}
            stats.append(dict(n=n, case=name, **means))
    write_csv("simulation_runs.csv", full)
    write_csv("simulation.csv", stats)
    export_samples(samples)


if __name__ == "__main__":
    main()
