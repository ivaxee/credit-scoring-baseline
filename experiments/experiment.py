"""Проверка правил классификации на Statlog (German Credit Data)."""
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata

from logistic import fit, sigmoid

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
HASH = "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871"
NUMERIC = (1, 4, 7, 10, 12, 15, 17)  # нумерация с нуля
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 2026
BOOTSTRAPS = 10_000
REPEATS = 30
COST = 5


def read_data():
    path = ROOT / "german.data"
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            raw = ZipFile(BytesIO(response.read())).read("german.data")
        if hashlib.sha256(raw).hexdigest() != HASH:
            raise ValueError("Исходный файл UCI изменился")
        path.write_bytes(raw)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise ValueError("Контрольная сумма german.data не совпадает")
    rows = np.loadtxt(BytesIO(data), dtype=str)
    y = (rows[:, -1] == "2").astype(int)
    if rows.shape != (1000, 21) or y.sum() != 300:
        raise ValueError("Неожиданный размер выборки или доля класса")
    return rows[:, :-1], y


def encode(train, test):
    """Индикаторы всех категорий. Статистика и словари только из обучения."""
    numeric = train[:, NUMERIC].astype(float)
    mean, std = numeric.mean(axis=0), numeric.std(axis=0)
    std[std == 0] = 1
    levels = {j: np.unique(col) for j, col in enumerate(train.T) if j not in NUMERIC}

    def transform(rows):
        z = (rows[:, NUMERIC].astype(float) - mean) / std
        indicators = [rows[:, j, None] == values for j, values in levels.items()]
        return np.column_stack([np.ones(len(rows)), z, *indicators])

    return transform(train), transform(test)


def split(y, seed):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    n = [3 * len(g) // 10 for g in groups]
    train = np.concatenate([g[k:] for g, k in zip(groups, n)])
    test = np.concatenate([g[:k] for g, k in zip(groups, n)])
    return train, test


def scores(rows, y, seed, lam=0.005):
    train, test = split(y, seed)
    X, T = encode(rows[train], rows[test])
    p = sigmoid(T @ fit(X, y[train], lam))
    q = sigmoid(T @ fit(X, y[train], lam, positive_weight=COST))
    return test, p, q


def auc(y, s):
    n = y.sum()
    return (rankdata(s)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def losses(y, flag):
    return ((1 - y) * flag) + COST * (y * ~flag)


def stats(y, flag):
    fp = ((y == 0) & flag).sum()
    fn = ((y == 1) & ~flag).sum()
    return dict(fp=fp, fn=fn, recall=1 - fn / y.sum(), accuracy=1 - (fp + fn) / len(y),
                cost=fp + COST * fn)


def strategies(p, q):
    return dict(half=p >= .5, threshold=p >= 1 / (1 + COST), weighted=q >= .5)


def risk_groups(y, p):
    """Границы групп совпадают с двумя порогами из статьи."""
    groups = np.searchsorted([1 / (1 + COST), .5], p, side='right')
    for i, label in enumerate(('low', 'middle', 'high')):
        mask = groups == i
        if mask.any():
            yield dict(group=label, count=mask.sum(), bad=y[mask].sum(),
                       predicted=p[mask].mean(), observed=y[mask].mean())


def paired_bootstrap(y, flags):
    """Бутстреп с сохранением числа наблюдений каждого класса и общих индексов."""
    rng = np.random.default_rng(42)
    idx = np.column_stack([rng.choice(np.flatnonzero(y == label), (BOOTSTRAPS, (y == label).sum()))
                           for label in (0, 1)])
    total = {k: losses(y, v)[idx].sum(axis=1) for k, v in flags.items()}
    for a, b in [('threshold', 'half'), ('weighted', 'half'), ('weighted', 'threshold')]:
        diff = total[a] - total[b]
        low, high = np.quantile(diff, [.025, .975])
        yield dict(pair=f'{a}-{b}', lower=low, upper=high)


def write_csv(name, records):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, target = read_data()
    test, p, q = scores(rows, target, SEED)
    y = target[test]
    flags = strategies(p, q)
    summary = []
    for key, flag in flags.items():
        area = auc(y, q if key == 'weighted' else p)
        summary.append(dict(rule=key, **stats(y, flag), auc=area, gini=2 * area - 1))
    write_csv('metrics.csv', summary)
    write_csv('intervals.csv', list(paired_bootstrap(y, flags)))
    calibration = []
    for label, estimate in [('p', p), ('q', q), ('adjusted', q / (COST - (COST - 1) * q))]:
        calibration.append(dict(estimate=label, mean=estimate.mean(),
                                brier=np.mean((estimate - y)**2)))
    write_csv('probabilities.csv', calibration)
    write_csv('risk_groups.csv', list(risk_groups(y, p)))
    write_csv('predictions.csv', [dict(row=i + 1, y=target[i], p=a, q=b) for i, a, b in zip(test, p, q)])
    write_csv('thresholds.csv', [dict(threshold=t, **stats(y, p >= t))
                                 for t in sorted(set(np.arange(101) / 100) | {1 / (1 + COST)})])

    runs, decisions = [], []
    for seed in range(SEED + 1, SEED + 1 + REPEATS):
        index, p, q = scores(rows, target, seed)
        rules = strategies(p, q)
        for k, row in enumerate(index):
            decisions.append(dict(seed=seed, row=row + 1, y=target[row], p=p[k], q=q[k],
                                  threshold=int(rules['threshold'][k]),
                                  weighted=int(rules['weighted'][k])))
        costs = {k: losses(target[index], v).sum() for k, v in rules.items()}
        runs.append(dict(seed=seed, **costs, disagreements=(rules['threshold'] != rules['weighted']).sum(),
                         auc=auc(target[index], p), weighted_auc=auc(target[index], q)))
    write_csv('repeats.csv', runs)
    write_csv('repeat_decisions.csv', decisions)


if __name__ == '__main__':
    main()
