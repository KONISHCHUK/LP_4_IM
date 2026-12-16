"""Проверка влияния условий старта на совпадающих входных потоках."""

import numpy as np

from model import Calls, W, generate, simulate
from warmup import CASES, OUT, save_csv

HISTORY = 6000
TOLERANCE = 1e-8


def with_history(n, rho, seed, count, p):
    """Последний приход предыстории приходится на нулевой момент."""
    previous = generate(n, rho, seed + 10000, HISTORY, p)
    past = previous.arrival - previous.arrival[-1]
    extra = 256
    while True:
        main = generate(n, rho, seed, count + extra, p)
        both = Calls(
            np.r_[past, main.arrival],
            np.r_[previous.vip, main.vip],
            np.r_[previous.service, main.service],
        )
        try:
            waits = simulate(both, n, p > 0, HISTORY + count)
            return waits[HISTORY:]
        except BufferError:
            extra *= 2


def compare_initial_states(cold, n0, L, out=OUT):
    """Сравниваем по одному и тому же номеру поступления. L не подбираем."""
    rows, summary = [], {}
    for name, (n, rho, p, first) in CASES.items():
        print(f"Проверка влияния предыстории {name}", flush=True)
        for j in range(5):
            seed = first + j
            y = cold[name][j, :n0]
            z = with_history(n, rho, seed, n0, p)
            valid = np.isfinite(y)
            gap = np.where(valid, y - z, 0.0)
            different = np.flatnonzero(np.abs(gap) > TOLERANCE) + 1
            ids = slice(L, L + W)
            rows.append(
                dict(
                    case=name,
                    seed=seed,
                    seed_history=seed + 10000,
                    count=n0,
                    compared=int(valid.sum()),
                    last=int(different[-1]) if different.size else 0,
                    different=int(len(different)),
                    window_count=int(valid[ids].sum()),
                    window_diff=int((np.abs(gap[ids]) > TOLERANCE).sum()),
                    window_max=float(np.max(np.abs(gap[ids]))),
                    window_delta=float(gap[ids].sum() / valid[ids].sum()),
                )
            )
        summary[name] = dict(
            max_last=max(r["last"] for r in rows[-5:]),
            compared=sum(r["window_count"] for r in rows[-5:]),
            differences=sum(r["window_diff"] for r in rows[-5:]),
            worst=max(r["window_max"] for r in rows[-5:]),
        )
    save_csv("history.csv", rows, out)
    return summary
