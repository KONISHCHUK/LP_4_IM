"""Внешняя проверка сохранённых значений Y исходной моделью ЛП № 3."""

from pathlib import Path
import csv
import json
from statistics import fmean
import numpy as np
import callcenter_lp3
from model import BASE, MU, P, W, CORNERS, generate
from warmup import OUT


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    result = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    L = result["L"]
    L2 = result["base"]["L2"]
    errors = []
    checks = 0

    def observe(seed, *keys, point=BASE, p=0.0, priority=False):
        nonlocal checks
        checks += 1
        n, rho = point
        end = max(start + w for _, start, w, _ in keys)
        calls = generate(n, rho, int(seed), end + 500, p)
        fixed = [
            (float(t), int(not vip), float(s))
            for t, vip, s in zip(calls.arrival, calls.vip, calls.service)
        ]
        log = callcenter_lp3.run(n, calls=fixed, use_priority=priority)["log"]
        last_start = max(b for i, _, a, b, _ in log if i < end)
        if last_start >= fixed[-1][0]:
            raise RuntimeError("Требуется более длинный входной поток")
        for value, start, width, regular in keys:
            z = [
                b - a
                for i, kind, a, b, _ in log
                if start <= i < start + width
                and (not regular or kind == callcenter_lp3.REGULAR)
            ]
            if not regular:
                assert len(z) == width
            err = abs(float(value) - fmean(z))
            if err > 1e-9:
                raise ValueError((seed, start, value, fmean(z)))
            errors.append(err)

    for r in rows("pilot.csv"):
        observe(r["seed"], (r["W1000"], L, 1000, False), (r["W2000"], L, W, False))
    for r in rows("series.csv"):
        keys = [(r["Y"], L, W, False)]
        if r["Y_longer"]:
            keys.append((r["Y_longer"], L2, W, False))
        observe(r["seed"], *keys)
    for r in rows("corners.csv"):
        assert abs(float(r["lam"]) - int(r["N"]) * MU * float(r["rho"])) < 1e-12
        observe(
            r["seed"],
            (r["Y"], L, W, False),
            (r["Y_longer"], L2, W, False),
            point=CORNERS[r["corner"]],
        )
    for r in rows("policies.csv"):
        for mode, name, column in [(False, "fifo", "seed_f"), (True, "vip", "seed_v")]:
            observe(
                r["seed"],
                (r[name], L, W, True),
                (r["all_" + name], L, W, False),
                (r["early_" + name], 0, W, True),
                p=P,
                priority=mode,
            )
            observe(r[column], (r["ind_" + name], L, W, True), p=P, priority=mode)
    text = (
        f"Проверка на SimPy по журналу ЛП № 3\n"
        f"Число прогонов для сопоставления — {checks}\n"
        f"Сопоставлено средних — {len(errors)}\n"
        f"Наибольшая абсолютная разница — {max(errors):.4g} мин\n"
    )
    print(text)
    (OUT / "check.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
