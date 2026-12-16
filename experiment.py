"""Статистика отдельных прогонов и пар. Запуск: python experiment.py"""

from argparse import ArgumentParser
from math import ceil, factorial, sqrt
import json

import numpy as np
from scipy.stats import skew, t
from model import BASE, CORNERS, MU, P, W, observation, window
from warmup import CASES, OUT, LENGTHS, EXTENDED, choose, save_csv
from start_check import compare_initial_states


def interval(x):
    x = np.asarray(x)
    r = len(x)
    center, s = float(x.mean()), float(x.std(ddof=1))
    q = float(t.ppf(0.975, r - 1))
    h = q * s / sqrt(r)
    return dict(
        r=r, mean=center, s=s, var=s * s, t=q, h=h, lo=center - h, hi=center + h
    )


def erlang(n, rho):
    a = n * rho
    tail = a**n / factorial(n) / (1 - rho)
    pw = tail / (sum(a**k / factorial(k) for k in range(n)) + tail)
    return pw, pw / (n * MU - a * MU)


def pilot_n(ci):
    target = 0.05 * ci["mean"]
    raw = (1.96 * ci["s"] / target) ** 2
    return dict(
        target=target, raw=raw, rounded=ceil(raw), R=min(20, max(10, ceil(raw)))
    )


def base_series(n0, L, full_run, out):
    last = ceil(1.5 * L) + W
    pilot = [
        observation(*BASE, i, n0, L + W, full=full_run)[0][: L + W].copy()
        for i in range(1001, 1011)
    ]
    rows = [
        dict(seed=1001 + i, W1000=window(y, L, 1000).mean(), W2000=window(y, L).mean())
        for i, y in enumerate(pilot)
    ]
    save_csv("pilot.csv", rows, out)
    short, full = [interval([r[col] for r in rows]) for col in ["W1000", "W2000"]]
    plan = pilot_n(full)
    R, L2 = plan["R"], ceil(1.5 * L)
    print(f"Пилот при L = {L}, R* = {R}", flush=True)
    a = [
        observation(*BASE, i, n0, last, full=full_run)[0][:last].copy()
        for i in range(2001, 2001 + R)
    ]
    x, y = [np.array([window(z, offset).mean() for z in a]) for offset in [L, L2]]
    first, second = interval(x), interval(y)
    shift = second["mean"] - first["mean"]
    if abs(shift) > first["h"]:
        print("Увеличен разгон по проверке чувствительности")
        return base_series(n0, L2, full_run, out)
    # Стационарный ориентир впервые вычисляется после выбора L и R*.
    pw, wq = erlang(*BASE)
    base_rows, series = [], []
    for j in range(5):
        print(f"Калибровка, серия {j+1}", flush=True)
        seed = 2001 + 100 * j
        vals = (
            x
            if j == 0
            else np.array(
                [
                    window(observation(*BASE, i, n0, L + W, full=full_run)[0], L).mean()
                    for i in range(seed, seed + R)
                ]
            )
        )
        ci = interval(vals)
        ci.update(
            seed=seed, rel=ci["h"] / ci["mean"], covered=ci["lo"] <= wq <= ci["hi"]
        )
        series.append(ci)
        for i, value in enumerate(vals):
            base_rows.append(
                dict(
                    series=j + 1,
                    seed=seed + i,
                    Y=value,
                    Y_longer=y[i] if j == 0 else "",
                )
            )
    save_csv("series.csv", base_rows, out)
    total = interval([r["Y"] for r in base_rows])
    total["rel"] = total["h"] / total["mean"]
    pooled = np.concatenate([window(z, L) for z in a])
    naive = interval(pooled)
    lag = np.mean([np.corrcoef(window(z, L)[:-1], window(z, L)[1:])[0, 1] for z in a])
    return dict(
        pilot=full,
        short=short,
        plan=plan,
        L=L,
        L2=L2,
        shift=shift,
        short_plan=pilot_n(short),
        sensitivity=second,
        paired_shift=interval(y - x),
        series=series,
        pw=pw,
        wq=wq,
        coverage=sum(r["covered"] for r in series),
        naive=naive,
        lag1=float(lag),
        combined=total,
    )


def warm_table(data, L, out):
    rows = []
    for case, arr in data.items():
        first = CASES[case][-1]
        for i, y in enumerate(arr):
            early, late = (window(y, k) for k in (0, L))
            rows.append(
                dict(
                    case=case,
                    seed=first + i,
                    start=np.nanmean(early),
                    warm=np.nanmean(late),
                    delta=np.nanmean(late) - np.nanmean(early),
                )
            )
    save_csv("start.csv", rows, out)
    return rows[:5]


def contrast(values, se, df):
    h = t.ppf(0.975, df) * se
    return {k: dict(mean=m, h=h, lo=m - h, hi=m + h) for k, m in values.items()}


def factorial_plan(n0, L, R, full_run, out):
    cells, rows = {}, []
    for j, (key, (n, rho)) in enumerate(CORNERS.items()):
        print(f"Факторный план, угол {key}", flush=True)
        start = 3001 + 100 * j
        z, later = [], []
        for seed in range(start, start + R):
            waits = observation(n, rho, seed, n0, ceil(1.5 * L) + W, full=full_run)[0]
            y = window(waits, L).mean()
            later.append(window(waits, ceil(1.5 * L)).mean())
            z.append(y)
            rows.append(
                dict(
                    corner=key,
                    seed=seed,
                    N=n,
                    rho=rho,
                    lam=n * rho * MU,
                    Y=y,
                    Y_longer=later[-1],
                )
            )
        with np.load(out / "curves.npz") as curves:
            expected_y = window(curves["expected_" + key], L).mean()
        cells[key] = dict(
            n=n,
            rho=rho,
            lam=n * rho * MU,
            seed=start,
            skew=float(skew(z, bias=False)),
            residual=erlang(n, rho)[1] - expected_y,
            later=interval(later),
            paired_shift=interval(np.subtract(later, z)),
            **interval(z),
            theory=erlang(n, rho)[1],
        )
    save_csv("corners.csv", rows, out)
    means = np.array([z["mean"] for z in cells.values()])
    var = np.array([z["var"] for z in cells.values()])
    mat = np.array([[-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]]) / 2
    eff = dict(zip(["A", "B", "AB"], mat @ means))
    pooled = var.mean()
    se = sqrt(pooled / R)
    df = 4 * (R - 1)
    df_w = (R - 1) * var.sum() ** 2 / (var @ var)
    # Наиболее шумный угол: дополнительно рассчитываем простые эффекты
    # при каждом значении второго фактора и консервативную ширину.
    simple = {}
    for name, (i, j) in {
        "A_low": (0, 1),
        "A_high": (2, 3),
        "B_low": (0, 2),
        "B_high": (1, 3),
    }.items():
        v1, v2 = var[i], var[j]
        freedom = (R - 1) * (v1 + v2) ** 2 / (v1**2 + v2**2)
        simple.update(
            contrast({name: means[j] - means[i]}, sqrt((v1 + v2) / R), freedom)
        )
    return dict(
        cells=cells,
        pooled=pooled,
        se=se,
        df=df,
        df_w=df_w,
        ratio=var.max() / var.min(),
        effects=contrast(eff, se, df),
        welch=contrast(eff, se, df_w),
        simple=simple,
        maxvar=contrast(eff, sqrt(var.max() / R), R - 1),
    )


def policies(n0, L, R, full_run, folder):
    pairs = min(R, 15)
    print("Сравнение дисциплин", flush=True)
    rows, errors = [], []
    for i in range(pairs):
        f, v, norm = observation(
            *BASE, 4001 + i, n0, L + W, P, paired=True, full=full_run
        )
        f0, mf = observation(*BASE, 4101 + i, n0, L + W, P, full=full_run)
        v0, mv = observation(
            *BASE, 4201 + i, n0, L + W, P, priority=True, full=full_run
        )
        a = window(f0, L, mask=mf)
        b = window(v0, L, mask=mv)
        rows.append(
            dict(
                seed=4001 + i,
                ordinary=norm[L : L + W].sum(),
                fifo=window(f, L, mask=norm).mean(),
                vip=window(v, L, mask=norm).mean(),
                all_fifo=window(f, L).mean(),
                all_vip=window(v, L).mean(),
                early_fifo=window(f, 0, mask=norm).mean(),
                early_vip=window(v, 0, mask=norm).mean(),
                seed_f=4101 + i,
                seed_v=4201 + i,
                ind_fifo=a.mean(),
                ind_vip=b.mean(),
            )
        )
        if i < 10:
            h = 1.96 * sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            d = b.mean() - a.mean()
            errors.append(
                dict(
                    seed_f=4101 + i,
                    seed_v=4201 + i,
                    n_f=len(a),
                    n_v=len(b),
                    fifo=a.mean(),
                    vip=b.mean(),
                    sd_f=a.std(ddof=1),
                    sd_v=b.std(ddof=1),
                    D=d,
                    h=h,
                    lo=d - h,
                    hi=d + h,
                    positive=bool(d > 0),
                )
            )
    for r in rows:
        for prefix in ("", "ind_", "early_", "all_"):
            r[prefix + "D"] = r[prefix + "vip"] - r[prefix + "fifo"]
    save_csv("policies.csv", rows, folder)

    def col(name):
        return np.array([r[name] for r in rows])

    out = {}
    for key, pr in [
        ("paired", ""),
        ("independent", "ind_"),
        ("control", "all_"),
        ("A2", "early_"),
    ]:
        fifo, vip = col(pr + "fifo"), col(pr + "vip")
        out[key] = dict(
            fifo=fifo.mean(),
            vip=vip.mean(),
            **interval(vip - fifo),
            corr=np.corrcoef(fifo, vip)[0, 1],
        )
    # Альтернативная проверка независимой разности без условной нумерации пар.
    vf, vv = (col(k).var(ddof=1) for k in ("ind_fifo", "ind_vip"))
    df = (pairs - 1) * (vf + vv) ** 2 / (vf**2 + vv**2)
    out["ind_welch"] = contrast(
        {"D": out["independent"]["mean"]}, sqrt((vf + vv) / pairs), df
    )["D"]
    out["ind_welch"].update(
        df=df,
        s=sqrt(vf + vv),
        var_f=vf,
        var_v=vv,
        h_ratio=out["ind_welch"]["h"] / out["paired"]["h"],
    )
    early = col("early_D")
    out["A2"].update(
        positive=int(np.sum(early > 0)),
        min=float(early.min()),
        groups=[interval(g) for g in np.array_split(early, 3)],
    )
    for label in ("fifo", "vip", "D"):
        out["shift_" + label] = interval(col("early_" + label) - col(label))
    out["leave_one"] = [
        interval(np.delete(col("early_D"), j))["lo"] for j in range(pairs)
    ]
    center = out["paired"]["mean"]
    for e in errors:
        e["covered"] = bool(e["lo"] <= center <= e["hi"])
        e["positive_ci"] = bool(e["lo"] > 0)
    out["A1"] = errors
    out["n_pos"] = sum(e["positive"] for e in errors)
    out["n_cover"] = sum(e["covered"] for e in errors)
    out["n_sig"] = sum(e["positive_ci"] for e in errors)
    out["n_neg"] = sum(bool(e["hi"] < 0) for e in errors)
    out["h_A1"] = np.mean([z["h"] for z in errors])
    out["sd_one_pair"] = np.std([z["D"] for z in errors], ddof=1)
    out["ind10"] = interval([z["D"] for z in errors])
    out["avg_naive_se"] = out["h_A1"] / 1.96
    out["h_ratio"] = out["independent"]["h"] / out["paired"]["h"]
    out["weighted_n"] = [int(col("ordinary").min()), int(col("ordinary").max())]
    save_csv("A1_A3.csv", errors, folder)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="моделировать все n0 поступлений и в частях 3–5",
    )
    parser.add_argument(
        "--extended", action="store_true", help="контрольное продление до 1 536 000"
    )
    args = parser.parse_args()
    limits = EXTENDED if args.extended else LENGTHS
    out = OUT.with_name(
        "results_extended"
        if args.extended
        else "results_full" if args.full else "results"
    )
    warm, data = choose(limits, out)
    n0 = warm["n0"]
    history = compare_initial_states(data, n0, warm["L"], out)
    base = base_series(n0, warm["L"], args.full, out)
    L, R = base["L"], base["plan"]["R"]
    if L != warm["L"]:
        history = compare_initial_states(data, n0, L, out)
    starts = warm_table(data, L, out)
    del data
    first = base["series"][0]
    print(
        f"База: {first['mean']:.4f} ± {first['h']:.4f} мин, "
        f"h / среднее = {first['rel']:.2%}, накрытий {base['coverage']} из 5",
        flush=True,
    )
    if base["coverage"] < 3:
        raise RuntimeError("Требуется проверка систематического смещения")
    factory = factorial_plan(n0, L, R, args.full, out)
    assert factory["effects"]["A"]["mean"] < 0 < factory["effects"]["B"]["mean"]
    pol = policies(n0, L, R, args.full, out)
    for name, z in factory["effects"].items():
        print(f"Эффект {name}: {z['mean']:+.4f} ± {z['h']:.4f} мин")
    for label, key in [
        ("Парная разность", "paired"),
        ("Независимая разность", "independent"),
        ("Все клиенты", "control"),
        ("Без разгона", "A2"),
    ]:
        z = pol[key]
        print(f"{label}: {z['mean']:+.4f} ± {z['h']:.4f} мин")
    print(
        f"Знак A3 совпал в {pol['n_pos']} из 10 пар. "
        f"Интервалы A1 накрыли парную оценку в {pol['n_cover']} из 10 пар."
    )
    results = dict(
        n0=n0,
        L=L,
        W=W,
        R=R,
        start=starts,
        base=base,
        history=history,
        factorial=factory,
        policies=pol,
    )
    (out / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    from figures import draw

    draw(results, out)
    print(f"Результаты в папке {out.name}")


if __name__ == "__main__":
    main()
