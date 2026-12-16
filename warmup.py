"""Выбор разгона без использования стационарной формулы Эрланга."""

import csv
import json
from pathlib import Path

import numpy as np
from model import BASE, CORNERS, MU, P, W, run

OUT = Path(__file__).resolve().parent / "results"
LENGTHS = tuple(6000 * 2**i for i in range(5))
EXTENDED = LENGTHS + (192000, 384000, 768000, 1536000)
WIDTHS = (500, 100, 20)
CASES = {
    "base": (*BASE, 0, 101),
    "-+": (*CORNERS["-+"], 0, 201),
    "vip": (*BASE, P, 301),
    "--": (*CORNERS["--"], 0, 401),
    "+-": (*CORNERS["+-"], 0, 501),
    "++": (*CORNERS["++"], 0, 601),
}


def save_csv(name, rows, out=OUT):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ma(x, w):
    """Полное окно справа заканчивается номером j. Нулевой индекс не занят."""
    good = np.isfinite(x)
    sums = np.r_[0.0, np.cumsum(np.where(good, x, 0.0))]
    counts = np.r_[0, np.cumsum(good)]
    den = counts[w:] - counts[:-w]
    y = np.full(len(x) + 1, np.nan)
    np.divide(sums[w:] - sums[:-w], den, out=y[w:], where=den > 0)
    return y


def changes(x, w):
    moving = ma(x, w)
    first, last = moving[: -2 * w], moving[2 * w :]
    valid = (first > 0) & np.isfinite(last)
    delta = np.full_like(first, np.inf)
    np.divide(np.abs(last - first), first, out=delta, where=valid)
    return delta


def scan(x, w):
    """Одновременно проверяет «для всех j» для всех возможных длин.

    В позиции j массив bad хранит номер последнего нарушения до j
    включительно. Условие выполнено с bad[j]+1, только если окно помещается.
    """
    d = changes(x, w)
    j = np.arange(len(d))
    bad = np.maximum.accumulate(np.where(d > 0.01, j, 0))
    k = np.maximum(bad + 1, w)
    cutoff = np.zeros(len(x) + 1, dtype=int)
    cutoff[2 * w :] = np.where(k + W <= j + 2 * w, k, 0)
    return cutoff, j - bad, d


def expected(n, rho, p, length, cap=512):
    """Среднее ожидание i-го прихода при пустом старте.

    prob[k] — вероятность увидеть k вызовов непосредственно перед приходом.
    После прихода распределение сдвигается на единицу. В состоянии k
    до ближайшего поступления либо завершится разговор (вероятность b[k]),
    либо случится следующее поступление (вероятность a[k]). Спускаемся по k.
    Состояния выше cap объединены с cap. Точность проверяем удвоением cap.
    """
    lam = rho * n * MU
    k = np.arange(cap + 1)
    a = lam / (lam + np.minimum(k, n) * MU)
    b = 1 - a
    waits = np.maximum(k - n + 1, 0) / (n * MU - p * lam)
    prob = np.zeros(cap + 1)
    prob[0] = 1.0
    pre = np.empty_like(prob)
    values = np.empty(length)
    for i in range(length):
        values[i] = prob @ waits
        pre[0] = 0.0
        pre[1:] = prob[:-1]
        pre[-1] += prob[-1]
        # Движение от большого состояния к малому: для каждого k
        # добавляется масса из k+1 после одного завершения обслуживания.
        for j in range(cap - 1, -1, -1):
            pre[j] += b[j + 1] * pre[j + 1]
        nxt = pre * a
        nxt /= nxt.sum()
        if np.abs(nxt - prob).sum() < 1e-15:
            values[i + 1 :] = nxt @ waits
            break
        prob = nxt
    return values


def save_curves(series, n0, out, last_needed):
    """График начала и квантили MA на 48 одинаковых участках всей траектории.

    Все проверки уже выполнены на исходных данных по каждому j.
    """
    count = 48
    edges = np.linspace(0, n0, count + 1, dtype=int)
    compact = {key: x[: max(6000, last_needed)] for key, x in series.items()}
    compact["edges"] = edges
    for key in CASES:
        for w in WIDTHS:
            curve = ma(series[key][:n0], w)[1:]
            blocks = [curve[a:b] for a, b in zip(edges[:-1], edges[1:])]
            compact[f"quantiles_{key}_{w}"] = np.array(
                [
                    (
                        np.nanquantile(part, [0.1, 0.5, 0.9])
                        if np.isfinite(part).any()
                        else [np.nan, np.nan, np.nan]
                    )
                    for part in blocks
                ]
            )
    np.savez_compressed(out / "curves.npz", **compact)


def choose(limits=LENGTHS, out=OUT):
    out.mkdir(exist_ok=True)
    longest = limits[-1]
    possible = np.arange(longest + 1) >= limits[0]
    data, results, lengths, tests, series = {}, {}, [], [], {}
    for name, (n, rho, p, first) in CASES.items():
        print(f"Пять траекторий {name}, длина {longest}", flush=True)
        runs = [
            run(n, rho, seed, longest, p, p > 0) for seed in range(first, first + 5)
        ]
        selected = np.array([np.where(mask, y, np.nan) for y, mask in runs])
        valid = np.isfinite(selected).sum(axis=0)
        avg = np.divide(
            np.nansum(selected, axis=0),
            valid,
            where=valid > 0,
            out=np.full(longest, np.nan),
        )
        data[name] = selected
        del runs
        series[name] = avg
        results[name] = {"empty_positions": int((valid == 0).sum())}
        for w in WIDTHS:
            cut, streak, delta = scan(avg, w)
            possible &= cut > 0
            for m in limits:
                j = m - 2 * w
                lengths.append(
                    dict(
                        case=name,
                        width=w,
                        n0=m,
                        last_violation=int(j - streak[j]),
                        last_streak=int(streak[j]),
                        required=W - 2 * w + 1,
                        best_streak=int(streak[: j + 1].max()),
                        L=int(cut[m]) or "",
                    )
                )
    n0 = int(np.flatnonzero(possible)[0]) if possible.any() else longest
    candidates, check = [], []
    for name, (n, rho, p, first) in CASES.items():
        print(f"Ожидаемая кривая {name}", flush=True)
        x = series[name][:n0]
        theory = expected(n, rho, p, n0)
        double = expected(n, rho, p, n0, 1024)
        results[name]["max_diff"] = float(np.abs(double - theory).max())
        assert results[name]["max_diff"] < 1e-8
        series["expected_" + name] = theory
        for w in WIDTHS:
            cut, streak, delta = scan(x, w)
            calc, _, drift = scan(theory, w)
            k = int(calc[n0])
            assert k and k == scan(double, w)[0][n0]
            real = int(cut[n0])
            candidates.append(real if possible.any() else k)
            last_j = n0 - 2 * w
            row = dict(
                case=name,
                width=w,
                n0=n0,
                required=W - 2 * w + 1,
                longest=int(streak.max()),
                passed_lengths=int((cut[6000:] > 0).sum()),
                last_violation=int(last_j - streak[-1]),
                L_emp=real or None,
                success_rate=float(np.mean(delta[w:] <= 0.01)),
                L_expected=k,
                pct_before=float(100 * drift[k - 1]),
                pct_after=float(100 * drift[k:].max()),
                last_j=last_j,
                last_delta_pct=float(delta[-1] * 100),
            )
            tests.append(row)
            results[name][str(w)] = row
            check.append((name, w, drift))
    L = max(candidates)
    for name, w, drift in check:
        results[name][str(w)]["pct_common"] = float(100 * drift[L:].max())
    summary = dict(n0=n0, empirical=bool(possible.any()), L=L, details=results)
    save_csv("lengths.csv", lengths, out)
    save_csv("welch.csv", tests, out)
    save_curves(series, n0, out, L + W)
    (out / "warmup.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        "n0 =",
        n0,
        "  эмпирическое правило выполнено:",
        bool(possible.any()),
        "  общее L =",
        L,
        flush=True,
    )
    return summary, data


if __name__ == "__main__":
    choose()
