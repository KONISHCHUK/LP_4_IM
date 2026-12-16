"""Проверки модели, нумерации окна и статистики. python -m unittest -v"""

import unittest
from math import sqrt
import numpy as np
import callcenter_lp3 as original
from model import observation, BASE, CORNERS, Calls, generate, simulate, window, run
from experiment import interval, pilot_n, erlang
from warmup import scan, expected, ma, changes


def compare_lp3(n, rho, seed, count, p, priority):
    """Сравнение каждого вызова с исходной реализацией ЛП № 3 на SimPy."""
    c = generate(n, rho, seed, count + 500, p)
    fixed = list(
        zip(c.arrival, np.where(c.vip, original.VIP, original.REGULAR), c.service)
    )
    log = original.run(n, calls=fixed, use_priority=priority)["log"]
    ref = np.array([start - a for i, kind, a, start, _ in sorted(log) if i < count])
    direct = simulate(c, n, priority, count)
    np.testing.assert_allclose(direct, ref, rtol=0, atol=1e-10)
    return float(np.max(abs(ref - direct)))


class TestQueue(unittest.TestCase):
    def test_compare_simpy(self):
        for n, rho in [BASE, *CORNERS.values()]:
            for priority in (False, True):
                compare_lp3(n, rho, 9001, 2200, 0.2, priority)

    def test_unfinished_and_vip(self):
        # Последний клиент — VIP уже за границей окна. Он обгоняет
        # ожидающего, но не прерывает первого.
        calls = Calls(
            np.array([0.0, 1.0, 2.0, 15.0]),
            np.array([0, 0, 1, 0]),
            np.array([5.0, 2.0, 3.0, 1.0]),
        )
        np.testing.assert_equal(simulate(calls, 1, True, 2), [0.0, 7.0])
        np.testing.assert_equal(simulate(calls, 1, False, 2), [0.0, 4.0])
        np.testing.assert_equal(simulate(calls, 1, True), [0.0, 7.0, 3.0, 0.0])

    def test_arrival_not_start(self):
        calls = Calls(
            np.array([0.0, 1.0, 2.0, 3.0]),
            np.array([0, 0, 1, 0]),
            np.array([5.0, 2.0, 3.0, 1.0]),
        )
        y = simulate(calls, 1, True)
        np.testing.assert_equal(window(y, 1, 2), [7.0, 3.0])
        np.testing.assert_equal(window(y, 1, 2, calls.vip == 0), [7.0])
        with self.assertRaises(ValueError):
            window(y, 1, 4)

    def test_priority_off(self):
        a, b, _ = run(*BASE, 7000, 6000, 0, paired=True)
        np.testing.assert_equal(a, b)

    def test_prefix(self):
        for priority in (False, True):
            a, _ = run(*BASE, 7001, 6000, 0.2, priority)
            b, _ = run(*BASE, 7001, 12000, 0.2, priority)
            np.testing.assert_equal(a, b[:6000])

    def test_steady_limit(self):
        for n, rho in [BASE, *CORNERS.values()]:
            wq = erlang(n, rho)[1]
            self.assertAlmostEqual(expected(n, rho, 0, 16000)[-1], wq, places=7)
            self.assertAlmostEqual(
                expected(n, rho, 0.2, 16000)[-1], wq / (1 - 0.2 * rho), places=7
            )

    def test_early_states(self):
        # При N=1 второй клиент ждёт, только если он пришёл раньше
        # окончания первого разговора. Тогда остаток имеет среднее 1/μ.
        self.assertAlmostEqual(expected(1, 0.8, 0, 2)[1], (0.8 / 1.8) * 2)
        np.testing.assert_equal(expected(3, 0.8, 0, 3), np.zeros(3))


class TestStatistics(unittest.TestCase):
    def test_scan(self):
        k = scan(np.ones(6000), 500)[0]
        self.assertEqual(k[2499], 0)
        self.assertEqual(k[2500], 500)
        self.assertEqual(k[6000], 500)
        self.assertFalse(scan(np.zeros(6000), 20)[0].any())
        z = np.ones(6000)
        z[4199] = 200
        self.assertEqual(scan(z, 500)[0][-1], 0)

    def test_scanner_against_direct(self):
        z = np.r_[np.zeros(260), np.linspace(0.0, 1.0, 1000), np.ones(4800)]
        for w in (20, 100, 500):
            m = ma(z, w)
            for n0 in (3000, 3400, 6000):
                L = scan(z, w)[0][n0]
                violations = [
                    j
                    for j in range(w, n0 - 2 * w + 1)
                    if m[j] <= 0 or abs(m[j + 2 * w] - m[j]) > 0.01 * m[j]
                ]
                expected_L = max(violations, default=w - 1) + 1
                self.assertEqual(L, expected_L if expected_L + 2000 <= n0 else 0)

    def test_student(self):
        c = interval(range(1, 11))
        self.assertAlmostEqual(c["mean"], 5.5)
        self.assertAlmostEqual(c["h"], 2.2621571628540993 * sqrt(11 / 12))
        self.assertEqual(pilot_n(c)["R"], 20)
        self.assertEqual(pilot_n(interval([1, 1, 1]))["R"], 10)


class TestAdditional(unittest.TestCase):
    def test_negative_origin(self):
        # Предыстория в отрицательном времени не изменяет длительности.
        a = np.array([-6.0, -2.0, 0.0, 1.0, 4.0, 12.0])
        vip = np.array([0, 0, 0, 0, 1, 0], dtype=bool)
        service = np.array([2.0, 5.0, 2.0, 3.0, 1.0, 1.0])
        for mode in (True, False):
            left = simulate(Calls(a, vip, service), 1, mode)
            right = simulate(Calls(a + 10, vip, service), 1, mode)
            np.testing.assert_array_equal(left, right)

    def test_boundary_inclusive(self):
        x = np.ones(8000)
        # Последний разрыв после j = 4000 делает L + W > n0.
        x[4999] = 20.0
        z = scan(x, 500)[0]
        self.assertFalse(z[6000])
        self.assertEqual(np.flatnonzero(z[6000:] > 0)[0] + 6000, 7500)
        # Для постоянной кривой первая допустимая длина равна w+W.
        for w in (500, 100, 20):
            good = scan(np.ones(6000), w)[0]
            self.assertEqual(np.flatnonzero(good)[0], w + 2000)
            self.assertEqual(good[w + 2000], w)

    def test_vip_missing_positions(self):
        x = np.array([np.nan, 1.0, 3.0, np.nan, 7.0, np.nan, np.nan])
        np.testing.assert_allclose(
            ma(x, 2), [np.nan, np.nan, 1.0, 2.0, 3.0, 7.0, 7.0, np.nan], equal_nan=True
        )

    def test_all_positions_required(self):
        # Концы совпадают, но нарушение внутри допустимого хвоста сохраняется.
        x = np.ones(6000)
        x[4399] = 100.0
        change = changes(x, 500)
        self.assertEqual(change[4000], 0.0)
        self.assertGreater(change[4600], 0.01)
        self.assertEqual(scan(x, 500)[0][6000], 0)


class TestObservation(unittest.TestCase):
    def test_fast_and_full(self):
        # Все три способа обслуживания и крайние загрузки.
        for point in [BASE, *CORNERS.values()]:
            for mode in ("fifo", "priority", "paired"):
                args = dict(priority=mode == "priority", paired=mode == "paired")
                left = observation(*point, 811, 12000, 3106, 0.2, **args)
                right = observation(*point, 811, 12000, 3106, 0.2, full=True, **args)
                self.assertEqual(len(left[0]), 3106)
                self.assertEqual(len(right[0]), 12000)
                for x, y in zip(left, right):
                    np.testing.assert_array_equal(x, y[:3106])

    def test_window_outside_horizon(self):
        with self.assertRaises(ValueError):
            observation(*BASE, 811, 3000, 3106)

    def test_future_vip(self):
        # У последнего обычного клиента уже есть очередь, пока приходит VIP.
        calls = Calls(
            np.array([0.0, 1.0, 2.0, 3.0, 15.0]),
            np.array([0, 0, 0, 1, 0], dtype=bool),
            np.array([5.0, 2.0, 4.0, 6.0, 1.0]),
        )
        short = simulate(calls, 1, True, count=3)
        long = simulate(calls, 1, True, count=5)
        np.testing.assert_equal(short, long[:3])
        self.assertEqual(short[-1], 11.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
