"""Колл-центр ЛП № 3. В ЛП № 4 все результаты индексируются по приходу."""

from collections import deque
from dataclasses import dataclass
from heapq import heapreplace
import numpy as np

MU = 0.5
W = 2000
BASE = (3, 0.80)
P = 0.2
CORNERS = {"--": (2, 0.75), "+-": (4, 0.75), "-+": (2, 0.90), "++": (4, 0.90)}


@dataclass
class Calls:
    arrival: np.ndarray
    vip: np.ndarray
    service: np.ndarray


def generate(n, rho, seed, count, p=0.0):
    """Строка i содержит три независимые величины именно для клиента i."""
    if not (n >= 1 and 0 < rho < 1 and 0 <= p < 1):
        raise ValueError("Недопустимые параметры")
    u = np.random.Generator(np.random.PCG64(seed)).random((count, 3))
    gaps = -np.log1p(-u[:, 0]) / (n * MU * rho)
    return Calls(np.cumsum(gaps), u[:, 1] < p, -np.log1p(-u[:, 2]) / MU)


def simulate(calls, n, priority=False, count=None):
    """Вектор ожиданий первых count прибывших.

    В куче n моментов освобождения. Минимальный момент задаёт ближайший
    старт, если есть очередь. Разговор, который уже начался, не прерывается.
    После последнего целевого прихода новые VIP также могут обогнать
    обычных. В этом случае требуется запас входного потока.
    """
    if count is None:
        count = len(calls.arrival)
    if not 1 <= count <= len(calls.arrival):
        raise ValueError("Недостаточно входных данных")
    # При контрольном опыте с предысторией первый вызов приходит до нуля.
    ends = [min(0.0, float(calls.arrival[0]))] * n
    a = calls.arrival.tolist()
    s = calls.service.tolist()
    delay = [0.0] * count
    if not priority:
        for i in range(count):
            t = max(a[i], ends[0])
            delay[i] = t - a[i]
            heapreplace(ends, t + s[i])
        return np.asarray(delay)

    vip = calls.vip.tolist()
    high, normal = deque(), deque()
    i, started = 0, 0
    while started < count:
        t = ends[0]
        if not (high or normal):
            t = max(t, a[i])
        while i < len(a) and a[i] <= t:
            (high if vip[i] else normal).append(i)
            i += 1
        if i == len(a) and count < len(a):
            raise BufferError("Нужно продлить поток для последних VIP")
        client = (high if high else normal).popleft()
        if client < count:
            delay[client] = t - a[client]
            started += 1
        heapreplace(ends, t + s[client])
    return np.asarray(delay)


def run(n, rho, seed, count, p=0.0, priority=False, paired=False):
    """При сравнении возвращает оба результата на одном списке клиентов."""
    extra = 256 if priority or paired else 0
    while True:
        c = generate(n, rho, seed, count + extra, p)
        try:
            y = simulate(c, n, priority or paired, count)
            break
        except BufferError:
            extra *= 2  # тот же seed, следовательно, прежний префикс
    ordinary = ~c.vip[:count]
    if paired:
        return simulate(c, n, False, count), y, ordinary
    return y, ordinary


def observation(
    n, rho, seed, n0, last, p=0.0, priority=False, paired=False, full=False
):
    """Берём начало потока до последнего нужного номера или все n0.

    last — последний нужный приход. Он не ограничивает время ожидания.
    Внутри run учитываются все последующие обгоны до начала обслуживания.
    """
    if not 1 <= last <= n0:
        raise ValueError("Окно не помещается в общую длину прогона")
    return run(n, rho, seed, n0 if full else last, p, priority, paired)


def window(wait, deleted, width=W, mask=None):
    """Нумерация в тексте начинается с 1. В Python срез [L:L+W]."""
    if deleted < 0 or width <= 0 or deleted + width > len(wait):
        raise ValueError("Неполное окно")
    x = wait[deleted : deleted + width]
    if mask is not None:
        x = x[mask[deleted : deleted + width]]
    if not len(x):
        raise ValueError("В окне нет подходящих вызовов")
    return x
