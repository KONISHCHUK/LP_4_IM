"""
Детальная модель call-центра (лабораторный практикум 3).

N операторов, одна общая очередь без ограничения длины, два типа вызовов:
VIP и обычные. Если все операторы заняты, VIP встаёт в очередь перед
обычными, но не прерывает уже идущий разговор. Внутри одного типа - FIFO.
"""
import random

import simpy

VIP = 0        # приоритет для PriorityResource: меньше число - выше приоритет
REGULAR = 1
TYPES = (VIP, REGULAR)


def run(n_operators, lam=1.0, mu=1.0, p_vip=0.0, n_calls=10000, seed=1,
        warmup=0.0, use_priority=True, calls=None, until=None, keep_log=None):
    """
    Один прогон модели.

    Случайный режим (calls=None): приходит n_calls вызовов, интервалы между
    ними и длительности разговоров экспоненциальные с интенсивностями lam и mu,
    доля VIP - p_vip. Прогон заканчивается в момент прихода последнего вызова.

    Детерминированный режим: calls - список (время прихода, тип, длительность).
    Прогон идёт до момента until или, если until=None, до конца всех разговоров.

    warmup - длина переходного периода, мин. Ожидания вызовов, пришедших
    раньше, в статистику не входят, длина очереди и занятость операторов
    тоже считаются только после warmup.

    use_priority=False - та же модель без приоритета: все вызовы в одной
    очереди FIFO (нужна для проверки закона сохранения).
    """
    rng = random.Random(seed)
    env = simpy.Environment()
    operators = simpy.PriorityResource(env, capacity=n_operators)
    if keep_log is None:
        keep_log = calls is not None

    res = {
        "arrived": 0,
        "served": 0,
        "waits": {VIP: [], REGULAR: []},       # ожидания вызовов после warmup
        "arrived_obs": {VIP: 0, REGULAR: 0},   # пришло после warmup
        "busy": 0.0,                           # занятость операторов после warmup
        "log": [],                             # (номер, тип, приход, начало, конец)
    }
    queue = {VIP: 0, REGULAR: 0}       # сколько вызовов каждого типа сейчас в очереди
    area = {VIP: 0.0, REGULAR: 0.0}    # интеграл длины очереди по времени
    last_change = [0.0]                # момент последнего изменения очереди
    on_line = {}                       # номер вызова -> начало разговора

    def observed(t0, t1):
        """Длина части отрезка [t0, t1], которая попала в период наблюдения."""
        return max(0.0, t1 - max(t0, warmup))

    def queue_change(kind, delta):
        for k in TYPES:
            area[k] += queue[k] * observed(last_change[0], env.now)
        last_change[0] = env.now
        queue[kind] += delta

    def call(num, kind, service):
        t_arrive = env.now
        res["arrived"] += 1
        counted = t_arrive >= warmup
        if counted:
            res["arrived_obs"][kind] += 1

        if use_priority and kind == VIP:
            prio = VIP
        else:
            prio = REGULAR

        queue_change(kind, +1)
        with operators.request(priority=prio) as req:
            yield req
            queue_change(kind, -1)
            t_start = env.now
            # ожидание фиксируется в момент начала обслуживания
            if counted:
                res["waits"][kind].append(t_start - t_arrive)
            on_line[num] = t_start
            yield env.timeout(service)
            del on_line[num]
            res["busy"] += observed(t_start, env.now)
        res["served"] += 1
        if keep_log:
            res["log"].append((num, kind, t_arrive, t_start, env.now))

    def source_random():
        for num in range(n_calls):
            yield env.timeout(rng.expovariate(lam))
            kind = VIP if rng.random() < p_vip else REGULAR
            service = rng.expovariate(mu)
            env.process(call(num, kind, service))

    def source_fixed():
        for num, (t, kind, service) in enumerate(calls):
            # max() защищает от отрицательной задержки из-за округления
            yield env.timeout(max(0.0, t - env.now))
            env.process(call(num, kind, service))

    if calls is None:
        env.run(until=env.process(source_random()))
    else:
        env.process(source_fixed())
        env.run(until=until)

    t_end = env.now
    for k in TYPES:
        area[k] += queue[k] * observed(last_change[0], t_end)
    for t_start in on_line.values():
        res["busy"] += observed(t_start, t_end)

    obs = t_end - warmup
    res["t_end"] = t_end
    res["in_queue"] = len(operators.queue)
    res["in_service"] = operators.count
    if obs > 0:
        res["lq"] = {k: area[k] / obs for k in TYPES}
        res["lam_obs"] = {k: res["arrived_obs"][k] / obs for k in TYPES}
        res["utilization"] = res["busy"] / (n_operators * obs)
    return res
