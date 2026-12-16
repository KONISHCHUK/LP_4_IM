"""Графики по рассчитанным траекториям и сводным статистикам."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.patches import Rectangle
import numpy as np
from warmup import OUT, ma, changes

BLUE, RED, TEAL, INK = "#134f7d", "#b34b24", "#21776d", "#172838"
FONT = (
    "Times New Roman"
    if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
    else "DejaVu Serif"
)
plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#798892",
        "axes.linewidth": 0.65,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.unicode_minus": True,
    }
)


def fmt(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def dec(x, pos):
    return f"{x:g}".replace(".", ",").replace("-", "−")


def save(fig, name, out):
    fig.savefig(out / (name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def clean(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color="#d6dfe5", linewidth=0.55)
    ax.tick_params(length=3, pad=4)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(dec))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(dec))


def scheme(L, W, out):
    fig, ax = plt.subplots(figsize=(7.2, 1.78))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    ax.set(xlim=(0, 100), ylim=(0, 10))
    ax.axis("off")
    blocks = [
        (1, 31, "Разгон", f"1–{L}", "Сохраняем очередь", "#e6ebef", INK),
        (
            32,
            40,
            "Окно наблюдения",
            f"{L+1}–{L+W}",
            f"Учитываем {W} вызовов",
            "#dbeaf4",
            BLUE,
        ),
        (72, 27, "После окна", f"с {L+W+1}", "Завершаем учёт", "#e1efeb", TEAL),
    ]
    for start, size, label, span, action, bg, clr in blocks:
        mid = start + size / 2
        ax.add_patch(
            Rectangle((start, 3.3), size, 4.2, facecolor=bg, edgecolor="white")
        )
        ax.text(
            mid,
            6.2,
            label,
            weight="bold",
            color=clr,
            ha="center",
            va="center",
            fontsize=13,
        )
        ax.text(mid, 4.43, action, ha="center", va="center", fontsize=11.6)
        ax.text(mid, 8.65, span, ha="center", va="center", weight="bold", fontsize=12.8)
    ax.annotate(
        "",
        (99, 3.15),
        (1, 3.15),
        arrowprops={"arrowstyle": "->", "lw": 1.2, "color": INK},
    )
    ax.text(
        50,
        1.37,
        "Один seed  →  один прогон  →  одно среднее время ожидания",
        ha="center",
        va="center",
        fontsize=13,
    )
    save(fig, "01_window", out)


def welch(curves, L, length, out):
    labels = [
        ("base", "База, 3 оператора, загрузка 0,80"),
        ("-+", "2 оператора, загрузка 0,90"),
        ("++", "4 оператора, загрузка 0,90"),
        ("vip", "Обычные вызовы при 20 % VIP"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.2), sharex=True)
    fig.subplots_adjust(left=0.099, right=0.962, bottom=0.122, top=0.89, hspace=0.52)
    for j, (key, title) in enumerate(labels):
        ax = axes[j]
        clean(ax)
        for w, color, lw in [
            (20, "#8fa8bb", 0.66),
            (100, TEAL, 1.02),
            (500, RED, 1.65),
        ]:
            v = ma(curves[key][:length], w)
            ax.plot(
                np.arange(length + 1), v, color=color, linewidth=lw, label=f"w = {w}"
            )
        ax.set_title(title, loc="left", fontsize=11.8, pad=4)
        ax.set_xlim(0, length)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, integer=True))
        ax.axvline(L, ls="--", lw=0.94, color=INK)
        ax.set_xticks(np.linspace(0, length, 7))
        ax.set_ylabel("мин", labelpad=4, fontsize=11)
    axes[-1].set_xlabel("Номер вызова в порядке поступления", labelpad=5)
    lines, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        lines,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.51, 1.015),
        handlelength=2.7,
        fontsize=12,
    )
    save(fig, "02_welch", out)


def drift(curves, L, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.95))
    fig.subplots_adjust(left=0.103, right=0.966, bottom=0.215, top=0.82)
    clean(ax)
    for key, color, label, ls in [
        ("base", BLUE, "База", "-"),
        ("-+", TEAL, "2 оператора, ρ = 0,90", "--"),
        ("++", RED, "4 оператора, ρ = 0,90", "-"),
    ]:
        d = changes(curves["expected_" + key], 500)
        ax.plot(
            np.arange(500, 1501),
            d[500:1501] * 100,
            color=color,
            ls=ls,
            lw=1.9,
            label=label,
        )
    ax.set_xlim(500, 1500)
    ax.set_ylim(0, 3.6)
    ax.set_xticks([500, 700, 900, 1100, 1300, 1500])
    ax.set_yticks([0, 1, 2, 3])
    ax.axhline(1.0, color=INK, ls=":", lw=1.1)
    ax.axvline(L, color=INK, ls=":", lw=1.1)
    ax.scatter([L], [1], color=RED, edgecolor="white", s=36, zorder=5)
    ax.annotate(
        f"L = {L}",
        xy=(L, 1),
        xytext=(1220, 2.13),
        arrowprops=dict(arrowstyle="->", lw=0.9, color=INK),
        fontsize=12.5,
    )
    ax.legend(
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
        columnspacing=1,
        handlelength=1.6,
        handletextpad=0.4,
        fontsize=11.6,
    )
    ax.set_xlabel("Номер вызова j")
    ax.set_ylabel("Изменение, %")
    save(fig, "03_drift", out)


def coverage(b, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    fig.subplots_adjust(left=0.11, right=0.958, bottom=0.23, top=0.87)
    clean(ax, "x")
    ax.axvline(b["wq"], ls="--", color=RED, lw=1.5)
    ax.text(
        b["wq"],
        5.68,
        "Эрланг C  " + fmt(b["wq"], 4) + " мин",
        color=RED,
        ha="center",
        va="bottom",
    )
    for i, r in enumerate(b["series"]):
        ax.errorbar(
            r["mean"],
            5 - i,
            xerr=r["h"],
            fmt="o",
            color=BLUE if i == 0 else TEAL,
            capsize=4,
            ms=5.5,
            lw=1.6,
        )
    ax.set_yticks([5, 4, 3, 2, 1], ["1", "2", "3", "4", "5"])
    ax.set_ylim(0.45, 5.54)
    ax.set_ylabel("Серия")
    ax.set_xlabel("Среднее ожидание, мин")
    save(fig, "04_coverage", out)


def interaction(cells, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    fig.subplots_adjust(left=0.10, right=0.965, bottom=0.212, top=0.95)
    clean(ax)
    for j, (sgn, clr, marker) in enumerate([("-", RED, "o"), ("+", BLUE, "s")]):
        row = [cells[sgn + sign] for sign in "-+"]
        x = [0, 1]
        ax.errorbar(
            x,
            [z["mean"] for z in row],
            yerr=[z["h"] for z in row],
            color=clr,
            capsize=5,
            lw=1.8,
            fmt=marker + "-",
            ms=6,
        )
        for pos, z in enumerate(row):
            ax.text(
                pos + (0.046 if pos else -0.046),
                z["mean"],
                fmt(z["mean"], 3),
                va="center",
                ha="left" if pos else "right",
                color=clr,
                fontsize=12,
            )
        ax.text(
            0.56,
            3.9 if j == 0 else 1.15,
            f'N = {row[0]["n"]}',
            ha="center",
            color=clr,
            fontsize=13,
            weight="bold",
        )
    ax.set(ylim=(0, 9), xlim=(-0.27, 1.27), xlabel="Загрузка ρ", ylabel="Ожидание, мин")
    ax.set_xticks([0, 1], ["0,75", "0,90"])
    save(fig, "05_interaction", out)


def comparison(pol, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.72))
    fig.subplots_adjust(left=0.305, right=0.97, bottom=0.25, top=0.96)
    clean(ax, "x")
    ax.axvline(0, ls="--", color=INK, lw=1)
    estimates = [
        ("paired", BLUE),
        ("independent", RED),
        ("ind_welch", RED),
        ("control", TEAL),
    ]
    for i, (key, color) in enumerate(estimates):
        z = pol[key]
        ax.errorbar(
            z["mean"], i, xerr=z["h"], color=color, fmt="o", ms=5.8, capsize=5, lw=1.8
        )
        if i in (0, 3):
            ax.text(
                z["hi"] + 0.065,
                i,
                fmt(z["mean"], 3),
                color=color,
                ha="left",
                va="center",
            )
    ax.set_xlim(-0.15, 1.42)
    ax.set_ylim(3.48, -0.43)
    ax.set_yticks([0, 1, 2, 3], ["Общие числа", "По номерам", "По Уэлчу", "Все вызовы"])
    ax.set_xlabel("Разность средних, мин")
    save(fig, "06_comparison", out)


def one_pair(pol, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.55))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.174, top=0.88)
    clean(ax, "x")
    ax.axvline(0, color=INK, lw=1)
    ci = pol["paired"]
    ax.axvspan(ci["lo"], ci["hi"], color="#d7e8f5")
    ax.axvline(ci["mean"], color=BLUE, lw=1.15, ls="--")
    ax.text(
        ci["mean"],
        0.22,
        "Парная оценка  " + fmt(ci["mean"], 3),
        ha="center",
        va="bottom",
        color=BLUE,
    )
    for i, e in enumerate(pol["A1"], 1):
        ax.errorbar(
            e["D"],
            i,
            xerr=e["h"],
            color=TEAL if e["positive"] else RED,
            fmt="o",
            ms=5,
            lw=1.55,
            capsize=3.4,
        )
    ax.set_xlim(-2.25, 2.32)
    ax.set_ylim(10.6, 0.4)
    ax.set_yticks(range(1, 11))
    ax.set_ylabel("Номер пары")
    ax.set_xlabel("Разность по одной паре прогонов, мин")
    save(fig, "07_A1", out)


def overview(curves, out):
    """Обзор по блокам. Квантили относятся к MA внутри участка, это не ДИ."""
    entries = [
        ("base", "База"),
        ("--", "N = 2, ρ = 0,75"),
        ("+-", "N = 4, ρ = 0,75"),
        ("-+", "N = 2, ρ = 0,90"),
        ("++", "N = 4, ρ = 0,90"),
        ("vip", "Обычные, 20 % VIP"),
    ]
    edges = curves["edges"] / 1000
    x = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(6, 3, sharex=True, sharey="row", figsize=(12.8, 10.3))
    fig.subplots_adjust(
        left=0.162, right=0.977, bottom=0.090, top=0.868, wspace=0.085, hspace=0.27
    )
    for j, (key, label) in enumerate(entries):
        for c, (w, color) in enumerate([(500, RED), (100, TEAL), (20, BLUE)]):
            ax = axes[j, c]
            clean(ax)
            lo, mid, hi = curves[f"quantiles_{key}_{w}"].T
            ax.fill_between(x, lo, hi, color=color, alpha=0.20, lw=0)
            ax.plot(x, mid, color=color, lw=1.5)
            ax.set_xlim(0, edges[-1])
            ax.set_ylim(bottom=0)
            ax.set_xticks(np.linspace(0, edges[-1], 5))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, integer=True))
            if c == 0:
                ax.text(
                    -0.145,
                    0.50,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11.5,
                )
            if j == 0:
                ax.set_title(f"w = {w}", fontsize=14, weight="bold", color=color, pad=9)
        ymax = max(
            float(np.nanmax(curves[f"quantiles_{key}_{w}"][:, 2]))
            for w in (500, 100, 20)
        )
        axes[j, 0].set_ylim(0, 1.12 * ymax)
    fig.text(
        0.04,
        0.966,
        "Скользящие средние на всей длине прогона",
        weight="bold",
        fontsize=18,
    )
    block = int(curves["edges"][1])
    fig.text(
        0.04,
        0.927,
        f"Каждый участок содержит {block:,} поступлений. Линия показывает медиану MA, полоса — диапазон от 10-го до 90-го процентиля, мин.".replace(
            ",000", " 000"
        ),
        fontsize=12,
    )
    fig.text(0.57, 0.029, "Номер поступления, тыс.", ha="center", fontsize=13)
    save(fig, "02_welch_full", out)


def draw(res, out=OUT):
    with np.load(out / "curves.npz") as curves:
        scheme(res["L"], res["W"], out)
        welch(curves, res["L"], 6000, out)
        overview(curves, out)
        drift(curves, res["L"], out)
    coverage(res["base"], out)
    interaction(res["factorial"]["cells"], out)
    comparison(res["policies"], out)
    one_pair(res["policies"], out)


if __name__ == "__main__":
    draw(json.loads((OUT / "summary.json").read_text(encoding="utf-8")))
