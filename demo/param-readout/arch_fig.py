# -*- coding: utf-8 -*-
"""架构图：一张灰度图怎么走到「族 / 位深 / 参数 / 判定」。

跑法：python3 arch_fig.py → figs/架构.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.2, edgecolor="#3a3a3a", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, linespacing=1.6)


def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.3, color="#3a3a3a"))


def main():
    fig, ax = plt.subplots(figsize=(13.6, 5.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    box(ax, 0.01, 0.55, 0.13, 0.26, "输入\n256×256\n灰度图\n8/6/4/3/2 bit", "#e8eef4")
    box(ax, 0.185, 0.55, 0.15, 0.26, "投影与统计\n列和 / 行和\n径向剖面 reb", "#e8eef4")
    box(ax, 0.375, 0.55, 0.17, 0.26, "族判定\n九族候选\n（单调性 / 周期 /\n径向 / 常量）", "#e8eef4")

    box(ax, 0.60, 0.72, 0.36, 0.19,
        "自足估计器（不用批、不用外部模型）\n"
        "grad：可数整数对逐像素重放 → 唯一解\n"
        "radial：固定标尺 0/255 + 亚像素穿越", "#eaf2ea")
    box(ax, 0.60, 0.40, 0.36, 0.26,
        "位深自读 + 参数反解\n"
        "sine：单频最小二乘 + 可容最粗格栅\n"
        "stripes：边沿间隔 → period / on\n"
        "const：桶宽表（步长整除与否决定 Q）", "#eaf2ea")

    box(ax, 0.60, 0.05, 0.36, 0.25,
        "输出\n族 · 位深 · 参数（lo/hi、rmax、period/on、amp/period/phase）\n"
        "桶口径（乙-A：amp/period 最近邻）→ 命中判定", "#f4ecdf")

    arrow(ax, (0.14, 0.68), (0.185, 0.68))
    arrow(ax, (0.335, 0.68), (0.375, 0.68))
    arrow(ax, (0.545, 0.70), (0.60, 0.80))
    arrow(ax, (0.545, 0.66), (0.60, 0.53))
    arrow(ax, (0.78, 0.72), (0.78, 0.66))
    arrow(ax, (0.78, 0.40), (0.78, 0.30))

    ax.text(0.005, 0.94, "珩速Ⅱ · 反解链（v21）", fontsize=15)
    ax.text(0.005, 0.885, "一条链只有三件事：读得出格栅（位深）、反解得出参数（可数结构）、判得回真值（桶口径）。",
            fontsize=10.5, color="#444")

    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "架构.png"), dpi=150, bbox_inches="tight")
    print("saved figs/架构.png")


if __name__ == "__main__":
    main()
