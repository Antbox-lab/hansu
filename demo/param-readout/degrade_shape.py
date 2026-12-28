# -*- coding: utf-8 -*-
"""测评图：两种估计器在同一退化轴上的相反性格。

degrade.py 把四族分开画，各看各的绝对误差；这张图把问题换个提法：
同一个退化轴上，两代读法的「可用率」怎么走。

- 剖面/投影类（radial、stripes、sine）：误差是被平均掉的那一步吃掉的（径向剖面、
  列投影各平均 256 像素），可用率是一条平线；
- 格点整数反解（grad）：要逐像素重放能对上，任何非格点扰动都让重放对不上，
  可用率是一次断崖。

数据全部取自 figs/测评_退化拒解.json（不重算，保证与既有读数逐位一致）：
容差 radial |Δrmax| ≤ 1 px、stripes 相对误差 ≤ 1%、sine |Δamp| ≤ max(4, 10%)；
grad 命中率直接取 json 里的 0/100。

跑法：python3 degrade_shape.py → figs/测评_两种性格.png + json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, "figs", "测评_退化拒解.json")
OUT = os.path.join(D, "figs", "测评_两种性格.png")
OUTJ = os.path.join(D, "figs", "测评_两种性格.json")

LEVELS = {
    "noise": ("高斯噪声 σ（灰阶）", [0, 2, 5, 10, 20, 40]),
    "blur": ("高斯模糊 r（px）", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]),
    "jpeg": ("JPEG 质量 q（越低越狠）", [95, 85, 70, 50, 30]),
}
PROF = ["radial", "stripes-x", "sine-x"]
TOL = {"radial": 1.0, "stripes-x": 1.0, "sine-x": 5.6}  # px / % / 灰阶


def usable_prof(res, kind, bits, level, idx):
    ok = 0
    for fam in PROF:
        key = "%s|%s|%d" % (kind, fam, bits)
        vals = res.get(key)
        if vals is None or idx >= len(vals) or vals[idx] is None:
            continue
        if vals[idx] <= TOL[fam]:
            ok += 1
    return 100.0 * ok / len(PROF)


def usable_grid(res, kind, bits, idx):
    vals = res.get("%s|grad-x|%d" % (kind, bits))
    if vals is None or idx >= len(vals) or vals[idx] is None:
        return 0.0
    return 100.0 - vals[idx]  # json 里 grad 存的是「错解率」，100 表示整族错解


def main():
    with open(SRC, "r", encoding="utf-8") as f:
        res = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), sharey=True)
    out = {}
    for ax, kind in zip(axes, ["noise", "blur", "jpeg"]):
        xlabel, levels = LEVELS[kind]
        for bits, alpha, lw, ls in ((8, 1.0, 2.4, "-"), (4, 0.55, 1.5, "--"), (2, 0.35, 1.3, ":")):
            p = [usable_prof(res, kind, bits, lv, i) for i, lv in enumerate(levels)]
            g = [usable_grid(res, kind, bits, i) for i, lv in enumerate(levels)]
            ax.plot(levels, p, color="#1f4e79", marker="o", ms=5, lw=lw, ls=ls, alpha=alpha,
                    label="剖面 / 投影类（%d bit）" % bits if bits == 8 else None)
            ax.plot(levels, g, color="#a11", marker="s", ms=5, lw=lw, ls=ls, alpha=alpha,
                    label="格点整数反解（%d bit）" % bits if bits == 8 else None)
            out["%s|prof|%d" % (kind, bits)] = p
            out["%s|grid|%d" % (kind, bits)] = g
        ax.set_title({"noise": "噪声", "blur": "模糊", "jpeg": "JPEG 重编码"}[kind], fontsize=13)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylim(-6, 108)
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=9)
        if kind == "jpeg":
            ax.invert_xaxis()
    axes[0].set_ylabel("可用率（%）：读数落在容差内或命中", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,
               fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("两种估计器在同一退化轴上的相反性格：剖面类是一条平线，格点类是一次断崖（8 bit 实线，4/2 bit 虚线）",
                 fontsize=13)
    fig.tight_layout(rect=(0.028, 0.05, 1, 0.94))
    fig.savefig(OUT, dpi=140)
    with open(OUTJ, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for kind in ("noise", "blur", "jpeg"):
        print(kind, "prof8", out["%s|prof|8" % kind], "grid8", out["%s|grid|8" % kind])


if __name__ == "__main__":
    main()
