# -*- coding: utf-8 -*-
"""示例图（全族版）：九族 × 五档位深，每格下方标辛档估计器读数与真值。

比 demo_images.py（六族 × 三档）铺满：九族全在、位深 8/6/4/3/2 全在。
跑法：python3 demo_grid9.py  → figs/示例_九族五位深.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BITS = [8, 6, 4, 3, 2]

# 九族各取一个定点规格（固定，便于复现；参数取各族中段的典型值）
GRID = [
    ("const",     {"r": "const", "c": 140}),
    ("grad-x",    {"r": "grad", "axis": "x", "lo": 24, "hi": 232}),
    ("grad-y",    {"r": "grad", "axis": "y", "lo": 24, "hi": 232}),
    ("checker",   {"r": "checker", "size": 24}),
    ("stripes-x", {"r": "stripes", "axis": "x", "period": 40, "on": 22}),
    ("stripes-y", {"r": "stripes", "axis": "y", "period": 40, "on": 22}),
    ("radial",    {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 100.0}),
    ("sine-x",    {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 0.8}),
    ("sine-y",    {"r": "sine", "axis": "y", "amp": 56.0, "period": 80.0, "phase": 0.8}),
]


def truth(spec):
    r = spec["r"]
    if r == "const":
        return "真值 c = %d" % spec["c"]
    if r == "grad":
        return "真值 lo/hi = %d/%d" % (spec["lo"], spec["hi"])
    if r == "checker":
        return "真值 size = %d" % spec["size"]
    if r == "stripes":
        return "真值 %.0f/%.0f" % (spec["period"], spec["on"])
    if r == "radial":
        return "真值 rmax = %.0f" % spec["rmax"]
    if r == "sine":
        return "真值 amp/period = %.0f/%.0f" % (spec["amp"], spec["period"])
    return ""


def readout(fam, img, bits, spec):
    if fam == "const":
        # const 只有一档灰，量化会把它搬到格点上：读数应对比「量化后真值」
        q = int(np.round(np.round(spec["c"] / 255.0 * (2 ** bits - 1)) / (2 ** bits - 1) * 255.0))
        note = ("真值 c = %d" % spec["c"]) if q == spec["c"] else \
               ("量化后真值 %d，原始规格 %d" % (q, spec["c"]))
        return "c = %d（%s）" % (int(np.median(img)), note)
    if fam == "checker":
        return "只认族，不做参数反解（%s）" % truth(spec)
    out = C.infer(img, fam, bits)
    if not out:
        return "拒解（估计器返回 None）"
    if fam == "radial":
        return "rmax = %.2f（%s）" % (out["rmax"], truth(spec))
    if fam.startswith("stripes"):
        return "period/on = %.1f/%.0f（%s）" % (out["period"], out["on"], truth(spec))
    if fam.startswith("sine"):
        return "amp = %.1f（%s）" % (out["amp"], truth(spec))
    if fam.startswith("grad"):
        return "lo/hi = %d/%d（整数反解）" % (out["lo"], out["hi"])
    return "—"


def main():
    nrow, ncol = len(GRID), len(BITS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.6, 22.0))
    for i, (fam, spec) in enumerate(GRID):
        base = h5.decode(spec)
        for j, bits in enumerate(BITS):
            img = C.quant(base, bits)
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title("%d bit" % bits, fontsize=13, pad=8)
            if j == 0:
                ax.set_ylabel(fam, fontsize=13, rotation=0, ha="right", va="center", labelpad=18)
            ax.text(0.5, -0.04, readout(fam, img, bits, spec), transform=ax.transAxes,
                    ha="center", va="top", fontsize=8.6)
    fig.suptitle("珩速Ⅱ · 九族 × 五档位深（8/6/4/3/2 bit）：合成图与辛档估计器读数",
                 fontsize=15, y=0.996)
    fig.tight_layout(rect=(0, 0, 1, 0.988))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "示例_九族五位深.png")
    fig.savefig(out, dpi=132)
    print("saved", out)


if __name__ == "__main__":
    main()
