# -*- coding: utf-8 -*-
"""示例图：六族代表 × 三档位深，下方为辛档估计器读出的参数。

跑法：python3 demo_images.py  → figs/示例_六族三位深.png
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

BITS = [8, 4, 2]


def readout(fam, img, bits):
    if fam == "const":
        return "c（中位）= %d" % int(np.median(img))
    if fam == "checker":
        return "只认族，不做参数反解"
    out = C.infer(img, fam, bits)
    if not out:
        return "估计器返回 None"
    if fam == "radial":
        return "rmax = %.2f（真值 %.0f）" % (out["rmax"], 100.0)
    if fam.startswith("stripes"):
        return "period = %.1f, on = %d（真值 40/22）" % (out["period"], out["on"])
    if fam.startswith("sine"):
        return "amp = %.1f, period = %.1f（真值 56/80）" % (out["amp"], out["period"])
    if fam.startswith("grad"):
        tag = "" if out.get("unambig") else "，多解"
        return "lo = %d, hi = %d（整数反解%s）" % (out["lo"], out["hi"], tag)
    return "—"


def main():
    fig, axes = plt.subplots(len(C.DEMO), len(BITS), figsize=(9.2, 14.4))
    for i, (fam, spec) in enumerate(C.DEMO):
        base = h5.decode(spec)
        for j, bits in enumerate(BITS):
            img = C.quant(base, bits)
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title("%d bit" % bits, fontsize=13, pad=8)
            if j == 0:
                ax.set_ylabel(fam, fontsize=13, rotation=0, ha="right", va="center", labelpad=16)
            ax.text(0.5, -0.05, readout(fam, img, bits), transform=ax.transAxes,
                    ha="center", va="top", fontsize=9)
    fig.suptitle("珩速Ⅱ · 六族 × 三档位深：合成图与反解读数（参数为该族辛档估计器的输出）",
                 fontsize=14, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "示例_六族三位深.png")
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()
