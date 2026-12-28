# -*- coding: utf-8 -*-
"""测评图三：退化下的反解边界（噪声 / 模糊 / JPEG）。

合成语料是理想格点；真实链路里图会经过加噪、缩放模糊、JPEG 重编码。
这张图把三类退化逐个加在四族代表图上，看估计器从哪里开始不认。

三行退化 × 四列族：
  行一 高斯噪声 σ（灰阶 0/2/5/10/20/40）
  行二 高斯模糊半径 r（0/0.5/1/1.5/2/3 px）
  行三 JPEG 质量 q（95/85/70/50/30）
列四族的读数：
  radial → |Δrmax| (px)；stripes → period 相对误差 (%)；
  sine → |Δamp| (灰阶)；grad → 整数反解命中率 (%)。
「拒解」画成缺口（NaN 不连线），并在点数处标注。

跑法：python3 degrade.py → figs/测评_退化拒解.png + figs/测评_退化拒解.json
"""
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BITS = [8, 4, 2]
STYLE = {8: ("#1f4e79", "o"), 4: ("#c0762a", "s"), 2: ("#7a2f4f", "^")}

SPECS = {
    "radial": {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 100.0},
    "stripes-x": {"r": "stripes", "axis": "x", "period": 40, "on": 22},
    "sine-x": {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 0.8},
    "grad-x": {"r": "grad", "axis": "x", "lo": 24, "hi": 232},
}
FAMS = ["radial", "stripes-x", "sine-x", "grad-x"]

NOISE = [0, 2, 5, 10, 20, 40]
BLUR = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
JPEG = [95, 85, 70, 50, 30]


def jpeg_roundtrip(img, q):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=q)
    b.seek(0)
    return np.asarray(Image.open(b))


def degrade(img, kind, level, rng):
    if kind == "noise":
        v = img.astype(np.float64) + rng.normal(0, level, img.shape)
        return np.clip(np.round(v), 0, 255).astype(np.uint8)
    if kind == "blur":
        if level <= 0:
            return img
        return np.clip(np.round(ndi.gaussian_filter(img.astype(np.float64), level)), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        return jpeg_roundtrip(img, level)
    raise ValueError(kind)


def read_err(fam, bits, kind, level, rng):
    """返回 (误差值, 是否拒解)；grad 的误差就是 100-命中率。"""
    img = C.quant(h5.decode(SPECS[fam]), bits)
    img = degrade(img, kind, level, rng)
    out = C.infer(img, fam, bits)
    if not out:
        return np.nan, True
    if fam == "radial":
        return abs(out["rmax"] - SPECS[fam]["rmax"]), False
    if fam == "stripes-x":
        return abs(out["period"] - SPECS[fam]["period"]) / SPECS[fam]["period"] * 100, False
    if fam == "sine-x":
        return abs(out["amp"] - SPECS[fam]["amp"]), False
    ok = int(out["lo"]) == SPECS[fam]["lo"] and int(out["hi"]) == SPECS[fam]["hi"]
    return (0.0 if ok else 100.0), False


def main():
    rng = np.random.default_rng(20261228)
    res = {}
    rows = [("noise", "高斯噪声 σ", NOISE), ("blur", "高斯模糊 r (px)", BLUR), ("jpeg", "JPEG 质量 q", JPEG)]

    fig, axes = plt.subplots(3, 4, figsize=(17.4, 10.6))
    for r, (kind, xlabel, levels) in enumerate(rows):
        for c, fam in enumerate(FAMS):
            ax = axes[r, c]
            for bits in BITS:
                errs, miss = [], []
                for lv in levels:
                    e, rej = read_err(fam, bits, kind, lv, rng)
                    errs.append(e)
                    miss.append((lv, rej))
                col, mk = STYLE[bits]
                key = "%s|%s|%d" % (kind, fam, bits)
                res[key] = [None if (isinstance(x, float) and np.isnan(x)) else round(x, 3) for x in errs]
                res[key + "|reject"] = [lv for lv, rej in miss if rej]
                ax.plot(levels, errs, marker=mk, ms=4.5, lw=1.6, color=col, label="%d bit" % bits)
                # 拒解点单独打叉（空心红叉压在断点上）
                for lv, e, rej in zip(levels, errs, [m[1] for m in miss]):
                    if rej:
                        ax.plot([lv], [0], marker="x", ms=8, mew=1.8, color="#a11", ls="none")
            if r == 0:
                ax.set_title(fam, fontsize=13)
            if kind == "jpeg" and fam == "grad-x":
                pass
            ax.set_xlabel(xlabel, fontsize=9)
            if fam == "grad-x":
                ax.set_ylim(-6, 110)
                ax.set_ylabel("命中率 (%)", fontsize=9)
                ax.axhline(0, color="#888", lw=0.8, ls=":")
            else:
                ax.set_ylabel({"radial": "|Δrmax| (px)",
                               "stripes-x": "period 相对误差 (%)",
                               "sine-x": "|Δamp| (灰阶)"}[fam], fontsize=9)
                flat = all(v == 0 or v is None for v in res["%s|%s|%d" % (kind, fam, bits)]
                           for bits in BITS)
                if flat:
                    ax.set_ylim(-0.05, 0.05)
                    ax.text(0.5, 0.55, "全程 0.00（精确）", transform=ax.transAxes,
                            ha="center", fontsize=12)
                else:
                    hi = max([v for b in BITS for v in res["%s|%s|%d" % (kind, fam, b)]
                              if v is not None] + [1e-9])
                    ax.set_ylim(-0.06 * hi, 1.18 * hi)
            ax.grid(alpha=0.25, lw=0.6)
            ax.tick_params(labelsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#a11", marker="x", ls="none", ms=8, mew=1.8))
    labels.append("拒解（None）")
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("珩速Ⅱ · 退化边界：噪声 / 模糊 / JPEG 三种退化下的反解读数（红叉 = 估计器拒解）",
                 fontsize=14.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.955))
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "测评_退化拒解.png"), dpi=138)
    with open(os.path.join(d, "figs", "测评_退化拒解.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for fam in FAMS:
        for kind in ("noise", "blur", "jpeg"):
            for b in BITS:
                v = res["%s|%s|%d" % (kind, fam, b)]
                print(kind, fam, b, "reject@", res["%s|%s|%d|reject" % (kind, fam, b)], "vals", v)


if __name__ == "__main__":
    main()
