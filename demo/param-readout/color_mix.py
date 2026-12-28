# -*- coding: utf-8 -*-
"""彩图（一）：九种「三族叠色」组合。

单通道链做彩图的正确用法是逐通道各跑一遍。这里把 9 族里挑三族分别塞进 R/G/B，
做九种组合——每种组合都是「一张彩图 = 三张灰度图」，三族结构叠在一起，逐通道反解、
逐通道重建，再合回彩图算 PSNR。

看两件事：
  1. 叠色之后逐通道读数与单通道一致（颜色不影响结构判读）；
  2. checker / const 只判族或只报中位数，所以它们的通道给不出 PSNR 意义上的参数重建。

跑法：python3 color_mix.py → figs/彩图_九种三族叠色.png + figs/彩图_叠色读数.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 九种组合：每行三族规格（顺序为 R / G / B）
SPEC = {
    "const":     {"r": "const", "c": 120},
    "grad-x":    {"r": "grad", "axis": "x", "lo": 20, "hi": 240},
    "grad-y":    {"r": "grad", "axis": "y", "lo": 40, "hi": 220},
    "checker":   {"r": "checker", "size": 24},
    "stripes-x": {"r": "stripes", "axis": "x", "period": 40, "on": 22},
    "stripes-y": {"r": "stripes", "axis": "y", "period": 32, "on": 18},
    "radial":    {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 96.0},
    "sine-x":    {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 1.2},
    "sine-y":    {"r": "sine", "axis": "y", "amp": 44.0, "period": 64.0, "phase": 0.4},
}

COMBOS = [
    ("radial", "sine-x", "grad-x"),
    ("stripes-x", "radial", "sine-y"),
    ("checker", "grad-y", "sine-x"),
    ("sine-x", "stripes-y", "radial"),
    ("grad-x", "checker", "stripes-y"),
    ("const", "radial", "sine-x"),
    ("radial", "grad-y", "stripes-x"),
    ("sine-y", "const", "checker"),
    ("stripes-y", "sine-x", "grad-x"),
]


def psnr(a, b):
    m = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return 99.0 if m < 1e-12 else 20 * np.log10(255 / np.sqrt(m))


def read_channel(fam, spec, img):
    """返回 (重建通道, 读数文字, 是否可参数重建)。"""
    if fam == "checker":
        return h5.decode(spec), "只认族", False
    if fam == "const":
        c = int(np.median(img))
        return h5.decode({"r": "const", "c": c}), "c = %d" % c, True
    est = C.infer(img, fam, 8)
    if est is None:
        return img, "拒解", False
    if fam == "radial":
        s2 = {"r": "radial", "cx": est["cx"], "cy": est["cy"], "rmax": est["rmax"]}
        txt = "rmax = %.2f" % est["rmax"]
    elif fam.startswith("stripes"):
        s2 = {"r": "stripes", "axis": fam[-1], "period": est["period"], "on": est["on"]}
        txt = "period/on = %.1f/%.0f" % (est["period"], est["on"])
    elif fam.startswith("sine"):
        s2 = {"r": "sine", "axis": fam[-1], "amp": est["amp"], "period": est["period"],
              "phase": est["phase"]}
        txt = "amp = %.1f, period = %.1f" % (est["amp"], est["period"])
    else:
        s2 = {"r": "grad", "axis": fam[-1], "lo": int(est["lo"]), "hi": int(est["hi"])}
        txt = "lo/hi = %d/%d" % (est["lo"], est["hi"])
    return h5.decode(s2), txt, True


def main():
    res = {}
    fig, axes = plt.subplots(3, 3, figsize=(13.4, 16.8),
                             gridspec_kw=dict(hspace=0.42, wspace=0.07))
    for k, combo in enumerate(COMBOS):
        ax = axes[k // 3, k % 3]
        chans, texts, rebuilt, ok = [], [], [], True
        for tag, fam in zip("RGB", combo):
            spec = SPEC[fam]
            src = h5.decode(spec)
            ch, txt, can = read_channel(fam, spec, src)
            chans.append(src)
            rebuilt.append(ch)
            texts.append("%s %-9s %s" % (tag, fam, txt))
            ok = ok and can
        color = np.stack(chans, axis=2)
        rec = np.stack(rebuilt, axis=2)
        p = psnr(color, rec) if ok else None
        res["%d" % (k + 1)] = {"combo": list(combo), "readout": texts,
                               "psnr_db": None if p is None else round(p, 2)}
        ax.imshow(color)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("组合 %d" % (k + 1), fontsize=12)
        ax.set_xlabel("\n".join(texts) + ("\nPSNR %.2f dB" % p if p else "\nPSNR —（含不可参数重建通道）"),
                      fontsize=8.4, labelpad=3)
    fig.suptitle("珩速Ⅱ · 彩图（一）：九种三族叠色组合——R/G/B 各放一族，逐通道反解后合回",
                 fontsize=15, y=0.997)
    fig.subplots_adjust(top=0.955, bottom=0.055, left=0.02, right=0.985)
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "彩图_九种三族叠色.png"), dpi=132)
    with open(os.path.join(d, "figs", "彩图_叠色读数.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v["psnr_db"] for k, v in res.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
