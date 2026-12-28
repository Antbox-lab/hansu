# -*- coding: utf-8 -*-
"""测评图补充：最贴族重建对照。

第五节（七）里那个 −15.6 dB 容易被读成「差一点就解出来了」。这张图把「最贴的族」的
重建结果直接摆出来：真实图上最贴的 sine 只剩均值加一点点条纹，族内对照却几乎逐像素。

四行：text / moon / astronaut 三张真实图 + 一行合成 radial 作对照。
左列原图，右列「最贴族」参数 decode 回来的图，标题写字号与 NMSE。

跑法：python3 real_fit.py → figs/泛化_真实图_重建对照.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, data, transform

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAMES = ["text", "moon", "astronaut"]


def load(n):
    a = np.asarray(getattr(data, n)())
    if a.ndim == 3:
        a = color.rgb2gray(a) * 255.0
    a = transform.resize(np.asarray(a, np.float64), (C.N, C.N), order=1,
                         preserve_range=True, anti_aliasing=True)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def nmse_db(x, y):
    x = x.astype(np.float64); y = y.astype(np.float64)
    num = float(np.mean((x - y) ** 2))
    if num <= 0.0:
        return -60.0
    return 10.0 * np.log10(num / max(np.mean(x ** 2), 1e-12))


def best_fit(img):
    best = None
    for fam in h5.CAND:
        o = C.infer(img, fam, 8)
        if not o or "r" not in o:
            continue
        v = nmse_db(img, h5.decode(o).astype(np.float64))
        if not np.isfinite(v):
            continue
        if best is None or v < best[1]:
            best = (fam, v, o)
    return best


def main():
    rows = []
    for n in NAMES:
        im = load(n)
        fam, v, o = best_fit(im)
        rows.append((n, im, fam, v, h5.decode(o).astype(np.float64)))
    # 族内对照：合成 radial
    sp = {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 100.0}
    im = h5.decode(sp)
    o = C.infer(im, "radial", 8)
    rows.append(("合成 radial（对照）", im, "radial", nmse_db(im, h5.decode(o).astype(np.float64)),
                 h5.decode(o).astype(np.float64)))

    fig, axes = plt.subplots(len(rows), 2, figsize=(8.4, 3.05 * len(rows)))
    for i, (n, im, fam, v, rec) in enumerate(rows):
        axes[i, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[i, 0].set_title("%s · 原图" % n, fontsize=11)
        axes[i, 1].imshow(rec, cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_title("最贴族 %s 的重建：%.1f dB" % (fam, v), fontsize=11)
        for j in (0, 1):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.suptitle("最贴族重建对照：族内几乎逐像素（−50 dB 以下），族外只剩均值加一条很弱的正弦（0 ~ −16 dB）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    d = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(d, "figs", "泛化_真实图_重建对照.png")
    fig.savefig(out, dpi=130)
    for n, im, fam, v, rec in rows:
        print("%-20s best=%-9s %+.2f dB" % (n, fam, v))


if __name__ == "__main__":
    main()
