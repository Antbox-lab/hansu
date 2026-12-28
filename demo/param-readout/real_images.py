# -*- coding: utf-8 -*-
"""测评图四（泛化边界）：真实图集上的反解。

合成九族是理想图；真实照片/扫描件不是。这张图问一件事：
把真实图硬塞进九族模型，估计器报出来的参数能不能重建原图？

素材：scikit-image 随包的真实图集（camera / coffee / chelsea / page / brick / grass /
gravel / moon / text / astronaut / retina / immunohistochemistry / coins / horse / cell），
统一灰度、缩到 256×256（与该链的 N 对齐）。图集不随包分发，运行时由 scikit-image 提供。

三块：
  (a) 15 张真实图缩略图，标题为「最贴的族 + 该族参数、重建 NMSE」；
  (b) 真实图 × 九族 的重建 NMSE 热图（dB，越大越好；空格 = 该族估计器拒解）；
  (c) 参照：同样算法在九族合成图上自重建的 NMSE（干净 8bit），与真实图对照。

跑法：python3 real_images.py → figs/泛化_真实图集.png + figs/泛化_真实图集.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from skimage import color, data, transform

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FAMS = list(h5.CAND)
NAMES = ["camera", "coffee", "chelsea", "page", "brick", "grass", "gravel",
         "moon", "text", "astronaut", "retina", "immunohistochemistry",
         "coins", "horse", "cell"]


def load(n):
    a = np.asarray(getattr(data, n)())
    if a.ndim == 3:
        a = color.rgb2gray(a) * 255.0
    a = np.asarray(a, np.float64)
    if a.max() <= 1.0:
        a = a * 255.0
    a = transform.resize(a, (C.N, C.N), order=1, preserve_range=True, anti_aliasing=True)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def nmse_db(x, y):
    """重建 NMSE（dB）。逐像素完全一致时返回 -60 作为下界记号（log10(0) 无意义）。"""
    x = x.astype(np.float64); y = y.astype(np.float64)
    num = float(np.mean((x - y) ** 2))
    if num <= 0.0:
        return -60.0
    return 10.0 * np.log10(num / max(np.mean(x ** 2), 1e-12))


def probe(img):
    """对一张真实图跑九族，返回 {fam: (nmse_db or None, spec or None)}。"""
    out = {}
    for fam in FAMS:
        o = C.infer(img, fam, 8)
        if not o or "r" not in o:
            out[fam] = (None, None)
            continue
        out[fam] = (nmse_db(img, h5.decode(o).astype(np.float64)), o)
    return out


def main():
    imgs = []
    for n in NAMES:
        try:
            imgs.append((n, load(n)))
        except Exception as e:      # 该版本没有这张图就跳过，不编造
            print("skip", n, e)
    res = {"images": {}, "synthetic_ref": {}}

    grid = []
    for n, im in imgs:
        pr = probe(im)
        valid = {k: v[0] for k, v in pr.items() if v[0] is not None and np.isfinite(v[0])}
        best = min(valid, key=valid.get) if valid else None
        grid.append((n, im, pr, best))
        res["images"][n] = {
            "n_reject": sum(1 for v in pr.values() if v[0] is None),
            "best": best,
            "best_nmse_db": None if best is None else round(valid[best], 2),
            "per_family_nmse_db": {k: (None if v[0] is None else round(v[0], 2)) for k, v in pr.items()},
        }

    # (c) 参照：九族合成图自重建（干净 8bit，各族取 random_spec 的典型规格）
    syn = {
        "const": {"r": "const", "c": 140},
        "grad-x": {"r": "grad", "axis": "x", "lo": 24, "hi": 232},
        "grad-y": {"r": "grad", "axis": "y", "lo": 24, "hi": 232},
        "checker": {"r": "checker", "size": 24},
        "stripes-x": {"r": "stripes", "axis": "x", "period": 40, "on": 22},
        "stripes-y": {"r": "stripes", "axis": "y", "period": 40, "on": 22},
        "radial": {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 100.0},
        "sine-x": {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 0.8},
        "sine-y": {"r": "sine", "axis": "y", "amp": 56.0, "period": 80.0, "phase": 0.8},
    }
    for fam, spec in syn.items():
        img = h5.decode(spec)
        o = C.infer(img, fam, 8)
        nm = nmse_db(img, h5.decode(o).astype(np.float64)) if o else None
        res["synthetic_ref"][fam] = ("只认族" if nm is None else round(nm, 2))

    # ---- 画 ----
    n = len(grid)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(18.2, 3.55 * nrow + 3.3))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1.5] * nrow + [1.85], hspace=0.42, wspace=0.16)

    for i, (name, im, pr, best) in enumerate(grid):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        if best is None:
            sub = "九族全拒解"
        else:
            nl = sum(1 for v in pr.values() if v[0] is None)
            sub = "最贴 %s：%+.1f dB（拒解 %d/9）" % (best, pr[best][0], nl)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel(sub, fontsize=8.6, labelpad=2)

    # (b) 热图
    ax = fig.add_subplot(gs[nrow, :])
    M = np.full((n, len(FAMS)), np.nan)
    for i, (name, im, pr, best) in enumerate(grid):
        for j, fam in enumerate(FAMS):
            v = pr[fam][0]
            M[i, j] = v if (v is not None and np.isfinite(v)) else np.nan
    cmap = LinearSegmentedColormap.from_list("nm", ["#22223b", "#4a4e69", "#c9ada7", "#f2e9e4"])
    cmap.set_bad("#d94f4f")
    im0 = ax.imshow(M, cmap=cmap, vmin=-24, vmax=0, aspect="auto")
    ax.set_xticks(range(len(FAMS)))
    def _ref(f):
        v = res["synthetic_ref"][f]
        return v if isinstance(v, str) else "%+.1f dB" % v
    ax.set_xticklabels(["%s\n%s" % (f, _ref(f)) for f in FAMS], fontsize=8.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels([g[0] for g in grid], fontsize=8.8)
    for i in range(n):
        for j in range(len(FAMS)):
            v = M[i, j]
            ax.text(j, i, "拒" if not np.isfinite(v) else "%.0f" % v, ha="center", va="center",
                    fontsize=7.4, color="#fff" if (np.isfinite(v) and v < -12) else "#2a2a2a")
    ax.set_title("真实图 × 九族：反解参数重建后的 NMSE (dB，0 为「和原图一样差」，负得越多越好；\n"
                 "红色「拒」= 该族估计器返回 None；列标题第二行是同一算法在九族合成图上的自重建 NMSE，作对照)",
                 fontsize=11)
    cb = fig.colorbar(im0, ax=ax, pad=0.008, fraction=0.02)
    cb.set_label("NMSE (dB)", fontsize=9)

    fig.suptitle("珩速Ⅱ · 泛化边界：九族模型之外的图像（scikit-image 真实图集，灰度 256×256，8bit）",
                 fontsize=15, y=0.995)
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "泛化_真实图集.png"), dpi=136, bbox_inches="tight")
    with open(os.path.join(d, "figs", "泛化_真实图集.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({"synthetic_ref": res["synthetic_ref"]}, ensure_ascii=False))
    for k, v in res["images"].items():
        print("%-22s reject=%d best=%s %s" % (k, v["n_reject"], v["best"], v["best_nmse_db"]))


if __name__ == "__main__":
    main()
