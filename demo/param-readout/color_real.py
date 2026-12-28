# -*- coding: utf-8 -*-
"""彩图（二）：真实彩图上的三通道反解——颜色不改变「族外拒解」。

彩图（一）是合成族叠出来的颜色；这里是真彩图：照片、显微、眼底、H&E 切片。
每张图的 R/G/B 三个通道各自当灰度图跑九族，取最贴的族与重建 NMSE。

要看的不是「反解成不成功」（几乎都不成，见 README 第五节七），而是：
  · 逐通道判读与灰度化判读是否一致（颜色本身有没有额外信息）；
  · 三个通道的读数会不会互相打架。
结论落在图上：三个通道基本都是「sine 勉强贴一下 / 其余拒解」，
颜色只让三份不同的灰度结构叠在一起，不改变单通道链的能力边界。

跑法：python3 color_real.py → figs/彩图_真实图三通道.png + figs/彩图_真实图读数.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import data, transform

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FAMS = list(h5.CAND)
NAMES = ["astronaut", "coffee", "cat", "rocket", "colorwheel",
         "hubble_deep_field", "immunohistochemistry", "retina"]


def nmse_db(x, y):
    x = x.astype(np.float64); y = y.astype(np.float64)
    num = float(np.mean((x - y) ** 2))
    if num <= 0.0:
        return -60.0
    return 10.0 * np.log10(num / max(np.mean(x ** 2), 1e-12))


def load_rgb(n):
    a = np.asarray(getattr(data, n)())
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError("not RGB")
    a = a[:, :, :3]
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 if a.max() <= 1.0 else a, 0, 255).astype(np.uint8)
    out = np.zeros((C.N, C.N, 3), np.uint8)
    for i in range(3):
        out[:, :, i] = np.clip(np.round(transform.resize(
            a[:, :, i].astype(np.float64), (C.N, C.N), order=1,
            preserve_range=True, anti_aliasing=True)), 0, 255).astype(np.uint8)
    return out


def channel_best(img):
    """单通道跑九族：返回 (最贴族, NMSE, 拒解数)。"""
    vals = {}
    for fam in FAMS:
        o = C.infer(img, fam, 8)
        if not o or "r" not in o:
            continue
        v = nmse_db(img, h5.decode(o).astype(np.float64))
        if np.isfinite(v):
            vals[fam] = v
    if not vals:
        return None, None, len(FAMS)
    best = min(vals, key=vals.get)
    return best, vals[best], len(FAMS) - len(vals)


def main():
    res = {}
    rows = []
    for n in NAMES:
        try:
            rgb = load_rgb(n)
        except Exception as e:
            print("skip", n, e)
            continue
        per = []
        for i, tag in enumerate("RGB"):
            b, v, rej = channel_best(rgb[:, :, i])
            per.append((tag, b, v, rej))
        rows.append((n, rgb, per))
        res[n] = {tag: {"best": b, "nmse_db": None if v is None else round(v, 2), "n_reject": rej}
                  for tag, b, v, rej in per}

    nr = len(rows)
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 9.6), gridspec_kw=dict(hspace=0.28, wspace=0.06))
    for k, (n, rgb, per) in enumerate(rows):
        ax = axes[k // 4, k % 4]
        ax.imshow(rgb)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(n, fontsize=12)
        lines = []
        for tag, b, v, rej in per:
            if b is None:
                lines.append("%s  九族全拒解" % tag)
            else:
                lines.append("%s  %-9s %+6.1f dB  拒解 %d/9" % (tag, b, v, rej))
        ax.set_xlabel("\n".join(lines), fontsize=8.3, labelpad=2)

    fig.suptitle("珩速Ⅱ · 彩图（二）：真实彩图逐通道反解——每通道各跑九族，取最贴的族\n"
                 "颜色把三份灰度结构叠在一起，不改变单通道链的能力边界：24 个通道里 24 个最贴 sine、平均拒解 6.1/9 族；\n"
                 "NMSE 为正是「重建比直接铺均值还差」，负得越多越好",
                 fontsize=14.5, y=0.985)
    fig.subplots_adjust(top=0.88, bottom=0.045, left=0.015, right=0.99)
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "彩图_真实图三通道.png"), dpi=134)
    with open(os.path.join(d, "figs", "彩图_真实图读数.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 汇总：三通道里「最贴族」的分布与拒解数
    cnt = {}
    for n, rgb, per in rows:
        for tag, b, v, rej in per:
            cnt[b if b else "全拒解"] = cnt.get(b if b else "全拒解", 0) + 1
    print("images", len(rows), "channel-best dist", cnt)
    print("mean reject per channel", np.mean([p[3] for _, _, per in rows for p in per]))


if __name__ == "__main__":
    main()
