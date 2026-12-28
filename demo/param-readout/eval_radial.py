# -*- coding: utf-8 -*-
"""测评图二：radial 固定标尺（V21）——改前 vs 改后。

左：2bit 噪声时序，t=1..16 帧平均，σ 两档（0.5 / 1.0 灰度级），3 档 rmax × 4 次重复取绝对均。
    两种口径各自跑：A 原器（lo/hi = 剖面 min/max）、B 固定标尺（lo/hi = 0/255）。
右：干净 8bit 的 rmax 稠密扫描（60..180，每 5 一格），两口径的绝对误差。

噪声与量化口径照 V21d 原脚本（2026-12-27 验收），不改判据。
跑法：python3 eval_radial.py → figs/测评_radial固定标尺.png + json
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

D = C.D
CNT = C.CNT


def prof_of(img):
    return np.bincount(C.DIDX.ravel(), weights=np.asarray(img, np.float64).ravel(),
                       minlength=C.N) / np.maximum(CNT, 1)


def est(prof, mode):
    if mode == "A":
        lo, hi = float(prof.min()), float(prof.max())
    else:
        lo, hi = 0.0, 255.0
    if hi - lo < 1.0:
        return None
    nrm = (prof - lo) / (hi - lo)
    j = np.where((nrm[:-1] <= 0.5) & (nrm[1:] > 0.5))[0]
    if len(j) == 0:
        return None
    i = int(j[0])
    den = nrm[i + 1] - nrm[i]
    t = 0.0 if den <= 1e-12 else float(np.clip((0.5 - nrm[i]) / den, 0, 1))
    return 2.0 * (i + t)


def radial_img(rmax):
    return h5.decode({"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": float(rmax)})


def noisy_img(rmax, bits, t, sigma_lv, rng):
    L = float(2 ** bits - 1)
    I = radial_img(rmax).astype(np.float64) / 255.0
    if t == 1:
        return np.clip(np.round(I * L) / L * 255, 0, 255).astype(np.uint8)
    acc = np.zeros(I.shape)
    for _ in range(t):
        acc += np.clip(I + rng.normal(0, sigma_lv / L, I.shape), 0, 1)
    acc /= t
    return np.clip(np.round(acc * 255), 0, 255).astype(np.uint8)


TS = [1, 2, 4, 8, 16]
SIGMAS = (0.5, 1.0)


def main():
    res = {"series": {}, "sweep": {}}
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax = axes[0]
    for sig in SIGMAS:
        for mode, color, name in (("A", "#b0413e", "改前 min/max"),
                                  ("B", "#2f6f9f", "改后 固定 0/255")):
            ys = []
            for t in TS:
                e = []
                for rmax in (80.0, 100.0, 115.0):
                    for rep in range(4):
                        im = noisy_img(rmax, 2, t, sig, np.random.default_rng(9000 + rep))
                        v = est(prof_of(im), mode)
                        e.append(None if v is None else abs(v - rmax))
                e = [x for x in e if x is not None]
                ys.append(float(np.mean(e)) if e else np.nan)
            ls = "-" if sig == 0.5 else "--"
            ax.plot(TS, ys, ls, marker="o" if mode == "B" else "s", color=color,
                    label="%s · σ=%.1f" % (name, sig), lw=1.9, ms=5)
            res["series"]["%s_sigma%.1f" % (mode, sig)] = [round(x, 3) for x in ys]
    ax.set_xscale("log", base=2)
    ax.set_xticks(TS); ax.set_xticklabels([str(t) for t in TS])
    ax.set_xlabel("帧平均张数 t（2bit）"); ax.set_ylabel("rmax 绝对误差（px）")
    ax.set_title("(a) 噪声时序：改前随 t 抬头，改后被压住")
    ax.legend(fontsize=8.5, ncol=2); ax.grid(alpha=0.3)

    ax = axes[1]
    rmaxs = list(range(60, 181, 5))
    for mode, color, name in (("A", "#b0413e", "改前"), ("B", "#2f6f9f", "改后")):
        ys = []
        for rmax in rmaxs:
            v = est(prof_of(radial_img(float(rmax))), mode)
            ys.append(abs(v - rmax) if v is not None else np.nan)
        ax.plot(rmaxs, ys, marker="o", ms=4, color=color, label=name, lw=1.8)
        res["sweep"][mode] = [round(float(x), 3) for x in ys]
    res["sweep"]["rmax_list"] = rmaxs
    ax.set_xlabel("真值 rmax（px）"); ax.set_ylabel("绝对误差（px）")
    ax.set_title("(b) 干净 8bit 稠密扫描（60–180）：两口径逐点重合 = 恒等变换")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    res["series"]["t_list"] = TS
    fig.suptitle("珩速Ⅱ · radial 固定标尺：不再跟着剖面极值漂（V21 改法）", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "测评_radial固定标尺.png"), dpi=140)
    with open(os.path.join(d, "figs", "测评_radial固定标尺.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res["series"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
