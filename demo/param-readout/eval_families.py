# -*- coding: utf-8 -*-
"""测评图一：全族反解精度（本仓 h5_local 的辛档估计器，合成语料）。

三块：
  (a) grad 整数反解命中率：lo/hi 逐位与真值相同才算命中；
  (b) radial / stripes / sine 的参数误差：radial 是 rmax 绝对误差（px），
      stripes 是 period 相对误差（%），sine 是 amp 绝对误差（灰阶）；
  (c) sine 的位深自读：read_bits_profile 从单帧剖面读回位深（只覆盖 8/6/4）。

跑法：python3 eval_families.py → figs/测评_全族反解.png + 读数 json
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
import h5_local as h5

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BITS3 = [8, 4, 2]
BITS4 = [8, 6, 4]
M = 40          # 每格样本数
SEED = 20261228


def specs(fam, n, seed):
    r = np.random.default_rng(seed)
    return [h5.random_spec(fam, r) for _ in range(n)]


def main():
    res = {}
    t0 = time.time()

    # (a) grad 整数反解命中率
    hit = {}
    for bits in BITS3:
        ok = tot = 0
        for fam in ("grad-x", "grad-y"):
            for s in specs(fam, M, SEED + bits):
                img = C.quant(h5.decode(s), bits)
                out = C.infer(img, fam, bits)
                tot += 1
                if out and int(out["lo"]) == s["lo"] and int(out["hi"]) == s["hi"]:
                    ok += 1
        hit[bits] = ok / tot
    res["grad_hit"] = hit

    # (b) 三族参数误差
    err = {"radial": {}, "stripes-x": {}, "sine-x": {}}
    for bits in BITS3:
        e = []
        for s in specs("radial", M, SEED + bits):
            out = C.infer(C.quant(h5.decode(s), bits), "radial", bits)
            e.append(abs(out["rmax"] - s["rmax"]) if out else np.nan)
        err["radial"][bits] = float(np.nanmean(e))

        e = []
        for s in specs("stripes-x", M, SEED + bits):
            out = C.infer(C.quant(h5.decode(s), bits), "stripes-x", bits)
            e.append(abs(out["period"] - s["period"]) / s["period"] * 100 if out else np.nan)
        err["stripes-x"][bits] = float(np.nanmean(e))

        e = []
        for s in specs("sine-x", M, SEED + bits):
            out = C.infer(C.quant(h5.decode(s), bits), "sine-x", bits)
            e.append(abs(out["amp"] - s["amp"]) if out else np.nan)
        err["sine-x"][bits] = float(np.nanmean(e))
    res["param_err"] = err

    # (c) sine 位深自读
    selfread = {}
    for bits in BITS4:
        ok = 0
        for s in specs("sine-x", M, SEED + bits):
            # 剖面用浮点（与链路一致）：若先把图压成 uint8，6bit 格点非整数、取整偏差 0.9
            # 会越过 read_bits_profile 的 0.5 阈值，读回 8 —— 那是模拟口径的假象，不是估计器问题。
            L = float(2 ** bits - 1)
            img = np.round(h5.decode(s).astype(np.float64) / 255.0 * L) / L * 255.0
            proj = img.sum(axis=0) / C.N
            ok += int(h5.read_bits_profile(proj) == bits)
        selfread[bits] = ok / M
    res["sine_bits_selfread"] = selfread
    res["wall_seconds"] = round(time.time() - t0, 2)

    # ---- 画 ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax = axes[0]
    ax.bar([str(b) for b in BITS3], [hit[b] * 100 for b in BITS3], color="#2f6f9f", width=0.55)
    for i, b in enumerate(BITS3):
        ax.text(i, hit[b] * 100 + 2, "%.0f%%" % (hit[b] * 100), ha="center", fontsize=11)
    ax.set_ylim(0, 108); ax.set_xlabel("位深 (bit)"); ax.set_ylabel("命中率 (%)")
    ax.set_title("(a) grad 整数反解：lo/hi 逐位精确命中")

    ax = axes[1]
    x = np.arange(3); w = 0.26
    for k, bits in enumerate(BITS3):
        vals = [err["radial"][bits], err["stripes-x"][bits], err["sine-x"][bits]]
        drawn = [max(v, 1.2e-2) for v in vals]
        ax.bar(x + (k - 1) * w, drawn, w, label="%d bit" % bits,
               hatch=["" if v > 1e-9 else "//" for v in vals], edgecolor="white")
        for xi, v, dv in zip(x + (k - 1) * w, vals, drawn):
            ax.text(xi, dv * 1.12, "%.2f" % v, ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 30)
    ax.set_xticks(x); ax.set_xticklabels(["radial\nrmax 绝对误差 (px)",
                                          "stripes-x\nperiod 相对误差 (%)",
                                          "sine-x\namp 绝对误差 (灰阶)"], fontsize=10)
    ax.set_title("(b) 三族参数误差（越小越好，对数轴）")
    ax.legend(fontsize=9, ncol=3)

    ax = axes[2]
    ax.bar([str(b) for b in BITS4], [selfread[b] * 100 for b in BITS4],
           color="#a35b2f", width=0.55)
    for i, b in enumerate(BITS4):
        ax.text(i, selfread[b] * 100 + 2, "%.0f%%" % (selfread[b] * 100), ha="center", fontsize=11)
    ax.set_ylim(0, 108); ax.set_xlabel("位深 (bit)"); ax.set_ylabel("读对率 (%)")
    ax.set_title("(c) sine 位深自读（只覆盖 8/6/4）")

    fig.suptitle("珩速Ⅱ · 全族反解精度（合成语料 %d 样本/格，seed=%d）" % (M, SEED), fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "测评_全族反解.png"), dpi=140)
    with open(os.path.join(d, "figs", "测评_全族反解.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
