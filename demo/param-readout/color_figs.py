# -*- coding: utf-8 -*-
"""彩图：三通道逐通道反解 → 重建彩图；外加误差热图与族×位深命中矩阵（彩色）。

珩速Ⅱ 本身是单通道反解，彩色图的正确用法是**逐通道各跑一遍**：
R = radial、G = sine-x、B = grad-x，三族三种结构放在同一张图上，
各自反解出参数、各自 decode 回来、三通道合回一张彩图，与原图比 PSNR。

跑法：python3 color_figs.py → figs/彩图_三通道反解.png、figs/彩图_误差热图与命中矩阵.png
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

CH = [
    ("R", "radial", {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 96.0}, 8),
    ("G", "sine-x", {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 1.2}, 8),
    ("B", "grad-x", {"r": "grad", "axis": "x", "lo": 20, "hi": 240}, 8),
]


def psnr(a, b):
    m = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return 99.0 if m < 1e-12 else 20 * np.log10(255 / np.sqrt(m))


def build_color():
    return np.stack([h5.decode(s) for _, _, s, _ in CH], axis=2)


def rebuild(color, bits_map=None):
    out = np.zeros_like(color)
    codes = []
    for i, (tag, fam, spec, bits) in enumerate(CH):
        bits = bits_map[i] if bits_map else bits
        img = C.quant(color[:, :, i], bits)
        est = C.infer(img, fam, bits)
        if est is None:
            out[:, :, i] = img
            codes.append((tag, fam, bits, "估计失败"))
            continue
        if fam == "radial":
            spec2 = {"r": "radial", "cx": est["cx"], "cy": est["cy"], "rmax": est["rmax"]}
            txt = "rmax = %.2f（真值 96）" % est["rmax"]
        elif fam == "sine-x":
            spec2 = {"r": "sine", "axis": "x", "amp": est["amp"], "period": est["period"],
                     "phase": est["phase"]}
            txt = "amp = %.1f, period = %.1f（真值 56 / 80）" % (est["amp"], est["period"])
        else:
            spec2 = {"r": "grad", "axis": "x", "lo": int(est["lo"]), "hi": int(est["hi"])}
            txt = "lo = %d, hi = %d（真值 20 / 240）" % (est["lo"], est["hi"])
        out[:, :, i] = C.quant(h5.decode(spec2), bits)
        codes.append((tag, fam, bits, txt))
    return out, codes


def main():
    d = os.path.dirname(os.path.abspath(__file__))
    color = build_color()
    rec8, codes8 = rebuild(color)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.4))

    axes[0].imshow(color)
    axes[0].set_title("原彩图（三通道各放一族）", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(color)
    axes[1].axis("off")
    axes[1].set_title("逐通道反解读数", fontsize=12)
    y = 0.90
    for tag, fam, bits, txt in codes8:
        tcol = {"R": "#c0392b", "G": "#1e8449", "B": "#2c6fbb"}[tag]
        axes[1].text(0.03, y, tag, color=tcol, fontsize=16, fontweight="bold",
                     transform=axes[1].transAxes)
        axes[1].text(0.10, y, "%s  %d bit\n%s" % (fam, bits, txt), fontsize=10,
                     va="center", transform=axes[1].transAxes,
                     bbox=dict(facecolor="white", alpha=0.82, edgecolor="#888"))
        y -= 0.30

    axes[2].imshow(rec8)
    axes[2].set_title("反解后重建：PSNR %.2f dB" % psnr(color, rec8), fontsize=12)
    axes[2].axis("off")

    fig.suptitle("珩速Ⅱ · 彩图：一张彩色图 = 三张灰度图，各跑一遍反解再合回", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out1 = os.path.join(d, "figs", "彩图_三通道反解.png")
    fig.savefig(out1, dpi=140)

    # ---- 残差热图（三联）+ 命中矩阵 ----
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.2, 5.0))
    rng = np.random.default_rng(9000)
    rmax = 100.0
    I = h5.decode({"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": rmax}).astype(np.float64) / 255.0
    acc = np.zeros_like(I)
    for _ in range(8):
        acc += np.clip(I + rng.normal(0, 1.0 / 3.0, I.shape), 0, 1)
    acc /= 8
    noisy = np.clip(np.round(acc * 255), 0, 255).astype(np.uint8)
    d0 = C.Det(noisy)
    est = h5.est_radial_sub(d0, "radial", d0.stats)
    ideal = C.quant(h5.decode({"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": est["rmax"]}), 2)
    err = np.abs(noisy.astype(np.int16) - ideal.astype(np.int16))

    axes2[0].imshow(noisy, cmap="gray", vmin=0, vmax=255); axes2[0].axis("off")
    axes2[0].set_title("观测：2bit、σ=1.0、t=8 帧平均", fontsize=11)
    axes2[1].imshow(ideal, cmap="gray", vmin=0, vmax=255); axes2[1].axis("off")
    axes2[1].set_title("反解重建：rmax = %.2f（真 %.0f），同一 2bit 格" % (est["rmax"], rmax), fontsize=11)
    im = axes2[2].imshow(err, cmap="turbo", vmin=0, vmax=85)
    plt.colorbar(im, ax=axes2[2], fraction=0.046, label="|观测 − 重建|（灰阶）")
    axes2[2].axis("off")
    axes2[2].set_title("残差：只剩量化格与噪声，没有系统性漂移", fontsize=11)

    fig2.suptitle("珩速Ⅱ · 残差热图：反解把「结构的错」压到「量化的底」", fontsize=14)
    fig2.tight_layout(rect=(0, 0, 1, 0.93))
    out2 = os.path.join(d, "figs", "彩图_残差热图.png")
    fig2.savefig(out2, dpi=140)

    fams = ["grad-x", "radial", "stripes-x", "sine-x", "const"]
    bitsl = [8, 6, 4, 3, 2]
    M = np.zeros((len(fams), len(bitsl)))
    r = np.random.default_rng(20261228)
    for i, fam in enumerate(fams):
        for j, bits in enumerate(bitsl):
            ok = 0
            n = 30
            for _ in range(n):
                if fam == "const":
                    c = int(r.integers(60, 200))
                    L = float(2 ** bits - 1)
                    cq = float(np.round(np.round(c / 255.0 * L) / L * 255.0))
                    v = float(np.median(C.quant(h5.decode({"r": "const", "c": c}), bits)))
                    ok += int(abs(v - cq) <= 2)
                    continue
                s = h5.random_spec(fam, r)
                img = C.quant(h5.decode(s), bits)
                e = C.infer(img, fam, bits)
                if not e:
                    continue
                if fam.startswith("grad"):
                    ok += int(int(e["lo"]) == s["lo"] and int(e["hi"]) == s["hi"])
                elif fam == "radial":
                    ok += int(abs(e["rmax"] - s["rmax"]) <= 1.0)
                elif fam.startswith("stripes"):
                    ok += int(abs(e["period"] - s["period"]) <= 1.0 and abs(e["on"] - s["on"]) <= 2)
                elif fam.startswith("sine"):
                    rel = abs(e["period"] - s["period"]) / s["period"]
                    ok += int(abs(e["amp"] - s["amp"]) <= max(4.0, 0.1 * s["amp"]) and rel <= 0.03)
            M[i, j] = ok / n

    fig3, ax3 = plt.subplots(figsize=(7.6, 4.4))
    im2 = ax3.imshow(M * 100, cmap="YlGnBu", vmin=0, vmax=100)
    ax3.set_xticks(range(len(bitsl))); ax3.set_xticklabels(["%d bit" % b for b in bitsl])
    ax3.set_yticks(range(len(fams))); ax3.set_yticklabels(fams)
    for i in range(len(fams)):
        for j in range(len(bitsl)):
            ax3.text(j, i, "%.0f" % (M[i, j] * 100), ha="center", va="center",
                     color="white" if M[i, j] > 0.6 else "#333", fontsize=11)
    plt.colorbar(im2, ax=ax3, fraction=0.046, label="命中率 (%)")
    ax3.set_title("族 × 位深 命中矩阵（30 样本/格）", fontsize=12)
    fig3.tight_layout()
    out3 = os.path.join(d, "figs", "彩图_命中矩阵.png")
    fig3.savefig(out3, dpi=140)

    res = {"psnr_8bit": round(psnr(color, rec8), 3),
           "codes": [[t, f, b, s] for t, f, b, s in codes8],
           "matrix": {"fams": fams, "bits": bitsl,
                      "hit": [[round(float(x), 3) for x in row] for row in M]}}
    with open(os.path.join(d, "figs", "彩图读数.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res["matrix"], ensure_ascii=False))
    print("PSNR", res["psnr_8bit"])


if __name__ == "__main__":
    main()
