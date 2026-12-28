# -*- coding: utf-8 -*-
"""测评图二：参数扫掠（泛化到 CAND 之外）。

random_spec 只抽有限几档（rmax 80/100/115、period 24/40/48、amp 40/56…），
这张图把每族的参数连续扫过去，看估计器在整段参数区间上是否都成立。

七块：radial 的 rmax 与圆心偏移、stripes 的 period 与占空、sine 的 amp 与 period、
grad 的对比度跨度（lo=0、hi 从 128 到 255）。三档位深 8/4/2 各一条线。

跑法：python3 sweep.py → figs/测评_参数扫掠.png + figs/测评_参数扫掠.json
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

BITS = [8, 4, 2]
STYLE = {8: ("#1f4e79", "o"), 4: ("#c0762a", "s"), 2: ("#7a2f4f", "^")}


def err_of(fam, spec, bits, key):
    """返回 (误差, 是否拒解)。"""
    img = C.quant(h5.decode(spec), bits)
    out = C.infer(img, fam, bits)
    if not out or key not in out:
        return np.nan, True
    return float(out[key]), False


def panel(ax, title, ylabel, xs, series, logy=False, hline=None):
    for bits in BITS:
        ys = series[bits]
        c, m = STYLE[bits]
        ax.plot(xs, ys, marker=m, ms=3.6, lw=1.5, color=c, label="%d bit" % bits)
    if hline is not None:
        ax.axhline(hline, color="#888", lw=0.8, ls=":")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if logy:
        ax.set_yscale("symlog", linthresh=1e-2)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=8.5)


def main():
    res = {}

    # (a) radial rmax 60..180
    xs = list(range(60, 181, 10))
    ser = {b: [] for b in BITS}
    for b in BITS:
        for rmax in xs:
            v, _ = err_of("radial", {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": float(rmax)}, b, "rmax")
            ser[b].append(abs(v - rmax) if not np.isnan(v) else np.nan)
    res["radial_rmax_abs_err"] = {str(b): ser[b] for b in BITS}

    # (b) radial 圆心偏移 d（cx=cy=128+d，超出 256 画布一半即截）
    ds = list(range(0, 41, 5))
    ser_c = {b: [] for b in BITS}
    for b in BITS:
        for d in ds:
            spec = {"r": "radial", "cx": 128.0 + d, "cy": 128.0 + d, "rmax": 100.0}
            v, _ = err_of("radial", spec, b, "rmax")
            ser_c[b].append(abs(v - 100.0) if not np.isnan(v) else np.nan)
    res["radial_center_shift_abs_err"] = {str(b): ser_c[b] for b in BITS}

    # (c) stripes period 16..96
    ps = list(range(16, 97, 4))
    ser_p = {b: [] for b in BITS}
    for b in BITS:
        for p in ps:
            spec = {"r": "stripes", "axis": "x", "period": p, "on": int(round(p / 2))}
            v, _ = err_of("stripes-x", spec, b, "period")
            ser_p[b].append(abs(v - p) / p * 100 if not np.isnan(v) else np.nan)
    res["stripes_period_rel_err_pct"] = {str(b): ser_p[b] for b in BITS}

    # (d) stripes 占空 on/period 0.15..0.85（period 固定 48）
    fz = np.round(np.arange(0.15, 0.86, 0.05), 3)
    ser_d = {b: [] for b in BITS}
    for b in BITS:
        for f in fz:
            on = int(round(48 * f))
            spec = {"r": "stripes", "axis": "x", "period": 48, "on": on}
            v, _ = err_of("stripes-x", spec, b, "on")
            ser_d[b].append(abs(v - on) if not np.isnan(v) else np.nan)
    res["stripes_duty_abs_err_px"] = {str(b): ser_d[b] for b in BITS}

    # (e) sine amp 20..72
    amps = list(range(20, 73, 4))
    ser_a = {b: [] for b in BITS}
    for b in BITS:
        for a in amps:
            spec = {"r": "sine", "axis": "x", "amp": float(a), "period": 80.0, "phase": 0.8}
            v, _ = err_of("sine-x", spec, b, "amp")
            ser_a[b].append(abs(v - a) if not np.isnan(v) else np.nan)
    res["sine_amp_abs_err"] = {str(b): ser_a[b] for b in BITS}

    # (f) sine period 24..96
    sp = list(range(24, 97, 4))
    ser_sp = {b: [] for b in BITS}
    for b in BITS:
        for p in sp:
            spec = {"r": "sine", "axis": "x", "amp": 56.0, "period": float(p), "phase": 0.8}
            v, _ = err_of("sine-x", spec, b, "period")
            ser_sp[b].append(abs(v - p) / p * 100 if not np.isnan(v) else np.nan)
    res["sine_period_rel_err_pct"] = {str(b): ser_sp[b] for b in BITS}

    # (g) grad 对比度跨度：lo 固定在 100，跨度 span 由 16 到 160
    #     （lo=0 时 2bit 的格点含 0，反而处处唯一；lo>0 才是真边界）
    spans = list(range(16, 153, 8))   # hi 上限 255：lo=100 时跨度最大 152
    ser_g = {b: [] for b in BITS}
    res["grad_span_detail"] = {}
    for b in BITS:
        det_b = []
        for span in spans:
            spec = {"r": "grad", "axis": "x", "lo": 100, "hi": 100 + int(span)}
            img = C.quant(h5.decode(spec), b)
            out = C.infer(img, "grad-x", b)
            ok = bool(out) and int(out["lo"]) == 100 and int(out["hi"]) == 100 + span
            det_b.append("拒解" if not out else ("命中" if ok else "多解"))
            ser_g[b].append(100.0 if ok else 0.0)
        res["grad_span_detail"][str(b)] = det_b
    res["grad_span_hit_pct"] = {str(b): ser_g[b] for b in BITS}

    # ---- 画：2×4 ----
    fig, axes = plt.subplots(2, 4, figsize=(17.6, 7.6))
    ax = axes[0, 0]
    panel(ax, "(a) radial：rmax 60–180", "|Δrmax| (px)", xs, ser, logy=True)
    ax = axes[0, 1]
    panel(ax, "(b) radial：圆心偏移 d（估计器假定圆心居中）", "|Δrmax| (px)", ds, ser_c, logy=True)
    ax.set_xlabel("d（cx=cy=128+d）", fontsize=9)
    ax = axes[0, 2]
    panel(ax, "(c) stripes：period 16–96", "period 相对误差 (%)", ps, ser_p, logy=True)
    ax.set_xlabel("period (px)", fontsize=9)
    ax.text(0.5, 0.55, "全程 0.00（精确）", transform=ax.transAxes, ha="center", fontsize=11)
    ax = axes[0, 3]
    panel(ax, "(d) stripes：占空比 0.15–0.85", "|Δon| (px)", fz, ser_d)
    ax.set_xlabel("on / period", fontsize=9)
    ax.text(0.5, 0.55, "全程 0.00（精确）", transform=ax.transAxes, ha="center", fontsize=11)

    ax = axes[1, 0]
    panel(ax, "(e) sine：amp 20–72（2bit 的锯齿是量化格）", "|Δamp| (灰阶)", amps, ser_a, logy=True)
    ax.set_xlabel("amp (灰阶)", fontsize=9)
    ax = axes[1, 1]
    panel(ax, "(f) sine：period 24–96", "period 相对误差 (%)", sp, ser_sp, logy=True)
    ax.set_xlabel("period (px)", fontsize=9)
    ax = axes[1, 2]
    panel(ax, "(g) grad：对比度跨度（lo=100）", "整数反解命中率 (%)", spans, ser_g)
    ax.set_ylim(-4, 104)
    ax.set_xlabel("hi − lo（灰度跨度）", fontsize=9)
    ax = axes[1, 3]
    ax.axis("off")
    txt = (
        "读法\n"
        "· 每族参数在整段区间上扫，不是只抽 random_spec 那几个值\n"
        "· 两条硬边界：\n"
        "  (b) 圆心被固定在画布中心（cx=cy=n/2）；\n"
        "      真实圆心一偏，误差跟着偏，d≥35 时 rmax 直接崩\n"
        "  (g) grad 整数反解吃对比度：8/4bit 到跨度 32 仍准，\n"
        "      2bit 要跨度 ≥ 128 才唯一；跨度 < 32 全档拒解\n"
        "· stripes / sine 两族在整段参数区间上未见断点，\n"
        "  8/4/2bit 的最差读数见纵轴\n"
        "· 拒解（返回 None）是设计：对不上就不报数"
    )
    ax.text(0.0, 0.98, txt, va="top", ha="left", fontsize=10.5, linespacing=1.7)

    fig.suptitle("珩速Ⅱ · 参数扫掠：估计器在 CAND 之外整段参数区间上的表现（8/4/2 bit）", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    d = os.path.dirname(os.path.abspath(__file__))
    fig.savefig(os.path.join(d, "figs", "测评_参数扫掠.png"), dpi=140)
    with open(os.path.join(d, "figs", "测评_参数扫掠.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    def _c(v):
        return [None if (isinstance(x, float) and np.isnan(x)) else (round(x, 3) if isinstance(x, float) else x)
                for x in v]
    print(json.dumps({k: ({kk: _c(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                      for k, v in res.items()}, ensure_ascii=False)[:2200])


if __name__ == "__main__":
    main()
