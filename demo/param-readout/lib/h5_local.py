# -*- coding: utf-8 -*-
"""
h5_local · 本目录本地副本（只读引用 38454131455146498/扩展区/萌芽6_H5参数互转可靠性加固.py 的口径）
只复制诊断所需的常量与纯函数：N/Q/SEEDS/K/CAND、random_spec、decode、fam、bucket、bucket_hit、param_err。
不含原文件顶层的 save/写文件逻辑；不反向修改原文件。
口径保持原样：Q=16；BUCKET_FIELDS 等距 round/q*q；phase 映射 0..255 再 round/q。
"""
import json
import numpy as np

N = 256
yy, xx = np.mgrid[0:N, 0:N]
Q = 16
SEEDS = [3, 11, 23]
K = 4
CAND = ["const", "grad-x", "grad-y", "checker", "stripes-x", "stripes-y",
        "radial", "sine-x", "sine-y"]


def random_spec(f, r):
    if f == "const":
        return {"r": "const", "c": int(r.integers(60, 200))}
    if f == "grad-x":
        return {"r": "grad", "axis": "x", "lo": int(r.integers(0, 40)), "hi": int(r.integers(215, 256))}
    if f == "grad-y":
        return {"r": "grad", "axis": "y", "lo": int(r.integers(0, 40)), "hi": int(r.integers(215, 256))}
    if f == "checker":
        return {"r": "checker", "size": int(r.choice([12, 20, 24]))}
    if f == "stripes-x":
        p = int(r.choice([24, 40, 48])); return {"r": "stripes", "axis": "x", "period": p, "on": int(p / 2 + r.integers(-4, 5))}
    if f == "stripes-y":
        p = int(r.choice([24, 40, 48])); return {"r": "stripes", "axis": "y", "period": p, "on": int(p / 2 + r.integers(-4, 5))}
    if f == "radial":
        return {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": float(r.choice([80, 100, 115]))}
    if f == "sine-x":
        return {"r": "sine", "axis": "x", "amp": float(r.choice([40, 56])),
                "period": float(r.choice([48, 80])), "phase": float(r.uniform(0, 2 * np.pi))}
    if f == "sine-y":
        return {"r": "sine", "axis": "y", "amp": float(r.choice([40, 56])),
                "period": float(r.choice([48, 80])), "phase": float(r.uniform(0, 2 * np.pi))}


def decode(spec):
    r = spec["r"]
    if r == "const":
        return np.full((N, N), spec["c"], np.uint8)
    if r == "grad":
        ax = xx if spec["axis"] == "x" else yy
        return (ax * (spec["hi"] - spec["lo"]) / (N - 1) + spec["lo"]).astype(np.uint8)
    if r == "checker":
        return ((((xx // spec["size"]) + (yy // spec["size"])) % 2) * 255).astype(np.uint8)
    if r == "stripes":
        ax = xx if spec["axis"] == "x" else yy
        return np.where((ax % spec["period"]) < spec["on"], 255, 0).astype(np.uint8)
    if r == "radial":
        d = np.sqrt((xx - spec["cx"]) ** 2 + (yy - spec["cy"]) ** 2)
        return np.clip(d * 255 / spec["rmax"], 0, 255).astype(np.uint8)
    if r == "sine":
        ax = xx if spec["axis"] == "x" else yy
        return np.clip(128 + spec["amp"] * np.sin(2 * np.pi * ax / spec["period"] + spec["phase"]),
                       0, 255).astype(np.uint8)
    raise ValueError(r)


def fam(spec):
    axis = spec.get("axis")
    return spec["r"] + ("-" + axis if axis in ("x", "y") else "")


BUCKET_FIELDS = {"lo", "hi", "cx", "cy", "rmax", "amp", "period"}


# ---- 桶口径（2026-11-28 起：乙-A 为正式口径，知批；甲保留供对照）----
# 乙-A：amp/period 改为对真值原型集最近邻归类（原型 amp{40,56}、period{48,80}，界放两原型中点）；
#       phase 仍走现行 16 桶。依据 W14（15→22/24）与 W15（全表 96→103、族命中 108/108 不掉、假阳性 0）。
AMP_PROTO = (40.0, 56.0)
PER_PROTO = (48.0, 80.0)


def _nn(v, proto):
    return min(proto, key=lambda p: abs(p - v))


def bucket_jia(spec, q=Q):
    """甲 · 现行等距 Q=16 口径（保留作对照）。"""
    out = dict(spec)
    for f in BUCKET_FIELDS:
        if f in out:
            out[f] = round(out[f] / q) * q
    if "phase" in out:
        ph = (out["phase"] % (2 * np.pi)) / (2 * np.pi) * 255
        out["phase"] = round(ph / q) * q
    return out


def bucket(spec, q=Q):
    """乙-A · 正式口径：amp/period 原型最近邻，其余同甲。"""
    out = dict(spec)
    for f in BUCKET_FIELDS:
        if f in out:
            out[f] = round(out[f] / q) * q
    if spec.get("r") == "sine":
        out["amp"] = _nn(spec["amp"], AMP_PROTO)
        out["period"] = _nn(spec["period"], PER_PROTO)
    if "phase" in out:
        ph = (out["phase"] % (2 * np.pi)) / (2 * np.pi) * 255
        out["phase"] = round(ph / q) * q
    return out


# ---------------------------------------------------------------------------
# 戊 · 候选口径（2026-11-28 知批准戊-1 落地；戊-2 的 phase 豁免另批未落）
#   grad 的 lo/hi：真值直接取整，估计补 +0.5 后取整。
#   依据：decode 的 astype(uint8) 向下截断，整幅偏 -0.5，拟合截距跟着偏 -0.5
#   （W20 腿A 实测 -0.4688~-0.4961）；补回这半格 = 宣布 lo/hi 支撑集为整数。
#   绑定：本补偿显式依赖「生成端 = h5_local.decode 的 astype 截断」。
#         若生成端改为 np.round 或其它量化实现，必须重审此 +0.5。
#   其余字段：沿用乙-A（sine amp/period 原型最近邻、其余 Q=16、phase 16 桶）。
# ---------------------------------------------------------------------------
#   2026-11-28 第二批：戊-2 落地（phase 豁免出桶命中、只记连续环状误差）
#   2026-12-03 第三批：己 切口径（知批准）。radial rmax 收 Q=4 + 估计补 +2。
#               戊-2 保留作对照，不再作默认。
#   2026-12-03 第四批：庚 切口径（知批准）。const/checker/stripes 补桶，三档严格度拉平。
#   2026-12-03 第五批：辛 切口径（知批准，W40/W41 支持）。radial 换亚像素估计器、
#               桶宽收 Q=2、估计补 +0.5。庚 保留作对照，不再作默认。
DEFAULT_BUCKET = "辛"


def bucket_e(spec, is_est=False, drop_phase=False):
    """戊档。is_est=True 表示估计值（补 +0.5）。

    W60 起：精确反解（grad 整数反解）给出的 lo/hi 本来就是整数，
    不再补半格（补了反而顶上界），由 spec["exact"] 区分。
    """
    out = bucket(spec)
    if spec.get("r") == "grad":
        off = 0.0 if spec.get("exact") else (0.5 if is_est else 0.0)
        out["lo"] = int(round(float(spec["lo"]) + off))
        out["hi"] = int(round(float(spec["hi"]) + off))
    out.pop("exact", None)
    out.pop("unambig", None)
    if drop_phase:
        out.pop("phase", None)
    return out


CURRENT_STEP = None


def set_step(step):
    """批处理层在 recognize 之前调用：把该批推得的量化步长挂上。

    设为 None 则回到纯辛档（幅值型按最坏位深定价）。
    """
    global CURRENT_STEP
    CURRENT_STEP = step


def bucket_default(spec, is_est=False, step=None):
    """当前默认口径分派。

    step 给定（或已 set_step）→ 走批级自适应（bucket_auto）；
    否则 → 辛档；再否则按档位回退。
    """
    s = step if step is not None else CURRENT_STEP
    # W66：没有批推步长时，估计值若自带位深（sine），就用它定 Q。
    if s is None and spec.get("bits"):
        s = step_from_bits(int(spec["bits"]))
    if s is not None:
        out = bucket_auto(spec, is_est, s)
    elif DEFAULT_BUCKET == "辛":
        out = bucket_xin(spec, is_est, drop_phase=True)
    elif DEFAULT_BUCKET == "庚":
        out = bucket_g(spec, is_est, drop_phase=True)
    elif DEFAULT_BUCKET == "己":
        out = bucket_f(spec, is_est, drop_phase=True)
    elif DEFAULT_BUCKET == "戊2":
        out = bucket_e(spec, is_est, drop_phase=True)
    elif DEFAULT_BUCKET == "戊1":
        out = bucket_e(spec, is_est)
    else:
        out = bucket(spec)
    out.pop("bits", None)      # 位深只用于定 Q，不进桶指纹
    return out


def bucket_hit_e(truth, hat):
    """真值/估计不对称比较：真值不补、估计补。"""
    return json.dumps(bucket_default(truth, False), sort_keys=True) == json.dumps(bucket_default(hat, True), sort_keys=True)


# ---------------------------------------------------------------------------
# 己 · 候选口径（2026-12-03，W27/W27b 读数支持，默认未切）
#   戊-2 之上：radial 的 rmax 桶宽收 16→4，估计补 +2 后取整（真值不补）。
#   依据：W27 收 Q=4 后 radial 7/12，丢失 5 张全是估计偏 −1~−2（115→113、100→98）；
#         W27b 补 +2 后 radial 12/12、总 108/108（三次）。
#   与戊-1 对 grad 的 +0.5 同构：都是「先测仪器偏移 δ，再定 Q ≤ 2δ」。
#   绑定：+2 依赖 radial 估计器的半径量化 + 边缘像素判据；
#         若 decode 的 radial 判据或回归半径换实现，必须重测 δ 再定补偿。
# ---------------------------------------------------------------------------
ROUND_F_BUCKET = "己"


def bucket_f(spec, is_est=False, drop_phase=True):
    """己档：戊-2 + radial 收 Q=4 + 估计补 +2。"""
    out = bucket_e(spec, is_est, drop_phase=drop_phase)
    if spec.get("r") == "radial":
        off = 2.0 if is_est else 0.0
        out["rmax"] = round((float(spec["rmax"]) + off) / 4) * 4
    return out


# ---------------------------------------------------------------------------
# 庚 · 候选口径（2026-12-03，W32/W33 读数支持，默认未切）
#   己 之上，把三族零容差补成桶（它们原先不在 BUCKET_FIELDS 里，容差 0）：
#     const 的 c      → Q=64（4×4bit 量化步长≈17，实测 Q=64 才 12/12）
#     checker 的 size → Q=16（位置型，位深不伤，8/16/32 实测全同）
#     stripes 的 on   → Q=8 （位置型，同上）
#   依据：W32 27 组合全 8bit 108、互串 0；W33 证补偏不随位深放大（位置型 δ 不随位深变）。
#   grad 仍 Q=1（W31 证放宽反伤；Q=1 是这套语料的分辨力下限）。
#   绑定：c 的 Q=64 依赖 4bit 步长；若语料位深下限改到 5bit 以上，Q=64 可回收。
# ---------------------------------------------------------------------------
ROUND_G_BUCKET = "庚"


def bucket_g(spec, is_est=False, drop_phase=True):
    """庚档：己 + const/checker/stripes 补桶。"""
    out = bucket_f(spec, is_est, drop_phase=drop_phase)
    if spec.get("r") == "const":
        out["c"] = round(float(spec["c"]) / 64) * 64
    if spec.get("r") == "checker":
        out["size"] = round(float(spec["size"]) / 16) * 16
    if spec.get("r") == "stripes":
        out["on"] = round(float(spec["on"]) / 8) * 8
    return out


# ---------------------------------------------------------------------------
# 辛 · 当前默认口径（2026-12-03 第五批，知批准；W40/W41 读数支持）
#   庚 之上只改 radial 一族，三件事一起换：
#     1) 估计器：径向剖面 0.5 穿越 + 线性插值，rmax = 2×穿越半径
#        （几何依据：decode 是 round(d·W/rmax)，全幅 0.5 落在 d = rmax/2）
#        δ 由 −2 压到 −0.49；
#     2) 桶宽：Q=4 → Q=2，分辨力 0.50 → 1.00；
#     3) 补偿：+2 → +0.5（−0.49 + 0.5 = +0.01，坐在桶界中间）。
#   读数（W41）：原 12 张 12/12、密集 18 张 18/18、分辨力 1.00、586 图/s。
#   绑定：+0.5 绑定在亚像素估计器上，不是绑定在旧径向回归上。
#         若估计器换回回归或换实现，必须重测 δ 再定补偿（旧 +2 不可沿用）。
#   对照：庚 仍完整保留，可随时切回复核。
# ---------------------------------------------------------------------------
ROUND_X_BUCKET = "辛"


def bucket_xin(spec, is_est=False, drop_phase=True):
    """辛档：庚 + radial 亚像素/Q=2/补 +0.5；checker/stripes 收到 Q=1；const 按步长 Q=17。"""
    out = bucket_g(spec, is_est, drop_phase=drop_phase)
    if spec.get("r") == "radial":
        # W84：Q 从 2 收到 1。Q=2 时真值 61/2=30.5 走银行家舍入到 30、
        #      估计 61.02/2=30.51 到 31，两侧判据自相矛盾 → 整数域一半值必错
        #      （W81 的 61/81 就是这么来的；语料 {80,100,115} 恰好踩不到）。
        #      Q=1 + 0.5 补偿后：估计 round(v+0.02)=v、真值 round(v)=v，81/81。
        off = 0.5 if is_est else 0.0
        out["rmax"] = round(float(spec["rmax"]) + off)
    if spec.get("r") == "checker":
        # W46：Q=1 全中，密集 13/13 组，4bit 不伤。Q=16 是纯借宽。
        out["size"] = round(float(spec["size"]))
    if spec.get("r") == "stripes":
        # W46：Q=1 全中，密集 21/21 组，4bit 不伤。Q=8 是纯借宽。
        out["on"] = round(float(spec["on"]))
    if spec.get("r") == "const":
        # W45：Q=17 = 4bit 步长，8/6/4bit 三档全 12/12；Q=64 是 4× 白扔。
        out["c"] = round(float(spec["c"]) / 17) * 17
    # sine：W48 曾试 Q=1，8bit 全中但 6bit→105、4bit→81（W49 已证 sine 的宽是位深保险，
    #       不是白扔），故不落。W49 量出 Q=8 是唯一 8/6/4bit 三档全中的桶宽（4bit amp err 2.47）。
    if spec.get("r") == "sine":
        out["amp"] = round(float(spec["amp"]) / 8) * 8
        out["period"] = round(float(spec["period"]) / 8) * 8
    out.pop("bits", None)
    return out


def est_radial_sub(det, br, S):
    """辛档正式径向估计器（亚像素剖面）。

    入参：
      det —— Fast5 实例，需提供 .didx（0~181 的径向 bin 索引）与 .n；
      S   —— Fast5.stats 返回的字典，需含 "reb"（按 bin 累加的径向剖面）；
      br  —— 族名，本估计器只在 "radial" 上调用。
    返回：{r, cx, cy, rmax}；失败返回 None，由调用侧回落到原回归。
    """
    import numpy as _np
    c = _np.bincount(det.didx, minlength=det.n).astype(_np.float64)
    prof = S["reb"] / _np.maximum(c, 1)
    # W104（2026-12-27，V21d 三条验收）：标尺固定容器的 0..255，不再读剖面极值。
    #   radial 的灰度天生按 d·255/rmax 铺满 0..255（decode 就是这条线），0/255 是理论标尺；
    #   prof.min()/max() 是被噪声改写的极值 —— 外侧 bin 每格只几十像素，加噪后亮/暗平台各自漂，
    #   穿越点跟着漂，这就是 12.51 记的「0.67→5.20」。
    #   验收：8bit 干净 24 张上原器 lo/hi 恒 0/255 → 本改动在 8bit 是恒等变换，108 命中不可能变；
    #   稠密 rmax 60..180 干净 8bit 两器同分（绝对均 0.43、最大 0.73）；
    #   2bit 时序 t=8 绝对均 1.97→0.64（σ=0.5 级）、3.97→0.91（σ=1.0 级），t 轴上不再抬头。
    lo, hi = 0.0, 255.0
    if float(prof.max()) < 1.0:             # 整幅没信号（不是“剖面太平”，是没有剖面）
        return None
    nrm = (prof - lo) / (hi - lo)
    idx = _np.where((nrm[:-1] <= 0.5) & (nrm[1:] > 0.5))[0]
    if len(idx) == 0:                       # 没有上穿 0.5 的边缘
        return None
    i = int(idx[0])
    den = nrm[i + 1] - nrm[i]
    t = 0.0 if den <= 1e-12 else float(_np.clip((0.5 - nrm[i]) / den, 0, 1))
    return {"r": "radial", "cx": det.n / 2.0, "cy": det.n / 2.0,
            "rmax": float(2.0 * (i + t))}


# --- sine / stripes 估计器（W35 起沿用的升级版，正式收进口径层） -------------
_XS = np.arange(N, dtype=np.float64)


def _fit_coef(proj, period):
    t = 2 * np.pi * _XS / period
    M = np.c_[np.ones(N), np.cos(t), np.sin(t)]
    c0, a, b = np.linalg.lstsq(M, proj, rcond=None)[0]
    return {"amp": float(np.hypot(a, b)), "period": float(period),
            "phase": float(np.arctan2(a, b))}


def _p_fft4(proj):
    pad = 4 * N
    f = np.abs(np.fft.rfft(proj - proj.mean(), n=pad)); f[0] = 0
    b = int(np.argmax(f[1:]) + 1)
    if 1 <= b < len(f) - 1:
        y0, y1, y2 = np.log(f[b-1]+1e-12), np.log(f[b]+1e-12), np.log(f[b+1]+1e-12)
        den = y0 - 2*y1 + y2
        off = 0.0 if den >= 0 else float(np.clip(0.5*(y0-y2)/den, -1, 1))
        bc = b + off
    else:
        bc = float(b)
    return float(np.clip(pad/bc, 4, N/2))


def est_sine_sub(det, br, S):
    axis = "x" if br == "sine-x" else "y"
    proj = (S["cs"] if axis == "x" else S["rs"]) / N
    out = _fit_coef(proj, _p_fft4(proj))
    out["r"] = "sine"; out["axis"] = axis
    # W66：sine 自读位深（W62 已证 8/6bit 逐族全对，4bit 平凡）。
    # 有了它，Q 不必再等批推步长；8bit 能收到 Q=1，密集 amp 分辨力 1.00。
    out["bits"] = int(read_bits_profile(proj))
    return out


def est_stripes_sub(det, br, S):
    axis = "x" if br == "stripes-x" else "y"
    proj = (S["cs"] if axis == "x" else S["rs"]) / N
    bn = (proj > det.mid).astype(int)
    e = np.where(np.diff(bn) != 0)[0]
    if len(e) < 3:
        return None
    d = np.diff(e).astype(np.float64)
    period = float(np.clip(np.median(d[:-1]+d[1:]), 4, N//2))
    starts_high = bool(proj[e[0]] > det.mid)
    if starts_high:
        seg_on, seg_off = d[1::2], d[0::2]
    else:
        seg_on, seg_off = d[0::2], d[1::2]
    duty = float(np.mean(seg_on)/(np.mean(seg_on)+np.mean(seg_off))) if len(seg_off) else 0.5
    return {"r": "stripes", "axis": axis, "period": period,
            "on": int(max(1, round(duty*period)))}


def bits_from_step(step):
    """批推步长 → 位深（用于重建量化格）。2bit 步长 85，此前会被误判成 4bit（W68 补）。"""
    return 8 if step < 2 else (6 if step < 10 else (4 if step < 27 else (3 if step < 60 else 2)))


def step_from_bits(bits):
    """位深 → 桶宽用的步长（W66：8/6/4 三档实测 1 / 4.047 / 17，桶宽取整档）。"""
    if bits >= 8: return 1.0
    if bits >= 6: return 4.0
    if bits >= 4: return 17.0
    if bits >= 3: return 36.0      # 3bit 步长 255/7=36.43（W69 补，缺这档会把 3bit 误当 2bit）
    if bits >= 2: return 85.0
    return 255.0


def read_bits_profile(v):
    """本帧能容纳的**最粗**格栅（W62）。

    可读 ⟺ 值域扫过足够多格点：grad/radial/sine 三档全读对；
    const（整幅一值）、checker/stripes（只有 0 与 255）撑不开格栅，读不出。
    所以「位深不可单帧观测」只对后者成立（W50 的 const 是特例）。
    """
    u = np.unique(np.asarray(v, dtype=np.float64))
    for bits in (4, 6, 8):
        L = float(2 ** bits - 1)
        recon = np.round(np.round(u / 255.0 * L) / L * 255.0)
        if np.all(np.abs(recon - u) < 0.5):
            return bits
    return 8


def est_grad_exact(det, br, S, step, win=2):
    """grad 的精确反解（W60）。

    为什么需要它：`decode` 用 `.astype(np.uint8)`，是**截断**不是四舍五入，
    所以每个估计器看到的都是 floor(y)，均值天然低 0.5 —— 这就是全族那个
    −0.48 偏置的根源，也是 +0.5 一直在补的东西。补常数能治 8/6bit，
    4bit 治不动，因为 4bit 的格太粗，补偿怎么调都只是换掉哪几张。

    换个问法：lo、hi 是整数，线是 floor(lo + (hi−lo)·x/(n−1))，再按位深量化。
    于是**能逐像素重放对上的整数对是有限集**，且实测唯一（三档均 0 多解）。
    这不是估计，是反解；用到的是「可数」这个一直没被用上的结构。

    返回 None 表示种子不可靠，交回原生 est。
    """
    n = det.n
    ax = "x" if br == "grad-x" else "y"
    v = (S["cs"] if ax == "x" else S["rs"]) / n
    # 预筛：grad 的投影必单调不减（decode 是 floor 的线性上升）。
    # recognize 会对九个族候选逐一跑估计器，这一行把非 grad 的候选挡在门外。
    if np.any(np.diff(v) < -1e-9):
        return None
    # 再加一条：grad 的投影必须撑开足够的值域（垂轴 / const 的投影是常数）
    if float(v.max()) - float(v.min()) < 20.0:
        return None
    xs = det.xs
    a = float(np.mean(xs * v) - xs.mean() * v.mean()) / det.xvar
    b = float(v.mean() - a * xs.mean())
    seed_lo, seed_hi = b + 0.5, a * (n - 1) + b + 0.5
    Lc = float(2 ** (bits_from_step(step) if step is not None else read_bits_profile(v)) - 1)
    grid = np.arange(n, dtype=np.float64)
    c0, c1 = int(round(seed_lo)), int(round(seed_hi))
    # 快路：种子那一对常直接命中，先单试一次（典型只花一次重放）
    m0 = np.floor(grid * (c1 - c0) / (n - 1) + c0)
    q0 = np.round(np.round(m0 / 255.0 * Lc) / Lc * 255.0)
    if np.array_equal(q0, v) and 0 <= c0 <= 255 and 0 <= c1 <= 255 and c1 > c0:
        return {"r": "grad", "axis": ax, "lo": float(c0), "hi": float(c1),
                "exact": True, "unambig": None}
    # 次快路：±1 的八个邻居逐对单试（种子偏差实测在 ±1 内）
    for dl in (-1, 0, 1):
        for dh in (-1, 0, 1):
            if dl == 0 and dh == 0:
                continue
            l2, h2 = c0 + dl, c1 + dh
            if not (0 <= l2 <= 255 and 0 <= h2 <= 255) or h2 <= l2:
                continue
            m2 = np.floor(grid * (h2 - l2) / (n - 1) + l2)
            q2 = np.round(np.round(m2 / 255.0 * Lc) / Lc * 255.0)
            if np.array_equal(q2, v):
                return {"r": "grad", "axis": ax, "lo": float(l2), "hi": float(h2),
                        "exact": True, "unambig": None}
    los = np.arange(c0 - win, c0 + win + 1, dtype=np.float64)      # (W,)
    his = np.arange(c1 - win, c1 + win + 1, dtype=np.float64)      # (W,)
    M = np.floor(his[None, :, None] * 0 + (grid[None, None, :] * (his[:, None, None] - los[None, :, None])
                                           / (n - 1) + los[None, :, None]))     # (W_h, W_l, n)
    Q = np.round(np.round(M / 255.0 * Lc) / Lc * 255.0)
    ok = np.all(Q == v[None, None, :], axis=2)                     # (W_h, W_l)
    ii, jj = np.nonzero(ok)
    found = [(int(los[j]), int(his[i])) for i, j in zip(ii, jj)
             if 0 <= los[j] <= 255 and 0 <= his[i] <= 255 and his[i] > los[j]]
    if not found:
        return None
    if len(found) > 1:   # 多解时取离种子最近者（实测未触发）
        found.sort(key=lambda c: abs(c[0] - seed_lo) + abs(c[1] - seed_hi))
    lo_i, hi_i = found[0]
    return {"r": "grad", "axis": ax, "lo": float(lo_i), "hi": float(hi_i),
            "exact": True, "unambig": len(found) == 1}


def est_dispatch(det, br, S, orig):
    """辛档估计器总入口。返回估计字典；返回 None 表示交回原生 est。"""
    if br in ("grad-x", "grad-y"):
        # W62 起自足：CURRENT_STEP 为空时，grad 自己从阶梯读出位深
        # W70：窗口宽度随位深放大 —— 种子误差 ~ 半格，粗位深下半格就是几十。
        #      8/6/4bit 仍是 ±2（原样），3bit ±8，2bit ±24。
        w = 2
        if CURRENT_STEP is not None:
            bb = bits_from_step(CURRENT_STEP)
            w = 2 if bb >= 4 else (8 if bb == 3 else 24)
        out = est_grad_exact(det, br, S, CURRENT_STEP, win=w)
        if out is not None:
            return out
        return None
    if br == "radial":
        out = est_radial_sub(det, br, S)
        return out if out is not None else None
    if br in ("stripes-x", "stripes-y"):
        return est_stripes_sub(det, br, S)
    if br in ("sine-x", "sine-y"):
        return est_sine_sub(det, br, S)
    return None


def infer_step_hist(gs, cap=32):
    """一批图的灰度并集，相邻差的中位数 = 该批的量化步长。
    cap：只用前 cap 张（W51 实测 6bit 需 32 张、4bit 两张即够，8bit 任意）。

    单帧读不出位深（6bit 步长 255/63=4.047 非整数、const 整幅一个值），
    但一批图的并集能把各自的偏移消掉，露出共同格栅（W51 实测 1 / 4 / 17）。
    用直方图累加而非 np.unique，代价近似为零。
    """
    h = np.zeros(256, dtype=np.int64)
    for g in gs[:cap]:
        h += np.bincount(np.asarray(g).ravel(), minlength=256)
    u = np.where(h > 0)[0]
    d = np.diff(u); d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0


# W71/W72：const 的桶宽表 —— 离线全 Q 穷举出来的「最小全过 Q」。
#   8bit 1（140/141 桶）· 4bit 17（9）· 2bit/1bit 85（2）· 6bit 69（3）· 3bit 85（2）。
#   规律：位深能整除 255（L=1/15/255）时 Q=步长恰好对齐，分辨力保住；
#         L=63/7 不能整除，嵌套取整错位，只能用很粗的 Q 全吞掉。
#   原来 6bit 用 Q=8：12 张样本侥幸全中，141 张密集暴 13 张（W72 实证）。
CONST_Q = {8: 1, 6: 69, 4: 17, 3: 85, 2: 85, 1: 85}

# W78：sine 的 amp/period 桶宽表 —— 按「24 张 sine 全中且保住最多档」定。
#   8bit 1（密集 17/17 要靠它）· 6bit 4 · 4bit 36 · 3bit 36 · 2bit 170。
#   2bit 必须 170：A=40 与 A=56 的图逐像素相同（W77），估出来都是 54，
#   Q=85 的格界 42.5 恰好把 40 与 54 分开，于是真值 40 全崩；170 才同格。
SINE_Q = {8: 1, 6: 4, 4: 36, 3: 36, 2: 170, 1: 170}


def q_from_step(step):
    """幅值型参数该用的桶宽（W52 三档实测）。"""
    s = round(float(step))
    if s < 2:
        return 1      # 8bit：无量化误差，满分辨力
    if s < 10:
        return 8      # 6bit：误差 2，Q=4 会撞半格
    if s < 43:
        return 17     # 4bit：误差 8，且 17 是步长本身
    return 85         # 2bit：步长 85、误差可达 42，桶宽只能跟着步长走


def bucket_auto(spec, is_est, step):
    """批级自适应判据：辛档 + 幅值型两族按批推得的步长定 Q。

    sine 不再写 max(q,8)：W55 证 4bit 拿到 q=17 本就不需要 8 那个保底，
    8bit 拿到 q=1 后密集 17/17（分辨力 1.00），三档位深均不崩。
    """
    out = bucket_xin(spec, is_est)
    q = q_from_step(step)
    if spec.get("r") == "const":
        qb = CONST_Q.get(bits_from_step(step), q)   # W72：const 查表，不跟通用步长
        out["c"] = round(float(spec["c"]) / qb) * qb
    if spec.get("r") == "sine":
        qs = SINE_Q.get(bits_from_step(step), q)   # W78：amp 查表
        # W79：period 的信息预算与 amp 不同 —— amp 在 2bit 全丢（Q=170），
        #      period 一直是 24/24 判对（误差 <0.4），不必陪 amp 一起粗。
        # W87/W88：语料 {48,80} 上 bits≥3 时 Q=1 全过，但 W88 稠密 40..90 一量，
        #      3bit 只有 23/51 —— period 的估计精度在 3bit 撑不住 Q=1（语料两个值恰好都对）。
        #      故只有 bits≥4 用 Q=1（8/6/4bit 稠密均 36/51、51 桶），3bit 及以下维持 Q=4。
        qp = 1 if bits_from_step(step) >= 4 else 4
        out["amp"] = round(float(spec["amp"]) / qs) * qs
        out["period"] = round(float(spec["period"]) / qp) * qp
    # W98（2026-12-06）：grad 的桶宽随步长走，与 const 同一条理。
    #   旧口径把 grad 写成 Q=1（「位深免疫」），但那是「桶的个数」不变，
    #   不是「能分开的级数」不变 —— 2bit 下 lo∈[0,40) 只压得出 1 个桶，
    #   拿 Q=1 去判等于要求不存在的分辨力，那 2 张错是必然。
    #   Q=步长后：五档全量 24/24（W97/W98），2bit 不再有那 2 张。
    if spec.get("r") == "grad":
        qg = max(1, int(round(float(step))))
        lo = float(spec["lo"]) + (0.0 if spec.get("exact") else (0.5 if is_est else 0.0))
        hi = float(spec["hi"]) + (0.0 if spec.get("exact") else (0.5 if is_est else 0.0))
        out["lo"] = int(round(lo / qg)) * qg
        out["hi"] = int(round(hi / qg)) * qg
    return out


def bucket_hit(a, b):
    return json.dumps(bucket(a), sort_keys=True) == json.dumps(bucket(b), sort_keys=True)


def param_err(truth, hat):
    """全 9 族连续误差（相对量纲，0~1）。桶判据饱和后，用它量桶外的真实精度。"""
    r = truth["r"]
    sub = {}
    if r == "sine":
        dph = abs(hat["phase"] - truth["phase"])
        dph = min(dph, 2 * np.pi - dph)
        sub["period"] = abs(hat["period"] - truth["period"]) / max(truth["period"], 1e-9)
        sub["amp"] = abs(hat["amp"] - truth["amp"]) / max(truth["amp"], 1e-9)
        sub["phase"] = dph / (2 * np.pi)
    elif r == "grad":
        sub["lo"] = abs(hat["lo"] - truth["lo"]) / N
        sub["hi"] = abs(hat["hi"] - truth["hi"]) / N
    elif r == "checker":
        sub["size"] = abs(hat["size"] - truth["size"]) / max(truth["size"], 1e-9)
    elif r == "stripes":
        sub["period"] = abs(hat["period"] - truth["period"]) / max(truth["period"], 1e-9)
        sub["on"] = abs(hat["on"] - truth["on"]) / max(truth["period"], 1e-9)
    elif r == "radial":
        sub["rmax"] = abs(hat["rmax"] - truth["rmax"]) / max(truth["rmax"], 1e-9)
    else:
        sub["const"] = 0.0
    return (max(sub.values()) if sub else 0.0), sub
