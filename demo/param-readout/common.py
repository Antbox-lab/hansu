# -*- coding: utf-8 -*-
"""公共装置：把 h5_local 的估计器接到合成图上（不依赖原工程的 fastlane 链路）。

口径与 h5_local 一致：N=256，图像 uint8，radial bin 用 round(欧氏距离)，n=256。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import h5_local as h5  # noqa: E402

N = 256
yy, xx = np.mgrid[0:N, 0:N]
D = np.sqrt((xx - 128.0) ** 2 + (yy - 128.0) ** 2)
DIDX = np.round(D).astype(np.int64)
NB = int(DIDX.max()) + 1
CNT = np.bincount(DIDX.ravel(), minlength=N).astype(np.float64)


class Det:
    """最小 det 替身：只提供估计器读的字段。"""

    def __init__(self, img):
        self.n = N
        self.xs = np.arange(N, dtype=np.float64)
        self.xvar = float(self.xs.var())
        self.didx = DIDX.ravel()
        self.mid = float(int(img.max()) + int(img.min())) / 2.0
        self.stats = {
            "cs": img.astype(np.float64).sum(axis=0),
            "rs": img.astype(np.float64).sum(axis=1),
            "reb": np.bincount(DIDX.ravel(), weights=img.astype(np.float64).ravel(), minlength=N),
        }


def quant(img, bits):
    """按位深量化到 L+1 级。注意先 round 再转 uint8——直接 astype 是截断，
    对 6bit(63 级)、3bit(7 级) 这种步长非整数的档会整体压低并扭曲格栅。"""
    L = float(2 ** bits - 1)
    v = np.round(np.asarray(img, np.float64) / 255.0 * L) / L * 255.0
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def infer(img, br, bits=None):
    """走 h5_local 的辛档估计器；不回落原生 est（原生链路不在本仓）。

    bits 给了就把 CURRENT_STEP 设成该档的步长（grad 反解要用它定量化格）。
    """
    det = Det(img)
    h5.set_step(None if bits is None else h5.step_from_bits(bits))
    try:
        out = h5.est_dispatch(det, br, det.stats, None)
    except Exception:
        out = None
    finally:
        h5.set_step(None)
    return out


def make_spec(fam, seed=7):
    r = np.random.default_rng(seed)
    return h5.random_spec(fam, r)


# 六族代表（固定，便于复现）
DEMO = [
    ("const", {"r": "const", "c": 128}),
    ("grad-x", {"r": "grad", "axis": "x", "lo": 24, "hi": 232}),
    ("checker", {"r": "checker", "size": 24}),
    ("stripes-x", {"r": "stripes", "axis": "x", "period": 40, "on": 22}),
    ("radial", {"r": "radial", "cx": 128.0, "cy": 128.0, "rmax": 100.0}),
    ("sine-x", {"r": "sine", "axis": "x", "amp": 56.0, "period": 80.0, "phase": 0.8}),
]
