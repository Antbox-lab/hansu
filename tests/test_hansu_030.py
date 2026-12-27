# -*- coding: utf-8 -*-
"""hansu 0.3.0 自己的测试。

为什么单独一套：0.3.0 删掉了 0.2.0 的 `target_db` / `generations` / `fast`
和 14 维 `vector2` / `features()`，拿 0.2.0 的 test_hansu.py 去打它有 11 项必失败——
那不是它的成绩单。这套只测 0.3.0 真实存在的接口。

跑法：
    cd _pypi030 && python3 -m pytest tests/test_hansu_030.py -q
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from PIL import Image

import hansu
from hansu import codec, idx2d, index, standalone, tilepal, topology


# ---------------- 造图 ----------------

def flat_img(h=64, w=64, colors=((255, 0, 0), (0, 128, 255), (255, 255, 255), (0, 0, 0))):
    """四象限纯色块：一定走 tile，且必须无损。"""
    img = np.zeros((h, w, 3), np.uint8)
    for i, c in enumerate(colors):
        ys = slice(0, h // 2) if i < 2 else slice(h // 2, h)
        xs = slice(0, w // 2) if i % 2 == 0 else slice(w // 2, w)
        img[ys, xs] = c
    return img


def grad_img(h=64, w=64):
    """水平渐变：走 whole 或 banded。"""
    ramp = np.linspace(0, 255, w, dtype=np.uint8)
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = ramp[None, :]
    img[..., 1] = np.linspace(0, 200, h, dtype=np.uint8)[:, None]
    img[..., 2] = 128
    return img


def checker_img(h=64, w=64, step=8):
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy // step) + (xx // step)) % 2
    img = np.zeros((h, w, 3), np.uint8)
    img[m == 0] = (255, 255, 255)
    img[m == 1] = (20, 20, 20)
    return img


def stripes_img(h=64, w=64, step=8):
    """竖条纹：列投影有明确周期，用来验周期检测的正例。"""
    xx = np.arange(w)
    m = (xx // step) % 2                    # 逐列取值，沿 axis=1 赋色
    img = np.zeros((h, w, 3), np.uint8)
    img[:, m == 0] = (250, 250, 250)
    img[:, m == 1] = (10, 10, 10)
    return img


def high_color_img(h=128, w=128, ts=32, per_tile=20, seed=11):
    """全图色数超过 256，但每块只有 per_tile 色 —— 专打 allk>256 的边界。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cols = rng.integers(0, 256, (16, per_tile, 3), dtype=np.uint8)
    for t in range(16):
        ty, tx = divmod(t, 4)
        pick = rng.integers(0, per_tile, (ts, ts))
        img[ty * ts:(ty + 1) * ts, tx * ts:(tx + 1) * ts] = cols[t][pick]
    return img


def noise_img(h=32, w=32, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def rgba_img(h=64, w=64):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3] = flat_img(h, w)
    a[..., 3] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    return a


def psnr(a, b):
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return 99.0 if mse < 1e-9 else float(20 * np.log10(255 / np.sqrt(mse)))


# ---------------- 1. 版本与格式 ----------------

def test_version_and_format_version():
    # 版本号取 0.3.x 系列：格式版本 VER 才是流的兼容性依据，不随包版本变
    assert hansu.__version__.startswith("0.3."), hansu.__version__
    assert codec.VER == 5
    assert codec.MAGIC == b"HS2\x00"


# ---------------- 2. 三条路由各自可逆 ----------------

def test_whole_route_lossless_on_flat():
    img = flat_img()
    data, rec = codec.encode(img)
    assert np.array_equal(rec, img), "色块图 whole 路由必须无损"


def test_whole_route_quality_on_gradient():
    img = grad_img()
    data, rec = codec.encode(img)
    assert psnr(img, rec) > 30.0, "渐变图 whole 路由 psnr 应高于 30"


def test_banded_route_decodes_and_matches_standalone():
    img = grad_img(128, 128)
    data = codec.encode_banded(img, k=4)
    rec_codec = codec.decode_banded(data)
    rec_ref = standalone.decode(data)
    assert np.array_equal(rec_codec, rec_ref), "banded: codec 与 standalone 必须逐像素相等"


def test_tile_route_is_lossless():
    img = flat_img(64, 64)
    got = codec.encode_tiled(img, ts=32)
    assert got is not None, "四色块图应能走 tile"
    data, rec, stats = got
    assert np.array_equal(rec, img), "tile 路由必须无损"
    assert stats["n_tiles"] == 4


def test_tile_route_returns_none_when_unsuitable():
    img = noise_img(32, 32)
    assert codec.encode_tiled(img, ts=8) is None, "噪声图全局色数超限，应拒绝 tile"


def test_tile_rejected_when_global_colors_exceed_256():
    """回归：全图色数 257..65535 时，索引面与组表按 u8 存会回绕，
    必须拒绝 tile，否则 encoder 报 rec==原文、流却解不开。"""
    img = high_color_img()
    n = int(np.unique(tilepal.keys(img)).size)
    assert n > 256, "这张图应当超过 256 色，实际 %d" % n
    assert tilepal.plan(img, 32) is None, "全局色数超 256，plan 必须拒绝"
    assert codec.encode_tiled(img, ts=32) is None, "encode_tiled 必须拒绝"


def test_tile_stream_roundtrips_when_accepted():
    """反向：tile 只要接下了，流就必须解回它自己报的重建图。"""
    for img, ts in ((flat_img(64, 64), 32), (stripes_img(64, 64), 8),
                    (high_color_img(128, 128, ts=32, per_tile=4), 32)):
        got = codec.encode_tiled(img, ts=ts)
        if got is None:
            continue
        data, rec, st = got
        assert np.array_equal(codec.decode(data), rec), \
            "被接受的 tile 流必须自洽（ts=%d, ng=%d）" % (ts, st["ng"])
        assert np.array_equal(standalone.decode(data), rec)


# ---------------- 3. encode_auto 的选择与契约 ----------------

def test_encode_auto_returns_three_tuple():
    out = codec.encode_auto(flat_img())
    assert len(out) == 3
    data, rec, route = out
    assert isinstance(data, (bytes, bytearray))
    assert isinstance(route, str) and route


def test_encode_auto_picks_smallest_of_routes():
    img = flat_img(64, 64)
    whole, _ = codec.encode(img)
    tiled = codec.encode_tiled(img, ts=32)
    data, rec, route = codec.encode_auto(img, threads=1)
    lower = len(whole)
    if tiled is not None:
        lower = min(lower, len(tiled[0]))
    assert len(data) <= lower, "auto 选出的体积不得超过任一单路由"


def test_encode_auto_route_string_is_from_known_set():
    for img in (flat_img(), grad_img(128, 128)):
        _, _, route = codec.encode_auto(img, threads=1)
        assert route.split()[0] in ("whole", "banded", "tile"), route


def test_encode_auto_is_deterministic():
    img = flat_img()
    a = codec.encode_auto(img, threads=1)[0]
    b = codec.encode_auto(img, threads=1)[0]
    assert a == b, "同一张图两次编码必须字节相同"


# ---------------- 4. 解码入口一致性 ----------------

def test_decode_any_equals_decode_for_all_routes():
    cases = {
        "whole": codec.encode(grad_img())[0],
        "tile": codec.encode_tiled(flat_img(), ts=32)[0],
        "banded": codec.encode_banded(grad_img(128, 128), k=4),
    }
    for name, data in cases.items():
        a = codec.decode_any(data)
        b = codec.decode(data)
        assert np.array_equal(a, b), "decode_any 与 decode 在 %s 上必须一致" % name


def test_standalone_matches_codec_on_all_routes():
    cases = {
        "whole": codec.encode(grad_img()),
        "tile": codec.encode_tiled(flat_img(), ts=32)[:2],
        "banded": (codec.encode_banded(grad_img(128, 128), k=4), None),
    }
    for name, (data, rec) in cases.items():
        if rec is None:
            rec = codec.decode_banded(data)
        assert np.array_equal(rec, standalone.decode(data)), \
            "standalone 必须在 %s 上与 codec 逐像素一致" % name


# ---------------- 5. 健壮性 ----------------

def test_crc_catches_corruption():
    data = bytearray(codec.encode(grad_img())[0])
    assert data[:4] == codec.MAGIC
    data[-6] ^= 0xFF          # 改正文尾部一个字节，CRC 应发现
    with pytest.raises(ValueError, match="CRC"):
        codec.decode(bytes(data))


def test_bad_magic_raises():
    with pytest.raises(ValueError):
        codec.decode(b"XXXX" + b"\x00" * 40)


def test_alpha_channel_survives_roundtrip():
    img = rgba_img()
    data, rec = codec.encode(img)
    assert rec.shape[2] == 4
    assert np.array_equal(rec[..., 3], img[..., 3]), "alpha 必须无损"
    assert np.array_equal(rec[..., :3], img[..., :3])


def test_banded_k_does_not_divide_height():
    img = grad_img(60, 64)          # 60 不被 4 整除
    data = codec.encode_banded(img, k=4)
    rec = codec.decode_banded(data)
    assert rec.shape == img.shape


def test_banded_k_clamped_to_available_rows():
    img = grad_img(16, 64)
    data = codec.encode_banded(img, k=999)   # 应被夹到 h//8
    rec = codec.decode_banded(data)
    assert rec.shape == img.shape


# ---------------- 6. 新增两条压缩路径 ----------------

def test_idx2d_roundtrip_lossless():
    rng = np.random.default_rng(3)
    plane = rng.integers(0, 8, (48, 48), dtype=np.uint8).astype(np.int32)
    st = idx2d.encode(plane, 8)
    back = idx2d.decode(st, 48, 48, 8)
    assert np.array_equal(back, plane), "idx2d 必须无损还原索引面"


def test_idx2d_supported_range():
    assert idx2d.supported(1)
    assert idx2d.supported(16)
    assert not idx2d.supported(0)
    assert not idx2d.supported(17)
    with pytest.raises(ValueError):
        idx2d.encode(np.zeros((8, 8), np.int32), 32)


def test_idx2d_beats_legacy_coder_on_large_flat_plane():
    """索引面越大，二维邻域上下文越该占优。"""
    from hansu import _arith as AC
    plane = np.zeros((64, 64), np.int32)
    plane[20:40, 20:40] = 3
    st2d = idx2d.encode(plane, 4)
    st1d = AC.encode(plane.astype(np.uint8), 1)
    assert len(st2d) < len(st1d), "二维上下文应比一维上下文更省"


def test_tilepal_plan_index_rebuild_roundtrip():
    img = flat_img(64, 64)
    p = tilepal.plan(img, ts=32)
    assert p is not None
    idx = tilepal.index_plane(img, p)
    assert idx.max() < max(g.size for g in p["pal_gid"]), \
        "索引面存的是 tile 局部索引，必须小于该组调色板大小"
    rec = tilepal.rebuild(p["allk"], p["pal_gid"], p["tid"], idx, 64, 64, 32, p["tw"])
    assert np.array_equal(rec, img)


def test_tilepal_force_single_collapses_to_one_group():
    img = flat_img(64, 64)
    p = tilepal.plan(img, ts=32)
    q = tilepal.force_single(p)
    assert q["ng"] == 1
    assert np.all(q["tid"] == 0)
    assert q["pal_gid"][0].size == p["allk"].size
    idx = tilepal.index_plane(img, q)
    rec = tilepal.rebuild(q["allk"], q["pal_gid"], q["tid"], idx, 64, 64, 32, q["tw"])
    assert np.array_equal(rec, img)


# ---------------- 7. 拓扑签名 ----------------

def test_signature_has_required_fields():
    sig = topology.signature(flat_img(), probe=False)
    for k in ("size", "colors", "palette_top16", "flat_ratio", "edge_density",
              "period_x", "period_y", "gray_entropy", "family"):
        assert k in sig, k
    assert "codec" not in sig, "probe=False 时不该有 codec 段"


def test_signature_probe_embeds_codec_block():
    sig = topology.signature(flat_img(), probe=True)
    c = sig["codec"]
    assert set(c) == {"bytes", "psnr", "route", "version"}
    assert c["bytes"] > 0
    assert c["version"] == codec.VER
    assert c["route"]


def test_vector_is_five_dimensional():
    v = topology.vector(topology.signature(flat_img(), probe=False))
    assert v.shape == (5,), "0.3.0 已把 14 维 vector2 收回 5 维"
    assert v.dtype == np.float32


def test_family_rules_on_known_images():
    assert topology.signature(flat_img(), probe=False)["family"] == "flat-blocks"
    assert topology.signature(stripes_img(), probe=False)["family"] == "stripes-x"
    assert topology.signature(noise_img(), probe=False)["family"] in ("photographic", "gradient-lowrelief")


def test_period_detector_is_blind_on_symmetric_checker():
    """已知局限，不粉饰：完全对称的黑白棋盘，列投影与行投影都是常数，
    `_period` 因 std < 3.0 直接返回 0，于是这张图被判成 sparse-graphic
    而不是 checker。benchmarks 里的 checker8.png 能判成 checker，
    是因为它带边框、投影不恒定。判族规则本身在 family_of 层面是对的
    （见 test_family_of_direct），失效点在周期检测这一步。"""
    sig = topology.signature(checker_img(step=8), probe=False)
    assert sig["period_x"] == 0 and sig["period_y"] == 0
    assert sig["family"] == "sparse-graphic"
    # 一旦投影有变化（这里给一条水平亮带），周期就能被检出
    img = checker_img(step=8)
    img[16:24, :] = (255, 0, 0)
    assert topology.signature(img, probe=False)["period_x"] > 0


def test_family_of_direct():
    assert topology.family_of(0.995, 4, 0, 0, 1.0) == "flat-blocks"
    assert topology.family_of(0.5, 300, 8, 8, 7.0) == "checker"
    assert topology.family_of(0.5, 300, 8, 0, 7.0) == "stripes-x"
    assert topology.family_of(0.5, 300, 0, 8, 7.0) == "stripes-y"
    assert topology.family_of(0.9, 40, 0, 0, 5.0) == "sparse-graphic"
    assert topology.family_of(0.7, 200, 0, 0, 6.0) == "ui-like"
    assert topology.family_of(0.2, 900, 0, 0, 3.0) == "gradient-lowrelief"
    assert topology.family_of(0.2, 900, 0, 0, 7.5) == "photographic"


def test_distance_to_self_is_zero():
    sig = topology.signature(flat_img(), probe=False)
    assert topology.distance(sig, sig) == pytest.approx(0.0, abs=1e-6)


def test_distance_same_family_closer_than_cross_family():
    a = topology.signature(flat_img(64, 64), probe=False)
    b = topology.signature(flat_img(64, 64, colors=((1, 0, 0), (0, 129, 255),
                                                   (254, 255, 255), (0, 0, 1))), probe=False)
    c = topology.signature(noise_img(), probe=False)
    assert topology.distance(a, b) < topology.distance(a, c)


# ---------------- 8. 签名库（账本） ----------------

def _make_png_dir(tmpdir, n=4):
    d = os.path.join(tmpdir, "set")
    os.makedirs(d, exist_ok=True)
    makers = [flat_img, grad_img, checker_img]
    for i in range(n):
        img = makers[i % len(makers)](64, 64)
        Image.fromarray(img).save(os.path.join(d, "img%d.png" % i))
    return d


def test_index_build_save_load_query_self_first():
    with tempfile.TemporaryDirectory() as td:
        d = _make_png_dir(td)
        lib = index.build(d)
        assert len(lib) == 4
        qpath = os.path.join(td, "lib.json")
        index.save(lib, qpath)
        back = index.load(qpath)
        assert len(back) == 4

        target = sorted(lib)[0]
        sig = topology.signature(np.asarray(Image.open(target).convert("RGB")))
        got = index.query(back, sig, k=3)
        assert got[0][1] == target, "最近邻必须是它自己"
        assert got[0][0] == pytest.approx(0.0, abs=1e-6)
        dists = [g[0] for g in got]
        assert dists == sorted(dists), "查询结果必须按距离升序"


def test_index_query_k_is_respected():
    with tempfile.TemporaryDirectory() as td:
        d = _make_png_dir(td, 4)
        lib = index.build(d)
        sig = topology.signature(np.asarray(Image.open(sorted(lib)[0]).convert("RGB")))
        assert len(index.query(lib, sig, k=2)) == 2
        assert len(index.query(lib, sig, k=99)) == 4


# ---------------- 9. CLI 七子命令 ----------------

def _cli(argv):
    from hansu import cli
    return cli.main(argv)


def test_cli_info(capsys):
    assert _cli(["info"]) == 0
    out = capsys.readouterr().out
    assert "0.3." in out and "HS2 v5" in out


def test_cli_sign_writes_json():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "a.png")
        Image.fromarray(flat_img()).save(p)
        od = os.path.join(td, "sig")
        assert _cli(["sign", p, "-o", od]) == 0
        got = json.load(open(os.path.join(od, "a.json"), encoding="utf-8"))
        assert got["family"] == "flat-blocks"
        assert "codec" in got


def test_cli_encode_then_decode_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "a.png")
        Image.fromarray(flat_img()).save(src)
        hs2 = os.path.join(td, "a.hs2")
        out = os.path.join(td, "a_out.png")
        assert _cli(["encode", src, "-o", hs2]) == 0
        assert os.path.getsize(hs2) > 0
        assert _cli(["decode", hs2, "-o", out]) == 0
        a = np.asarray(Image.open(src).convert("RGB"))
        b = np.asarray(Image.open(out).convert("RGB"))
        assert np.array_equal(a, b), "色块图经过 CLI 编解码后必须逐像素相同"


def test_cli_lib_then_query():
    with tempfile.TemporaryDirectory() as td:
        d = _make_png_dir(td, 3)
        libp = os.path.join(td, "lib.json")
        assert _cli(["lib", d, "-o", libp]) == 0
        assert os.path.exists(libp)
        assert len(json.load(open(libp, encoding="utf-8"))) == 3
        assert _cli(["query", os.path.join(d, "img0.png"), "--lib", libp, "-k", "2"]) == 0


def test_cli_bench():
    with tempfile.TemporaryDirectory() as td:
        d = _make_png_dir(td, 3)
        assert _cli(["bench", d]) == 0


# ---------------- 10. 已知缺陷：不做成隐藏项 ----------------

@pytest.mark.xfail(strict=True, reason="decode() 第 88 行 mode==3 分支把 5 个实参传给 _decode_tiled 的 7 个形参；"
                                      "该路径是 F_TILE 出现之前的遗留写法，0.3.0 的 _pack_tiled 只发 F_TILE，故不可达。"
                                      "记录在此，避免日后改动误以为它还能运。")
def test_legacy_mode3_tile_branch_is_broken():
    fake = bytearray(codec.MAGIC)
    fake += bytes([codec.VER, 0])            # flags 无 F_TILE
    fake += struct.pack("<HH", 8, 8)         # w, h
    fake += struct.pack("<3h", 0, 0, 0)      # mns
    fake += bytes([1, 1, 1])                 # scs
    fake += bytes([3])                       # mode == 3
    codec.decode(bytes(fake))                # 这一行会 TypeError


def test_decode_does_not_treat_plain_whole_as_tile():
    data = codec.encode(grad_img())[0]
    assert not (data[5] & codec.F_TILE), "whole 路由不该置 F_TILE 位"
    rec = codec.decode(data)
    assert rec.shape == (64, 64, 3)
