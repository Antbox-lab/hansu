# 珩速Ⅱ · 灰度图参数反解（蛹 · v21）

ANTBOX LAB 知 & 珩 丨 2026-12-28

给一张 256×256 灰度图，说出三件事：**属于九族哪一族、被量化到几位、参数各是多少**。不训练、不比对库、不用外部模型——量化留下的格栅本身就是可读的结构。

![九族五位深](figs/示例_九族五位深.png)

上图 45 格：九族（`const` / `grad-x,y` / `checker` / `stripes-x,y` / `radial` / `sine-x,y`）× 五档位深（8/6/4/3/2 bit），每格下方是读回的数与真值。

三个数字：判族 **100%**；`rmax` 误差 **0.32 px**、`period` 误差 **0.00**；单帧 **0.3 ms**。

## 一、能做什么

| 能做的事 | 读数 | 精度 |
|---|---|---|
| 判族 | 九族之一 | 100%（40 样本/格） |
| 反解参数 | grad 的 `lo/hi` 整数对、radial 的 `rmax`、stripes 的 `period/on`、sine 的 `amp/period/phase`、const 的 `c` | grad 在 2bit（整幅只剩 4 级灰）仍逐位相等；rmax 0.32 px；period/on 0.00 |
| 读位深 | 8 / 6 / 4 / 3 / 2 bit | 8/6/4 三档单帧自读 100% |
| 处理彩图 | 逐通道 = 三张灰度，各解各的再合回 | 重建 PSNR 57.06 dB |
| 跑得快 | numpy 单线程，含投影与统计 | 0.27–0.78 ms/帧 |

> 全档满血是 8–3 bit。sine 在 3/2 bit 掉到 87% / 27%，不是估计器退化而是量化下限：2bit 步长 85，`amp=40` 与 `amp=56` 逐像素相同，能保住「同格」保不住「同值」。逐档读数在 [MEASUREMENTS.md](MEASUREMENTS.md)。

它靠的不是拟合，是把「估计」变成「反解」：参数落在有限候选集里，位深落在有限格栅上，量出来就是唯一答案（见第四节）。

## 二、看它长什么样

### 彩图：一张彩色图 = 三张灰度图

R 放 radial、G 放 sine-x、B 放 grad-x，各解各的，再合回一张彩图：

![彩图三通道](figs/彩图_三通道反解.png)

| 通道 | 族 | 反解读数 | 真值 |
|---|---|---|---|
| R | radial | rmax = 96.37 | 96 |
| G | sine-x | amp = 56.0, period = 79.9 | 56 / 80 |
| B | grad-x | lo = 20, hi = 240 | 20 / 240 |

三通道合回后的 PSNR 为 **57.06 dB**。九种三族组合的读数见 [MEASUREMENTS.md](MEASUREMENTS.md)。

### 命中矩阵：族 × 位深

每格 30 样本，8/6/4 bit 全 100：

![命中矩阵](figs/彩图_命中矩阵.png)

sine 在 3bit/2bit 掉到 87%/27%，是量化下限方向而非估计器退化：2bit 步长 85，`amp=40` 与 `amp=56` 逐像素相同，能保住「同格」保不住「同值」。

### 另一张示例（六族 × 三档位深）

![六族三位深](figs/示例_六族三位深.png)

## 三、三步跑起来

```bash
pip install -r requirements.txt   # numpy / matplotlib / scipy / pillow / scikit-image
bash run_all.sh                   # 十二张图 + 七份读数 json，约 25 秒（4 核 vm，numpy 单线程）
```

想先核一行数字，不用等全跑：

```bash
python3 -c "import common as C, h5_local as h5; sp={'r':'radial','cx':128.0,'cy':128.0,'rmax':100.0}; print(C.infer(C.quant(h5.decode(sp),2),'radial',2))"
python3 -c "import common as C, h5_local as h5; sp={'r':'grad','axis':'x','lo':24,'hi':232}; print(C.infer(C.quant(h5.decode(sp),2),'grad-x',2))"
python3 -c "import common as C, h5_local as h5; sp={'r':'stripes','axis':'x','period':40,'on':22}; print(C.infer(C.quant(h5.decode(sp),2),'stripes-x',2))"
```

应依次打出 `rmax≈100.4`、`lo=24, hi=232`、`period=40.0, on=22`。全流程无随机性外泄：`seed` 全部写死。

## 四、它怎么做

![架构](figs/架构.png)

三条手法，每条都对应一类可解性：

- **可数** —— grad 的 `(lo,hi)` 只有 256×256 对，线条按 `floor(lo+(hi−lo)·x/(n−1))` 量化后逐像素重放，能对上的只有一对。所以 2bit 仍 100%：级间距把 `hi−lo` 定死，级值把 `lo` 定死。
- **恒等** —— radial 的标尺固定 0…255，不读本图极值。干净图上这是恒等变换（60–180 稠密扫描两条线逐点重合，最大 0.73 px）；有噪时差别才显出来：2bit、σ=1.0、16 帧平均，误差从 11.61 px 降到 0.72 px。
- **格栅** —— 位深不是噪声，是剖面里最粗的那套能容纳全体的格点间距；8/6/4 三档单帧读回 100%。

规矩是先证恒等，再谈改善：每条改动都先确认「在干净语料上与原实现逐点相同」，改善的数字才算数。

## 五、目录

```
珩速Ⅱ_作品集/
├── README.md               # 这页
├── MEASUREMENTS.md              # 全部读数：精度 / 标尺 / 速度 / 彩图 / 扫掠 / 退化（中文）
├── FAMILY-MAP.md                # 九族与 hansu 分类族名的对照
├── CHANGELOG.md            # 口径变化与订正
├── requirements.txt
├── run_all.sh
├── lib/h5_local.py         # v21 原样（read-only，md5 e1a8446a…)
├── common.py               # det 替身 + 合成语料 + 估计入口
├── demo_grid9.py           # 示例：九族 × 五档位深
├── demo_images.py          # 示例：六族 × 三档位深
├── eval_families.py        # 全族精度测评
├── eval_radial.py          # radial 两种标尺口径对照
├── sweep.py                # 参数扫掠（CAND 之外整段区间）
├── degrade.py              # 退化边界（噪声 / 模糊 / JPEG）
├── degrade_shape.py        # 两种估计器对退化的相反性格（派生图，读上一支的 json）
├── arch_fig.py             # 架构图
├── color_figs.py           # 彩图三件（三通道反解 / 残差热图 / 命中矩阵）
├── color_mix.py            # 彩图：九种三族叠色
├── real_images.py          # 边界实测：真实图 × 九族（输出不入库）
├── real_fit.py             # 边界实测：最贴族重建对照（输出不入库）
├── color_real.py           # 边界实测：真实彩图逐通道（输出不入库）
└── figs/                   # 十二张图 + 七份读数 json
```

## 六、适用范围

它答的是一道有边界的问题，边界写在这里：

- **族内**（九族合成图、白底、整档位深、未加抗锯齿）：上表全部能力成立。
- **族外**（真实照片、屏幕截图、网络图片）：只给判族与拒解，不给参数。
- **两条结构前提**：radial 假定圆心在画布中心；grad 只在格点上成立（σ=2 灰阶噪声即拒解，这是「对不上就不报数」的取舍）。
- **本包只含反解算法层**：估计器 + 合成语料 + 测评脚本，不含压缩/解码流水线；这里的 100% 是单算法在该语料上的命中率。

读数细节、扫掠区间与退化曲线都在 [MEASUREMENTS.md](MEASUREMENTS.md)；版本改动见 [CHANGELOG.md](CHANGELOG.md)。

---

ANTBOX LAB · ZHIHENG
