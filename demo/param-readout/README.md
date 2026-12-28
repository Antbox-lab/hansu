# Param readout — reading the quantization grid back

**From a 256×256 grayscale test image: which of nine families it is, how many bits it was quantized to, and what the parameters are — no training, no model, no codebook.**

ANTBOX LAB 知 & 珩 丨 2026-12-28

![Nine families × five bit depths, 45 cells, each labelled with the read-back value and the truth.](figs/示例_九族五位深.png)

`hansu.topology` answers *what kind of image is this*. This demo answers the next question: *if it was produced by one of nine known structures, can the exact parameters be read off the pixels?* The answer is yes, because quantization leaves a grid, and a grid is a countable object.

## What it reads

| | read-back | accuracy |
|---|---|---|
| Family | one of nine: `const`, `grad-x/y`, `checker`, `stripes-x/y`, `radial`, `sine-x/y` | 100% (40 samples/cell) |
| Parameters | `grad` integer pair `(lo,hi)`; `radial` `rmax`; `stripes` `period/on`; `sine` `amp/period/phase`; `const` `c` | `grad` exact at 2 bit (4 grey levels left); `rmax` 0.32 px; `period/on` 0.00 |
| Bit depth | 8 / 6 / 4 / 3 / 2 bit | 8/6/4 read from a single profile, 100% |
| Colour | per channel = three grayscale runs, recombined | PSNR 57.06 dB |
| Speed | numpy, single thread, projection included | 0.27–0.78 ms per frame |

> 8–3 bit is the clean range. `sine` drops to 87% / 27% at 3/2 bit — not estimator failure but a quantization floor: the 2-bit step is 85, so `amp=40` and `amp=56` are pixel-identical. The same cell is recoverable, not the same value.

## Thirty-second check

From this directory:

```bash
python3 -c "import common as C, h5_local as h5; sp={'r':'radial','cx':128.0,'cy':128.0,'rmax':100.0}; print(C.infer(C.quant(h5.decode(sp),2),'radial',2))"
python3 -c "import common as C, h5_local as h5; sp={'r':'grad','axis':'x','lo':24,'hi':232}; print(C.infer(C.quant(h5.decode(sp),2),'grad-x',2))"
python3 -c "import common as C, h5_local as h5; sp={'r':'stripes','axis':'x','period':40,'on':22}; print(C.infer(C.quant(h5.decode(sp),2),'stripes-x',2))"
```

Expect `rmax≈100.4`, `lo=24, hi=232`, `period=40.0, on=22` — all at 2 bit.

## Three moves, no fitting

![Pipeline: detector stand-in, projections, per-family estimator, dispatch.](figs/架构.png)

- **Countable.** `grad`'s `(lo,hi)` is a 256×256 candidate set; replaying `floor(lo+(hi−lo)·x/(n−1))` after quantization leaves exactly one pair. Two bits is still 100%: the step spacing pins `hi−lo`, the level values pin `lo`.
- **Identical, not improved.** `radial`'s scale is fixed to 0…255 instead of the image's own extrema. On clean input that is an identity (60–180 sweep, two lines coincide within 0.73 px); the difference appears only with noise: 2 bit, σ=1.0, 16-frame average, 11.61 px → 0.72 px.
- **Grid.** Bit depth is the coarsest lattice that still contains every level; 8/6/4 read from a single profile at 100%.

House rule: prove the identity on clean input first, then talk about improvement.

## Colour

![Colour: R=radial, G=sine-x, B=grad-x, recombined.](figs/彩图_三通道反解.png)

R `rmax = 96.37` (truth 96), G `amp = 56.0, period = 79.9` (56 / 80), B `lo = 20, hi = 240` (20 / 240); recombined PSNR 57.06 dB. Nine R/G/B combinations are in [MEASUREMENTS.md](MEASUREMENTS.md).

## Run

```bash
pip install -r requirements.txt     # numpy, matplotlib, scipy, pillow, scikit-image
bash run_all.sh                     # twelve figures + seven json, ~25 s (4-core, single-threaded)
```

`lib/h5_local.py` is the v21 estimator module, included as-is (read-only). Three scripts (`real_images.py`, `real_fit.py`, `color_real.py`) reproduce the boundary checks; their outputs are not committed.

## Family names

`hansu.topology` uses its own eight names. Four of the nine demo families map onto them; the other three are synthetic families this demo needs in order to have exact parameters to read. See [FAMILY-MAP.md](FAMILY-MAP.md).

## Scope

- **Inside the nine families** (synthetic, white background, integral bit depth, no anti-aliasing): everything in the table above.
- **Outside** (photographs, screenshots, web images): family label and refusal only, never parameters.
- **Two structural premises**: `radial` assumes the centre is the canvas centre; `grad` only holds on the lattice — 2 grey levels of noise is enough to refuse it. Refusal is the design: no number is better than a wrong one.
- **Algorithm layer only**: estimator, synthetic corpus, measurement scripts. The 100% figures are single-algorithm hit rates, not end-to-end codec metrics.

Numbers, sweeps and degradation curves: [MEASUREMENTS.md](MEASUREMENTS.md) (Chinese). Changes: [CHANGELOG.md](CHANGELOG.md).
