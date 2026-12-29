# hansu

[![tests](https://github.com/Antbox-lab/hansu/actions/workflows/tests.yml/badge.svg)](https://github.com/Antbox-lab/hansu/actions/workflows/tests.yml)

**A structural image codec — small files on graphics, screenshots and flat UI, plus a topology signature other systems can query.**

ANTBOX LAB 知 & 珩 丨 2026-12-27

`hansu` (珩速) is an HS2 codec: MED-style prediction with a 250-context binary arithmetic coder, a palette route for few-colour images, banded streams for parallel / random-access decoding, and an RGBA path. Code is MIT; there is no separate text licence.

## What it does

| What | Detail |
|---|---|
| Encode / decode | whole-image and banded streams; palette and predictive routes; RGBA/alpha plane; trailing CRC32 |
| Topology signature | structure features (colour count, flatness, edge density, periods, entropy, family) plus a weighted-Euclidean nearest over a library |
| CLI | `sign` / `lib` / `query` / `encode` / `decode` / `bench` / `info` |
| Two decoders | independent `standalone.py` and native `decode()` read the same bytes, asserted pixel for pixel |
| Two backends | pure-Python reference, auditable; optional C backend producing the same bits |

Thirty-second check — from the repository, since there is no PyPI release yet:

```bash
pip install "hansu @ git+https://github.com/Antbox-lab/hansu"
python -c "import hansu,numpy as np; d,r=hansu.encode(np.zeros((64,64,3),np.uint8)); print(len(d),'bytes for a blank 64x64 RGB')"
```

## How small it gets

256×256 synthetic graphics, `codec.encode_auto(img)` default route, measured on this machine 2026-12-21:

| image | bytes |
|---|---:|
| blocks2 | 46 |
| blocks5 | 60 |
| stripes4 | 73 |
| checker8 | 88 |
| gradstep | 97 |
| chart | 99 |
| ui | 196 |
| icon | 286 |
| circles | 426 |
| noise16 | 116 761 |

These are sizes measured on this synthetic set, not a cross-format win — a comparison against WebP needs an encoder run on the same pixels. On 512² and 1024² graphics of the same family the margin against PNG on five-colour blocks grows to 2.2×–3.0× — a claim about this family only. The comparison tables against WebP live in [BENCHMARK.md](BENCHMARK.md) (2026-12-21, Pillow's WebP encoder, same pixels); the test images are not shipped, so that column cannot be re-derived here.

## Sample results

Rate-distortion on 18 self-made synthetic UI samples (predictive route, own quality levels; PSNR is MSE-based; not a cross-format comparison):

![Rate-distortion behaviour on 18 self-made UI samples: median overlaid on the per-sample curves, PSNR in dB on a byte-size log axis.](assets/rd-behavior.svg)

Original vs reconstructed on three synthetic families at near-lossless q1 (blocks 61.9 dB, icons 69.6 dB, grad 99.0 dB). The icons row still shows a few small element offsets after reconstruction.

![Original vs reconstructed near-lossless samples for blocks, icons and grad, each row labelled with its PSNR.](assets/sample-compare.png)

## Use

```python
import numpy as np, hansu
from PIL import Image

img = np.array(Image.open("shot.png").convert("RGB"))
data, rec = hansu.encode(img, qy=16, qc=8)   # qy/qc = 1 → near-lossless
img2 = hansu.decode(data)                    # native decoder
img3 = hansu.decode_reference(data)          # independent decoder, same bytes
```

CLI:

```bash
hansu encode shot.png -o shot.hs2
hansu decode shot.hs2 -o shot.png
hansu sign  shot.png                     # topology signature as JSON
hansu lib   images/ -o library.json      # build a signature library
hansu query shot.png --lib library.json  # nearest by topology
hansu bench images/                      # batch encode, print a size table
hansu info                               # backend + format version
```

## Topology signatures

`hansu.signature(img)` returns a JSON description of the image's structure — colour count, flatness, edge density, dominant periods, entropy, family — plus the codec's own result.

```json
{
  "size": [512, 512], "colors": 8, "palette_top16": [[245,246,250], [255,255,255], [59,130,246]],
  "flat_ratio": 0.983, "edge_density": 0.006,
  "period_x": 0, "period_y": 0, "gray_entropy": 1.63,
  "family": "flat-blocks",
  "codec": {"bytes": 2368, "psnr": 99.0, "route": "banded k=4", "version": 5}
}
```

Distance is a weighted Euclidean metric over `[log2(colors)/16, flat_ratio, edge_density, has_period, entropy/8]`. On a 16-image synthetic set, same-family pairs average 0.35 and cross-family 1.08. That is a **preliminary separation on 16 synthetic families**, not a demonstration that a similarity index is usable at scale: no recall / precision was measured on a real library.

![Topology signature pipeline: an image yields a structure signature and a 5-d vector, stored in a library and queried by weighted Euclidean distance.](assets/signature-index.svg)

## Two decoders, one stream

`hansu/standalone.py` is written independently of the encoder. `hansu.decode()` and `hansu.decode_reference()` read the same bytes; the test suite asserts they agree pixel for pixel. The stream format is mirrored between `codec.py` and `standalone.py` rather than specified in a separate document.

## Architecture

![Encoding pipeline: four routes feed a smallest-of selector into the HS2 v5 stream; a native and a reference decoder reconstruct the image and agree pixel for pixel.](assets/codec-pipeline.svg)

## Performance

Two backends produce the same bits:

- **Pure Python** (`hansu/_arith.py`) — the reference implementation: slow but auditable, no compiler required.
- **C** (`hansu/_hs_ac.c`, optional) — built with `python -m hansu.build_c` when a C compiler is present; the package falls back to the pure-Python backend otherwise.

On a 4-core machine, the C backend encodes a 512² flat-graphic page in a few hundred milliseconds and decodes it in tens of milliseconds; the pure-Python backend is roughly one to two orders of magnitude slower; the route and the content move both numbers.

**Bit-exactness** is asserted between the two backends on one platform with one compiler (the machine these numbers were measured on) — round-trip agreement, not a cross-platform or cross-compiler guarantee.

## Install

No PyPI release yet — install from the repository. Python 3.10 or newer; the CI matrix runs 3.10 and 3.12:

```bash
pip install "hansu @ git+https://github.com/Antbox-lab/hansu"            # pure Python backend (slow, correct)
pip install "hansu[test] @ git+https://github.com/Antbox-lab/hansu"      # plus pytest
python -m hansu.build_c                                                  # optional: build the C backend
```

When the package is published to PyPI under the name `hansu`, both lines become the same one-line `pip install hansu`. Until then the git line is the one that works.

## Reproduce

```bash
pip install "hansu[test] @ git+https://github.com/Antbox-lab/hansu"
pytest tests/ -q
```

The suite checks round-trip self-consistency and that the two decoders agree pixel for pixel. `hansu bench` produces a size table for any folder you give it; the comparison tables in `BENCHMARK.md` came from scripts written for that measurement, which are not shipped — `BENCHMARK.md` records the conditions instead.

## Param readout demo

`demo/param-readout/` reads the quantization grid back: given a 256×256 grayscale image from one of nine parametric families, it returns the family, the bit depth and the exact parameters (`radial` `rmax` to 0.32 px, `grad` integer pairs bit-exact at 2 bit). It is the companion question to `topology`: not *what does it look like* but *what generated it, and with what numbers*. Preview: [demo/param-readout/README.md](demo/param-readout/README.md).

## Format

HS2 v5: reversible YCoCg-R, a per-channel 250-context arithmetic coder, palette and predictive routes, a banded variant, an alpha plane, and CRC32. The normative write-up is in preparation.

![Whole-image bitstream layout: fixed header fields followed by the body and a trailing CRC32.](assets/bitstream-layout.svg)

## Scope and boundaries

Measured boundaries. Do not use it outside them:

- **Photographs against WebP lossy**: 19× larger.
- **Anti-aliased text against WebP lossless**: ~2× larger — grey ramps break index-plane prediction and the palette cannot pay for itself.
- **1024² low-entropy images**: banded mode costs 8×20 B of header; a whole-image path would be smaller (a known trade-off, not a bug).
- **Noise**: the worst case for this codec; `noise16` is 1.19× *larger* than WebP lossless at comparable settings, and the 0.84× once quoted for it compared PSNR 9.4 against lossless — not an equal-quality pair. The correction is in [CHANGELOG.md](CHANGELOG.md).

The niche is narrow and real: flat graphics, icons, charts, UI, palette-like images.

## Licence

Code: MIT.

## Status

`v0.3.1`, 2026-12-27. Beta; pre-release, not submitted to any standards body. No format specification document is part of this tree; the layout is mirrored between `codec.py` and `standalone.py` and the two agree bit-for-bit in the test suite. **Not on PyPI**: the `PyPI` entry in `pyproject.toml` names the address intended for the release; install from git until that exists.

What works: whole/banded encode, decode, alpha, CRC, palette and predictive routes, independent decoder, topology signatures, CLI, tests.
What does not exist: HTTP service, bindings other than Python, a third-party implementation, a registered media type.
