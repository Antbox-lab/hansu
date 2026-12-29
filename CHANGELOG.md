# Changelog

All sizes in bytes unless noted. Measurements are from this machine, not carried
over from an earlier revision; the command that produced each one is named where
it matters.

## README narrative — 2026-12-29

- **Reordered for the results first.** A "What it does" summary table leads the README; the size table and sample results move up front. The measured boundaries move from a middle "Not for" list to a closing "Scope and boundaries" section. No number, condition, or boundary statement was removed — only the order and the prose.

## Param readout demo — 2026-12-28

Codec untouched; no package code changed. Added `demo/param-readout/`, a nine-family quantization readout on 256×256 grayscale test images: family, bit depth and exact parameters from the grid alone (no training, no model). It is the companion to `topology.py` — that answers *what does it look like*, this answers *what generated it, with what numbers*.

- Twelve figures, seven readout json, thirteen scripts; `bash run_all.sh` regenerates them in ~20 s on 4 cores.
- Family names are **not** unified with `topology.py`: four of nine coincide, three (`radial`, `sine-x/y`) have no counterpart. The mapping and the reason it stays unshared are in `demo/param-readout/FAMILY-MAP.md`.
- Three boundary-check scripts are included without their outputs (real photographs are outside the nine families by design; the demo refuses rather than guesses).
- Scope stated in the demo README: algorithm layer only, so its 100% figures are single-algorithm hit rates, not end-to-end codec metrics.

## Documentation pass — 2026-12-28

Codec untouched; every size unchanged. Where things went:

- **Comparison tables left the README.** The WebP-LL column and both ratio columns now live in [`BENCHMARK.md`](BENCHMARK.md), together with the conditions (2026-12-21, one machine, one Pillow build, version unrecorded) and the fact that the test images are not shipped — so those columns cannot be re-derived from this repository. The README lists hansu sizes only.
- **Corrections condensed.** The noise entry (0.84× → 1.19×) and the q16-vs-q35 comparison are one bullet each in the README's "Not for" list; the long form, with what each ratio does and does not mean, is in `BENCHMARK.md`.
- **Topology claim narrowed** to "preliminary separation on 16 synthetic families", with an explicit statement that no recall / precision was measured on a real library.
- **`Reproduce` split** `hansu bench` (a CLI subcommand) from the benchmark scripts behind `BENCHMARK.md` (not shipped).
- **Bit-exactness qualified**: one platform, one compiler, round-trip agreement — not a cross-platform or cross-compiler guarantee.
- **CI added**: `.github/workflows/tests.yml` runs the suite on Python 3.10 and 3.12; the badge is on the README.
- **Minimum Python raised to 3.10.** The 3.9 runner build is unavailable on the ubuntu-latest image, and 3.9 was never exercised in CI; the supported floor and the CI matrix now match at 3.10/3.12.
- **The floor is stated where people install.** The README's Install section now names Python 3.10 or newer; `requires-python` had it, the README did not.

## 0.3.1 — 2026-12-21

### Fixed — tile route could emit an undecodable stream

For images whose **whole-image colour count is between 257 and 65535** while every
individual tile stays at or under 256 colours, the tile route produced a stream
that could not be decoded, while reporting a reconstruction equal to the input.

Two causes, both u8 capacity:

- `codec._tile_body` wrote the per-group colour table with `g.astype(np.uint8)`,
  where `g` holds *global* colour ids — ids past 255 wrapped.
- `tilepal.index_plane` built its lookup with `np.arange(gl.size, dtype=np.uint8)`,
  same wrap.

`tilepal.plan()` limited colour count per tile and per group, but never for the
image as a whole — it only rejected `> 65535`, which is the `u16` limit of the
`KG` field, not the `u8` limit that the index plane actually has.

Reproduction (see `tests/test_hansu_030.py::test_tile_rejected_when_global_colors_exceed_256`):
a 128×128 image in sixteen 32×32 tiles, twenty non-overlapping colours per tile,
320 colours total. Before the fix `encode_tiled` returned 11 554 B, its `rec`
equalled the input, and `codec.decode` raised
`struct.error: unpack requires a buffer of 4 bytes`.

```python
# hansu/tilepal.py, end of plan()
if allk.size > kmax:        # was: > 65535
    return None
```

```python
# hansu/codec.py, encode_tiled()
sp = TP.force_single(gp)
if sp is not None:          # force_single can now return None
    plans.append(sp)
```

### Changed

- `Development Status` raised from `3 - Alpha` to `4 - Beta`.
- `Project-URL: Homepage` points at the repository instead of the PyPI page;
  `Repository`, `Issues`, `Changelog` and `PyPI` added.
- Python 3.9–3.12 listed individually in classifiers.
- Removed a dead `... if False else None` expression in `codec.encode()` (no
  behaviour change).

### Added

- `tests/test_hansu_030.py` — 41 tests written against 0.3.0's actual API
  (40 pass, 1 `xfail`). Runtime 10.1 s.
  The 0.2.0 suite is not a valid acceptance test for this line: it exercises
  `vector2`, `features()` and `target_db`, all of which 0.3.0 removed, so it
  reports 11 failures by construction.
- Regression cover for the tile colour-count boundary, in both directions:
  the stream must be refused above 256 colours, and every stream that *is*
  accepted must decode back to the reconstruction the encoder reported.
- `tests/test_hansu_030.py::test_legacy_mode3_tile_branch_is_broken` — `xfail(strict=True)`.
  `codec.decode()`'s `mode == 3` branch passes 5 arguments to `_decode_tiled`,
  which takes 7. The branch predates the `F_TILE` flag and is unreachable in
  0.3.x, since `_pack_tiled` only ever sets `F_TILE`. Pinned so a future edit
  does not mistake it for a live path.

### Documentation

- README's first size table still carried the 0.1.1 numbers (65/370/51/104/645/
  128/98/238/86 B) and contradicted the 0.1.1→0.3.0 table ten lines below it,
  which already listed 286/426/196/60/99 B for the same images. The column is
  now re-measured; the WebP-LL column is inherited and marked as unverified.

### Known limitations, not fixed here

- The period detector is blind to fully symmetric checkerboards: both row and
  column projections are constant, `_period` returns 0 because `std < 3.0`, and
  the image is classified `sparse-graphic` rather than `checker`. The family
  rule itself is correct — the failure is in period detection. Covered by
  `test_period_detector_is_blind_on_symmetric_checker`.
- The C backend (`_hs_ac.c`) ships as source; the compiled shared object is not
  packaged. Run `python -m hansu.build_c` when a C compiler is present, otherwise
  the package runs the pure-Python reference backend (`hansu info` shows
  `C available: False` until that build step runs). The C path was built and
  exercised on this release candidate: the two backends agree pixel for pixel in
  the test suite. Timing varies by machine and route; the README reports orders of
  magnitude rather than guaranteed numbers.
- A standalone format specification document is not part of this source tree.
  This release does not claim spec completeness; the codec layout is mirrored
  between `codec.py` (encoder) and `standalone.py` (decoder), and the two
  agree bit-for-bit in the test suite.

## 0.3.0

- Tile-local palettes (`tilepal.py`) and 2-D index-plane context (`idx2d.py`).
- `signature(probe=True)` embeds the codec result, so a library entry no longer
  needs encoding fields assembled from outside.
- CLI with seven subcommands: `sign` / `lib` / `query` / `encode` / `decode` /
  `bench` / `info`. `lib` and `query` subsume the standalone topology ledger.
- Removed `target_db` / `generations` / `fast` from `encode_auto`, and `vector2` /
  `features()` from `topology`. Speed on the 39-test suite went from over 300 s
  to 104 s; small structural images got smaller (`ui` 238 → 196 B,
  `shot_icons` 2 418 → 1 733 B, `circles` 645 → 426 B).
  The cost is explicit: quality-targeted encoding is gone, and photographs can no
  longer be driven to 40.7 dB the way 0.2.0 could.
