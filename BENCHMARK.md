# BENCHMARK

What was measured, with what, and what the numbers may not be used for. The README keeps sizes; the comparisons live here.

## Conditions

- **When and where.** 2026-12-21, one machine, one Pillow build. The Pillow version was not recorded — that is a limitation of this table, not a detail.
- **Same pixels.** The hansu column and the WebP column are encodes of the same arrays in the same process.
- **Not reproducible from this repository.** The test images (ten 256² graphics, six 512² page renders, four 512² real inputs) are generated and hand-built assets that are not shipped. So the WebP columns cannot be re-derived here; only the hansu column can (`hansu bench`).
- **hansu column.** `codec.encode_auto(img)` default route for the 256² family; `qy=16, qc=8` for the 512² pages; `q=1` for the real inputs.

## 256² synthetic graphics, default route

| image | hansu | WebP-LL | hansu ÷ WebP-LL |
|---|---:|---:|---:|
| blocks5 | 60 B | 114 B | 0.53× |
| icon | 286 B | 466 B | 0.61× |
| blocks2 | 46 B | 60 B | 0.77× |
| chart | 99 B | 120 B | 0.83× |
| circles | 426 B | 726 B | 0.59× |
| checker8 | 88 B | 142 B | 0.62× |
| gradstep | 97 B | 106 B | 0.92× |
| ui | 196 B | 240 B | 0.82× |
| stripes4 | 73 B | 82 B | 0.89× |
| noise16 | 116 761 B | 98 394 B | 1.19× |

Nine of ten are below WebP lossless on this set. The tenth is noise, at 1.19× — and an earlier revision's 0.84× for the same image compared PSNR 9.4 against lossless, which is not an equal-quality pair.

## 512² synthetic pages

| page | hansu q16 | PSNR | WebP-LL | WebP q35 | vs LL\* | vs q35\* |
|---|---:|---:|---:|---:|---:|---:|
| shot_ui | 10 296 B | 36.93 | 11 042 B | 7 712 B | 0.93× | 1.34× |
| shot_icons | 1 733 B | 99.00 | 1 686 B | 3 908 B | 1.03× | 0.44× |
| shot_text | 29 078 B | 43.99 | 15 056 B | 35 442 B | 1.96× | 0.83× |
| shot_chart | 1 658 B | 41.74 | 1 354 B | 2 148 B | 1.22× | 0.77× |
| shot_grad | 5 665 B | 34.81 | 5 292 B | 3 538 B | 1.07× | 1.60× |
| shot_photo | 158 476 B | 34.34 | 443 376 B | 9 302 B | 0.36× | 17.12× |

\* Indicative only. The hansu column is its q16 setting (≈35 dB); WebP-LL is ≈99 dB and WebP q35 is ≈30 dB. These are not equal-quality comparisons, so the ratio columns measure "file size at these two settings", not "compression at equal quality". An earlier README reported "2.4×–8× smaller than WebP q35" by comparing hansu at q16 (≈36 dB) against q35 (≈30 dB); at matched PSNR WebP is ahead on every page-type image here.

Reading it: on flat blocks and sharp edges it holds up against lossless WebP and wins against q35; on anti-aliased text and photographs it loses.

## 512² real inputs, q=1

| input | q=1 | WebP-LL | ratio |
|---|---:|---:|---:|
| object render (chair) | 94 338 B | 67 476 B | 1.40× |
| UI screenshot | 25 030 B | 9 610 B | 2.60× |
| text page | 52 974 B | 8 538 B | 6.20× |
| photograph | 448 496 B | 443 158 B | 1.01× |

Near-lossless on real inputs is larger than WebP lossless on everything except a photograph. `q=1` is not pixel identity: on three of these four the maximum channel difference was 1. This table is the reason the README's synthetic results are labelled a controlled testbed rather than a claim about real pages.

## What these numbers may not be used for

- **As a general codec comparison.** Four families, ten to eighteen images each, one Pillow build, no independent replication. Nothing here ranks hansu against WebP as formats; it ranks file sizes on a chosen set.
- **As quality evidence.** Every quality statement here is PSNR on synthetic or single-source input, and the ratios mix settings that are not equal-quality.
- **As a trend in class.** "Wins on flat graphics" is the only class statement the data supports; it does not extend to noise, anti-aliased text, or photographs.

## If you want to re-measure

`hansu bench <dir>` prints hansu sizes for any folder. Bring your own WebP encoder call on the same pixels and you get your own comparison; nothing in this file is needed to do that, and your numbers will not equal these unless your images do.
