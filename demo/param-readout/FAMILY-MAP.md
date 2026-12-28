# Family names: this demo vs `hansu.topology`

The two lists answer different questions, so they are not one-to-one.

`hansu/topology.py` classifies **what an image looks like** with eight descriptive names, from flat area and colour count:

`flat-blocks` · `checker` · `stripes-x` · `stripes-y` · `sparse-graphic` · `ui-like` · `gradient-lowrelief` · `photographic`

The demo reads **what structure generated the pixels** and how it was quantized, with nine parametric families:

`const` · `grad-x/y` · `checker` · `stripes-x/y` · `radial` · `sine-x/y`

Where they touch:

| demo family | `topology` name | note |
|---|---|---|
| `const` | `flat-blocks` | a constant field is the extreme flat case; `topology` also needs `K ≤ 16` |
| `checker` | `checker` | same name, same structure (unit-cell alternation) |
| `stripes-x` | `stripes-x` | same name, same structure |
| `stripes-y` | `stripes-y` | same name, same structure |
| `grad-x/y` | `gradient-lowrelief` | close in spirit; `topology` keys on low entropy, the demo reads the integer pair |
| `radial` | — | no counterpart; a disc/ring edge is not one of the eight |
| `sine-x/y` | — | no counterpart; smooth periodic ramps are not one of the eight |

Two consequences worth stating plainly:

1. A `topology` label of `photographic` or `ui-like` means the demo will refuse — the image is outside the nine parametric families, and refusal is the intended answer.
2. The three families without a counterpart (`radial`, `sine-x/y`) exist because they are the ones where exact parameters can be read to sub-pixel / 0.1% accuracy. They are the demo's reason to exist, not an attempt to extend `topology`.

Naming is not unified on purpose: renaming one side would imply a correspondence that does not hold. If the two are ever merged into one classifier, the merge point is `checker`, `stripes-x`, `stripes-y` — the three names that genuinely coincide.
