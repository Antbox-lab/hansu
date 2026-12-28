#!/usr/bin/env bash
# 重出全部十二张图与七份读数（约 28 秒；real_images / color_real 需要 scikit-image）
set -e
cd "$(dirname "$0")"
mkdir -p figs
python3 demo_grid9.py    > /dev/null
python3 demo_images.py
python3 eval_families.py > /dev/null
python3 eval_radial.py   > /dev/null
python3 sweep.py         > /dev/null
python3 degrade.py        > /dev/null
python3 degrade_shape.py > /dev/null
# real_images.py（边界实测，输出不入库）
# real_fit.py（边界实测，输出不入库）
python3 arch_fig.py
python3 color_figs.py    > /dev/null
python3 color_mix.py     > /dev/null
# color_real.py（边界实测，输出不入库）
ls -la figs/ | head -25
