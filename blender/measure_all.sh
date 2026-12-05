#!/bin/bash
# build-independent: render the front of the head and print the comparison table
set -e
cd "$(dirname "$0")/.."
T=$(mktemp -d)
ZC=1.47; OH=0.4
NODE_PATH=$(npm root -g) W=800 H=800 DPR=2 node blender/shot.cjs character.vrm $T "0,$ZC,5,0,$ZC,0:bg=ffffff&ortho=$OH" > /dev/null 2>&1
python3 blender/measure_render.py $T/*.png blender/measure.json $ZC $OH > /dev/null
python3 blender/compare.py
rm -rf "$T"
