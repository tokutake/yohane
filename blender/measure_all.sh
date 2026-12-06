#!/bin/bash
# build-independent: render the front of the head and print the comparison table
set -e
cd "$(dirname "$0")/.."
T=$(mktemp -d)
ZC=1.47; OH=0.4
NODE_PATH=$(npm root -g) W=800 H=800 DPR=2 node blender/shot.cjs character.vrm $T "0,$ZC,5,0,$ZC,0:bg=ffffff&ortho=$OH" > /dev/null 2>&1
python3 blender/measure_render.py $T/0*.png blender/measure.json $ZC $OH > /dev/null
# full body, arms posed like the sheet (dropped shoulders, elbows out)
NODE_PATH=$(npm root -g) W=700 H=1000 DPR=1 node blender/shot.cjs character.vrm $T/body "0,0.8,5,0,0.8,0:bg=00ff00&ortho=1.75&armz=1.2&shz=0.2&elz=0.5" > /dev/null 2>&1
python3 blender/measure_render.py body $T/body/*.png blender/measure.json > /dev/null
python3 blender/compare.py
rm -rf "$T"
