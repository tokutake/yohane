#!/bin/bash
# landmark comparison of v2 with the reference sheet (same table as blender/measure_all.sh)
set -e; cd "$(dirname "$0")/.."; T=$(mktemp -d); python3 v2/measure.py; export NODE_PATH=$(npm root -g)
W=800 H=800 DPR=2 node v2/shot.cjs v2/character_v2.vrm $T/h "0,1.47,5,0,1.47,0:bg=ffffff&ortho=0.4&pose=design" >/dev/null 2>&1 &
W=700 H=1000 DPR=1 node v2/shot.cjs v2/character_v2.vrm $T/b "0,0.8,5,0,0.8,0:bg=00ff00&ortho=1.75&pose=design" >/dev/null 2>&1 & wait
python3 blender/measure_render.py $T/h/*.png v2/measure.json 1.47 0.4 >/dev/null; python3 blender/measure_render.py body $T/b/*.png v2/measure.json >/dev/null; python3 blender/compare.py v2/measure.json; rm -rf "$T"
