#!/bin/bash
# shot.sh out.png "cam:params" ...   -> tiled contact sheet. env W H DPR M
cd "$(dirname "$0")/.."; o=$1; shift; T=$(mktemp -d); i=0
for s in "$@"; do i=$((i+1)); ( mkdir $T/$i; NODE_PATH=$(npm root -g) node v2/shot.cjs ${M:-v2/character_v2.vrm} $T/$i "$s" 2>&1 | grep -v "VRM ok" ) & done; wait
python3 - "$T" "$o" $i <<'P'
import sys,glob
from PIL import Image
T,o,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); a=[Image.open(glob.glob(f'{T}/{k}/*.png')[0]).convert('RGB') for k in range(1,n+1)]
c=Image.new('RGB',(sum(i.width for i in a),max(i.height for i in a)),'white'); x=0
for i in a: c.paste(i,(x,0)); x+=i.width
c.save(o)
P
rm -rf $T
