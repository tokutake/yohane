#!/bin/bash
# standard look: front / side / back / 3-4
W=${W:-520} H=${H:-900} ./shot.sh $1 "0,${2:-0.83},5,0,${2:-0.83},0:ortho=${3:-1.7}&pose=design" "5,${2:-0.83},0,0,${2:-0.83},0:ortho=${3:-1.7}&pose=design" "0,${2:-0.83},-5,0,${2:-0.83},0:ortho=${3:-1.7}&pose=design" "3,${2:-0.83},4,0,${2:-0.83},0:ortho=${3:-1.7}&pose=design"
