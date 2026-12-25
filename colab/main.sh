#!/bin/bash
# The main run: pre-train Kiln, then chat-tune it, then measure everything.
set -e
L=${L:-8}; D=${D:-512}; H=${H:-8}; TOKENS=${TOKENS:-1e9}
python train.py --preset modern --n-layer $L --n-embd $D --n-head $H --tokens $TOKENS --out runs/main --eval-every 250 --resume
