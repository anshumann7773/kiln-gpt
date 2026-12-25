#!/bin/bash
# One-time setup in a fresh Colab runtime (T4). About 15 minutes, mostly tokenizing.
set -e
pip -q install tiktoken regex
nvidia-smi --query-gpu=name,memory.total --format=csv
python prepare.py --shards ${SHARDS:-2} --threads 4
mkdir -p data_abl && ln -sf ../data/val.bin data_abl/val.bin && ln -sf ../data/train_00.bin data_abl/train_00.bin
