#!/bin/bash
# The upgrade ladder: start from the GPT-2 design of the video and add one
# change at a time. Same model size, same data, same number of tokens.
# Results: runs/abl_*/log.jsonl; tools/ablation_table.py makes the table.
set -e
S="--n-layer 6 --n-embd 384 --n-head 6 --tokens ${TOKENS:-1e8} --data ${DATA:-data_abl} --eval-every 100"
G="--preset gpt2"
python train.py $G $S --out runs/abl_0_gpt2                                   # the video's GPT-2 (lr 6e-4)
python train.py $G $S --lr 1.8e-3 --out runs/abl_0b_gpt2_lr3x                 # same, 3x learning rate (fair baseline)
python train.py $G $S --rope --out runs/abl_1_rope                            # + rotary positions
python train.py $G $S --rope --rmsnorm --qk-norm --out runs/abl_2_norms       # + RMSNorm, normalised q/k
python train.py $G $S --rope --rmsnorm --qk-norm --relu2 --out runs/abl_3_relu2   # + squared ReLU
python train.py $G $S --rope --rmsnorm --qk-norm --relu2 --no-tied --softcap 15 --out runs/abl_4_untied  # + own output table (own lrs), zero-init, capped logits
python train.py --preset modern $S --out runs/abl_5_muon                      # + Muon and warm-down = the modern design
