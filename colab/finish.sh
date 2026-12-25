#!/bin/bash
# After the main run: chat tuning, evaluation, export for the browser.
set -e
python sft.py --base runs/main/model.pt --out runs/chat
python evaluate.py --model runs/main/model.pt --out results/kiln_base.json
python evaluate.py --model runs/chat/model.pt --out results/kiln_chat.json
python export.py --model runs/chat/model.pt --out web/kiln.bin --check
python tools/compare_tokenizers.py
python tools/ablation_table.py
