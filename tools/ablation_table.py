"""Table and chart of the upgrade ladder (runs/abl_*), for the README.

  python tools/ablation_table.py --runs runs --out docs
"""

import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--out", default="docs")
a = p.parse_args()

NAMES = {
    "abl_0_gpt2": "GPT-2 design from the video (lr 6e-4)",
    "abl_0b_gpt2_lr3x": "same, 3x learning rate",
    "abl_1_rope": "+ rotary positions",
    "abl_2_norms": "+ RMSNorm, normalised queries and keys",
    "abl_3_relu2": "+ squared ReLU",
    "abl_4_untied": "+ separate output table, zero-init, capped logits",
    "abl_5_muon": "+ Muon optimiser, warm-down = Kiln's design",
}
rows = []
for d in sorted(Path(a.runs).glob("abl_*")):
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    rows.append((d.name, log))
base = min(log[-1]["bpb"] for n, log in rows if n.startswith("abl_0"))
lines = ["| Step | Validation bits per byte | vs best GPT-2 run | Minutes on T4 |", "|---|---:|---:|---:|"]
res = {}
for n, log in rows:
    last = log[-1]
    res[n] = dict(bpb=last["bpb"], minutes=last["time"] / 60, tokens=last["tokens"])
    lines.append(f"| {NAMES.get(n, n)} | {last['bpb']:.4f} | {100 * (last['bpb'] / base - 1):+.1f}% | {last['time'] / 60:.0f} |")
Path(a.out).mkdir(exist_ok=True, parents=True)
(Path(a.out) / "ablations.md").write_text("\n".join(lines) + "\n")
Path("results").mkdir(exist_ok=True)
Path("results/ablations.json").write_text(json.dumps(res, indent=1))
print("\n".join(lines))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 4.6))
cmap = plt.get_cmap("inferno")
for k, (n, log) in enumerate(rows):
    x = [r["tokens"] / 1e6 for r in log if r["step"] > 0]
    y = [r["bpb"] for r in log if r["step"] > 0]
    ax.plot(x, y, color=cmap(0.15 + 0.7 * k / max(1, len(rows) - 1)), lw=2 if n == "abl_5_muon" else 1.4, label=NAMES.get(n, n))
ax.set_xlabel("training tokens (millions)")
ax.set_ylabel("validation bits per byte (lower is better)")
lo = min(min(r["bpb"] for r in log) for _, log in rows)
ax.set_ylim(lo - 0.02, lo + 0.45)
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(Path(a.out) / "ablations.svg")
print("wrote", Path(a.out) / "ablations.svg")
