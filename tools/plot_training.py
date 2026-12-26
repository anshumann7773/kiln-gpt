"""Chart of the main run: validation bits per byte against training tokens,
with GPT-2 small's score on the same text as a reference line if given.

  python tools/plot_training.py --run runs/main --out docs/training.svg
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/main")
p.add_argument("--out", default="docs/training.svg")
a = p.parse_args()
log = [json.loads(l) for l in open(Path(a.run) / "log.jsonl")]
log = [r for r in log if r["step"] > 0]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot([r["tokens"] / 1e9 for r in log], [r["bpb"] for r in log], color="#e8700f", lw=2)
ax.set_xlabel("training tokens (billions)")
ax.set_ylabel("validation bits per byte")
ax.grid(alpha=0.25)
last = log[-1]
ax.annotate(f"{last['bpb']:.3f} after {last['time'] / 3600:.1f} h on one T4", (last["tokens"] / 1e9, last["bpb"]),
            xytext=(-200, 120), textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#888"))
fig.tight_layout()
fig.savefig(a.out)
print("wrote", a.out)
