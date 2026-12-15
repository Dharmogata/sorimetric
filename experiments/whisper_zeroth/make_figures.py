"""Figures for the Whisper / Zeroth-Korean experiment (README).

Usage: python make_figures.py   (run from this directory; reads results/, writes figures/)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sorimetric.errors import CATEGORIES, analyze
from sorimetric.metrics import score
from sorimetric.stats import bootstrap_ci

R, F = Path("results"), Path("figures")
F.mkdir(exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def rd(p: Path) -> dict[str, str]:
    return dict(l.rstrip("\n").split("\t", 1) for l in p.read_text(encoding="utf-8").splitlines())


ref = rd(R / "test_ref.tsv")
ids = list(ref)
refs = [ref[i] for i in ids]


def hyps(name: str) -> list[str]:
    h = rd(R / f"{name}.tsv")
    return [h[i] for i in ids]


# ---------------------------------------------------------------- 1. CER + CI
systems = [
    ("whisper-small, greedy", "whisper-small_beam1", BLUE),
    ("whisper-small, 8-bit, greedy", "whisper-small_int8_beam1", BLUE),
    ("whisper-small, beam 5", "whisper-small_beam5", BLUE),
    ("fine-tuned, greedy", "ft-small_beam1", ORANGE),
    ("fine-tuned, 8-bit, greedy", "ft-small_int8_beam1", ORANGE),
    ("fine-tuned, beam 5", "ft-small_beam5", ORANGE),
    ("fine-tuned, beam 5 + LM", "ft-small_beam5_lm", ORANGE),
]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for y, (label, name, c) in enumerate(reversed(systems)):
    rate, lo, hi = bootstrap_ci(score(refs, hyps(name), ids=ids), "char", n=2000)
    ax.plot([lo * 100, hi * 100], [y, y], color=c, lw=2, solid_capstyle="round")
    ax.plot(rate * 100, y, "o", ms=8, color=c, mec=SURFACE, mew=2)
    ax.text(hi * 100 + 0.12, y, f"{rate * 100:.2f}%", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(systems)), [s[0] for s in reversed(systems)])
ax.set_xlabel("character error rate, % (dot = corpus CER, bar = 95% bootstrap CI)")
ax.grid(axis="y", visible=False)
ax.set_xlim(4.5, 11)
ax.plot([], [], "o", color=BLUE, label="pretrained")
ax.plot([], [], "o", color=ORANGE, label="fine-tuned on Zeroth (leak-free)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9)
ax.set_title("Zeroth-Korean test CER (457 utterances, 10 unseen speakers)", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(F / "cer_by_system.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 2. error categories
base = analyze(refs, hyps("whisper-small_beam5")).categories
ft = analyze(refs, hyps("ft-small_beam5")).categories
cats = [c for c in CATEGORIES if base[c] or ft[c]]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
h = 0.38
for k, (cnt, c, lab) in enumerate([(base, BLUE, "whisper-small, beam 5"), (ft, ORANGE, "fine-tuned, beam 5")]):
    ys = [i + (h / 2 + 0.02) * (1 if k == 0 else -1) for i in range(len(cats))][::-1]
    vals = [cnt[c_] for c_ in cats]
    ax.barh(ys, vals, height=h, color=c, label=lab)
    for y, v in zip(ys, vals):
        ax.text(v + 4, y, str(v), va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(cats))[::-1], [c.replace("_", " ") for c in cats])
ax.set_xlabel("error regions on the test set (eojeol-level, sorimetric errors)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.set_title("Error types: number-format errors vanish after fine-tuning",
             loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(F / "error_categories.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 3. training curve
tr, dv = [], []
for line in (R / "finetune.log").read_text(encoding="utf-8").splitlines():
    m = re.match(r"step (\d+)/\d+ loss ([\d.]+)", line)
    if m:
        tr.append((int(m[1]), float(m[2])))
    m = re.match(r"step (\d+) dev_loss ([\d.]+)", line)
    if m:
        dv.append((int(m[1]), float(m[2])))
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.plot(*zip(*tr), color=BLUE, lw=2, label="train loss (mean of 50 steps)")
ax.plot(*zip(*dv), "o-", color=ORANGE, lw=2, ms=8, mec=SURFACE, mew=2,
        label="dev loss (held-out speakers and sentences)")
best = min(dv, key=lambda x: x[1])
ax.annotate(f"lowest dev loss {best[1]:.3f}\nat step {best[0]}", best, xytext=(best[0] + 120, 0.45),
            fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("training step (effective batch 16)")
ax.set_ylabel("cross-entropy")
ax.set_ylim(0, 0.7)
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.set_title("Fine-tuning whisper-small: dev loss stops improving after ~500 steps",
             loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(F / "training_curve.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 4. LM weight
rs = json.loads((R / "ft-small_rescore.json").read_text(encoding="utf-8"))
lam = sorted((float(k), v * 100) for k, v in rs["dev_cer_by_lambda"].items())
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(*zip(*lam), color=BLUE, lw=2)
ax.plot(*zip(*lam), "o", color=BLUE, ms=5, mec=SURFACE, mew=1.5)
chosen = rs["lambda"]
cy = dict(lam)[chosen]
ax.plot(chosen, cy, "o", ms=10, color=ORANGE, mec=SURFACE, mew=2)
ax.annotate(f"chosen on dev: λ = {chosen}\ndev CER {lam[0][1]:.2f}% → {cy:.2f}%", (chosen, cy),
            xytext=(chosen + 0.12, cy + 0.12), fontsize=9, color=INK2,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("LM weight λ in  score = AM + λ · LM  (λ = 0 is the plain beam 1-best)")
ax.set_ylabel("dev CER, %")
ax.set_title("N-best rescoring with the char 5-gram LM, tuned on dev only", loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(F / "lm_weight.png", dpi=160)
plt.close(fig)
print("wrote", sorted(p.name for p in F.glob("*.png")))
