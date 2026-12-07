"""Demo animation: four chats at once with SmolLM2-360M (Q4_0). Top: the Pi 4 alone decoding a
batch of 4. Bottom: the planner's 4-board pipeline, one chat per slot. Bars are the cost
model's stage times (checked against the TCP runtime in E2); the counters are tokens produced."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "results" / "planner.json").read_text())
BG, PANEL, TXT, MUT, GRID = "#0b1f17", "#0f2a1f", "#d8f5e5", "#7fb39a", "#1c4434"
COL = ["#22d3ee", "#a78bfa", "#a3e635", "#facc15"]
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "text.color": TXT,
                     "axes.labelcolor": TXT, "xtick.color": MUT, "ytick.color": MUT, "font.family": "DejaVu Sans Mono",
                     "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
r = P["models"]["smollm2-360m/q4"]["throughput"]
o, single = r["optimal"], r["pi4_batched"]
T_END = 1000.0                                                   # ms shown

# Pi 4 alone: one batched step after the other
t1 = single["stage_ms"][0]
pi_bars = [(k * t1, t1) for k in range(int(T_END // t1) + 1)]
# pipeline: event simulation, one chat per slot
st, hop, names = o["stage_ms"], o["hop_ms"], [s[0] for s in o["split"]]
S = len(st)
free = [0.0] * S
ready = [0.0] * 4
pipe_bars, tokens = [], []
while min(ready) < T_END:
    mb = int(np.argmin(ready))
    t = ready[mb]
    for s in range(S):
        t0 = max(t, free[s])
        pipe_bars.append((s, t0, st[s], mb))
        free[s] = t0 + st[s]
        t = free[s] + hop[s]
    tokens.append(t)
    ready[mb] = t

out = ROOT / "results" / "frames"
out.mkdir(parents=True, exist_ok=True)
for f in out.glob("*.png"):
    f.unlink()
frames = np.linspace(20, T_END, 40)
for i, now in enumerate(frames):
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"height_ratios": [1, 3.2]}, sharex=True)
    for (t0, d) in pi_bars:
        if t0 < now:
            ax[0].barh(0, min(d, now - t0), left=t0, color="#e11d48", edgecolor=PANEL, height=0.6)
    n_pi = 4 * sum(1 for (t0, d) in pi_bars if t0 + d <= now)
    ax[0].set_yticks([0], ["rpi4  L0–31\nbatch of 4"])
    ax[0].set_title(f"Pi 4 alone: {n_pi:3d} tokens", loc="left", fontsize=10, color="#e11d48")
    for s, t0, d, mb in pipe_bars:
        if t0 < now:
            ax[1].barh(s, min(d, now - t0), left=t0, color=COL[mb], edgecolor=PANEL, height=0.62)
    n_pp = sum(1 for t in tokens if t <= now)
    ax[1].set_yticks(range(S), [f"{n}  L{a}–{b - 1}" for n, a, b in o["split"]])
    ax[1].invert_yaxis()
    ax[1].set_title(f"4-board pipeline (exact plan): {n_pp:3d} tokens", loc="left", fontsize=10, color="#a3e635")
    ax[1].axvline(now, color=MUT, lw=0.8)
    ax[0].axvline(now, color=MUT, lw=0.8)
    ax[1].set_xlim(0, T_END); ax[1].set_xlabel("time (ms)")
    fig.suptitle("Four chats at once, SmolLM2-360M Q4_0 — colours are the four chats", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"f{i:03d}.png", dpi=85)
    plt.close(fig)
fr = [Image.open(f).convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=48) for f in sorted(out.glob("*.png"))]
fr = fr + [fr[-1]] * 10
gif = ROOT / "assets" / "demo.gif"
fr[0].save(gif, save_all=True, append_images=fr[1:], duration=120, loop=0, optimize=True)
print(gif, len(fr), gif.stat().st_size // 1024, "KB")
