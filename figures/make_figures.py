"""Figures from results/planner.json and results/emulated.json."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "results" / "planner.json").read_text())
E = json.loads((ROOT / "results" / "emulated.json").read_text())
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

BG, PANEL, TXT, MUT, GRID = "#0b1f17", "#0f2a1f", "#d8f5e5", "#7fb39a", "#1c4434"
RASP, PINK, ORNG, LIME, CYAN, YEL, VIO = "#e11d48", "#f472b6", "#fb923c", "#a3e635", "#22d3ee", "#facc15", "#a78bfa"
BOARD = {"rpi4": RASP, "rpi3b": PINK, "opi0-a": ORNG, "opi0-b": YEL}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID, "axes.labelcolor": TXT,
                     "xtick.color": MUT, "ytick.color": MUT, "text.color": TXT, "axes.grid": True, "grid.color": GRID,
                     "font.family": "DejaVu Sans Mono", "font.size": 9.5, "axes.titleweight": "bold",
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
MODELS = ["smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "llama3.2-1b", "qwen2.5-1.5b", "qwen2.5-3b", "llama3.2-3b"]
SHORT = {"smollm2-135m": "SmolLM2\n135M", "smollm2-360m": "SmolLM2\n360M", "qwen2.5-0.5b": "Qwen2.5\n0.5B",
         "tinyllama-1.1b": "TinyLlama\n1.1B", "llama3.2-1b": "Llama3.2\n1B", "qwen2.5-1.5b": "Qwen2.5\n1.5B",
         "qwen2.5-3b": "Qwen2.5\n3B", "llama3.2-3b": "Llama3.2\n3B"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def val(p):
    return p["tps"] if (p and p["mem_ok"]) else 0.0


def bar_oom(ax, x, h, w, color, label=None):
    if h > 0:
        ax.bar(x, h, w, color=color, label=label)
    else:
        ax.bar(x, 0, w, color=color, label=label)
        ax.text(x, 0.02, "×", ha="center", va="bottom", color=color, fontsize=13, fontweight="bold",
                transform=ax.get_xaxis_transform())


# --------------------------------------------------------------------- F1 latency per model
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
for ax, dt in zip(axs, ("q8", "q4")):
    x = np.arange(len(MODELS))
    for i, m in enumerate(MODELS):
        r = P["models"][f"{m}/{dt}"]["latency"]
        bl = {b["label"]: b for b in r["baselines"]}
        bar_oom(ax, i - 0.27, val(bl["single board: rpi4"]), 0.18, RASP, "Raspberry Pi 4 alone" if i == 0 else None)
        bar_oom(ax, i - 0.09, val(bl["equal layers, all boards"]), 0.18, "#3f6b58", "equal layers, 4 boards" if i == 0 else None)
        bar_oom(ax, i + 0.09, val(bl["by free memory (llama.cpp-style default)"]), 0.18, ORNG, "split by free memory" if i == 0 else None)
        bar_oom(ax, i + 0.27, val(r["optimal"]), 0.18, LIME, "exact optimum" if i == 0 else None)
        if r["optimal"] and len(r["optimal"]["split"]) > 1:
            ax.text(i + 0.27, val(r["optimal"]) + 0.6, f"{len(r['optimal']['split'])} boards", ha="center", fontsize=7.5, color=LIME)
    ax.set_xticks(x, [SHORT[m] for m in MODELS], fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(0.1, 60)
    ax.set_title(f"one chat (M = 1), {dt.upper()}_0 weights")
axs[0].set_ylabel("tokens / s (× = does not fit in RAM)")
axs[0].legend(fontsize=8.5, loc="upper right")
save(fig, "fig_latency.png")

# --------------------------------------------------------------------- F2 throughput per model
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
for ax, dt in zip(axs, ("q8", "q4")):
    for i, m in enumerate(MODELS):
        r = P["models"][f"{m}/{dt}"]["throughput"]
        bl = {b["label"]: b for b in r["baselines"]}
        bar_oom(ax, i - 0.27, val(r["pi4_batched"]), 0.18, RASP, "Pi 4 alone, batch of 4" if i == 0 else None)
        bar_oom(ax, i - 0.09, val(bl["equal layers, all boards"]), 0.18, "#3f6b58", "equal layers, 4 boards" if i == 0 else None)
        bar_oom(ax, i + 0.09, val(bl["by free memory (llama.cpp-style default)"]), 0.18, ORNG, "split by free memory" if i == 0 else None)
        o = r["optimal"]
        bar_oom(ax, i + 0.27, val(o), 0.18, LIME, "exact optimum (micro-batch 1, 2 or 4)" if i == 0 else None)
        if o and val(r["pi4_batched"]) > 0:
            ax.text(i + 0.27, val(o) * 1.12, f"×{val(o) / val(r['pi4_batched']):.2f}", ha="center", fontsize=7.5, color=LIME)
    ax.set_xticks(np.arange(len(MODELS)), [SHORT[m] for m in MODELS], fontsize=8)
    ax.set_yscale("log"); ax.set_ylim(0.3, 120)
    ax.set_title(f"four chats at once (M = 4), {dt.upper()}_0 weights")
axs[0].set_ylabel("total tokens / s (× = does not fit)")
axs[0].legend(fontsize=8.5, loc="upper right")
save(fig, "fig_throughput.png")

# --------------------------------------------------------------------- F3 memory of the llama-3B plans
r = P["models"]["llama3.2-3b/q4"]["latency"]
cands = [b for b in r["baselines"] if b["label"] in ("equal layers, all boards", "by free memory (llama.cpp-style default)")] + [r["optimal"]]
usable = {n["name"]: (n["ram_mb"] - n["reserved_mb"]) for n in P["cluster"]["nodes"]}
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, p in zip(axs, cands):
    names = [s[0] for s in p["split"]]
    for j, (n, mb) in enumerate(zip(names, p["mem_mb"])):
        over = mb > usable[n]
        ax.bar(j, usable[n], 0.6, color="none", edgecolor=MUT, ls="--")
        if over:
            ax.bar(j, mb, 0.42, color="#3a0d18", edgecolor=RASP, hatch="///")
        else:
            ax.bar(j, mb, 0.42, color=BOARD[n])
        ax.text(j, mb + 40, f"{mb:.0f} MB" + ("\nOOM" if over else ""), ha="center", fontsize=8, color=RASP if over else TXT)
        ax.text(j, -230, f"{n}\nL{p['split'][j][1]}–{p['split'][j][2] - 1}", ha="center", fontsize=8, color=MUT)
    ax.set_xticks([]); ax.set_ylim(-320, 2200)
    ax.set_title(p["label"].replace(" (llama.cpp-style default)", "") + f"\n{'%.2f tok/s' % p['tps'] if p['mem_ok'] else 'does not run'}",
                 fontsize=9.5, color=LIME if p["mem_ok"] else RASP)
axs[0].set_ylabel("weights + KV cache per board (MB)\n(dashed: usable RAM)")
fig.suptitle("Llama-3.2-3B at Q4_0 does not fit the 2 GB Pi 4; two of the common splits do not fit the cluster either",
             fontsize=11, fontweight="bold", y=1.1)
save(fig, "fig_memory.png")

# --------------------------------------------------------------------- F4 pipeline timeline
key = "smollm2-360m/q4"
o = P["models"][key]["throughput"]["optimal"]
st_ms, hop_ms, names = o["stage_ms"], o["hop_ms"], [s[0] for s in o["split"]]
S, Mb = len(st_ms), 4 // o["batch"]
free = [0.0] * S
ready = [0.0] * Mb
fig, ax = plt.subplots(figsize=(13, 3.6))
cols = [CYAN, VIO, LIME, YEL]
for rnd in range(4):
    for mb in range(Mb):
        t = ready[mb]
        for s in range(S):
            t0 = max(t, free[s])
            ax.barh(s, st_ms[s], left=t0, color=cols[mb], edgecolor=PANEL, height=0.62)
            ax.text(t0 + st_ms[s] / 2, s, f"{mb + 1}", ha="center", va="center", fontsize=7.5, color=BG, fontweight="bold")
            free[s] = t0 + st_ms[s]
            t = free[s] + hop_ms[s]
        ready[mb] = t
ax.set_yticks(range(S), [f"{n}  L{a}–{b - 1}" for n, a, b in o["split"]])
ax.invert_yaxis(); ax.set_xlabel("time (ms)")
ax.set_title(f"SmolLM2-360M Q4_0, four chats in flight: every board busy, {o['tps']:.1f} tok/s "
             f"(Pi 4 alone with a batch of 4: {P['models'][key]['throughput']['pi4_batched']['tps']:.1f})")
save(fig, "fig_timeline.png")

# --------------------------------------------------------------------- F5 emulation
fig, ax = plt.subplots(figsize=(7.6, 5.6))
mx = 0
for r in E["runs"]:
    c = LIME if "optimal" in r["plan"] else (RASP if "single" in r["plan"] else ORNG)
    mk = "o" if r["seqs"] == 1 else "s"
    ax.plot(r["predicted_tps"], r["measured_tps"], mk, color=c, ms=9, mec=BG)
    mx = max(mx, r["predicted_tps"], r["measured_tps"])
ax.plot([0, mx * 1.1], [0, mx * 1.1], color=MUT, lw=1, ls="--")
ax.set_xlabel("predicted by the cost model (tok/s)"); ax.set_ylabel("measured: 4 processes over TCP (tok/s)")
errs = [abs(r["error_pct"]) for r in E["runs"]]
ax.set_title(f"Runtime vs model: max error {max(errs):.1f} %, tokens identical in {sum(r['tokens_exact'] for r in E['runs'])}/{len(E['runs'])}",
             fontsize=10)
ax.legend(handles=[Patch(color=RASP, label="Pi 4 alone"), Patch(color=ORNG, label="common splits"),
                   Patch(color=LIME, label="exact optimum"),
                   plt.Line2D([], [], marker="o", ls="", color=MUT, label="M = 1"),
                   plt.Line2D([], [], marker="s", ls="", color=MUT, label="M = 4")], fontsize=8.5, loc="upper left")
save(fig, "fig_emulation.png")

# --------------------------------------------------------------------- F6 scale-out
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
labels = ["Pi 4", "+ Pi 3B", "+ OPi Zero", "+ OPi Zero"]
for (k, rows), c in zip(P["scale_out"].items(), (CYAN, LIME, ORNG)):
    axs[0].plot(range(1, 5), [r["latency"]["tps"] if r["latency"] else np.nan for r in rows], "o-", color=c, lw=2, label=k)
    axs[1].plot(range(1, 5), [r["throughput"]["tps"] if r["throughput"] else np.nan for r in rows], "o-", color=c, lw=2, label=k)
for ax, t in zip(axs, ("one chat: boards beyond the Pi 4 only add hops", "four chats: each board adds throughput, with diminishing returns")):
    ax.set_xticks(range(1, 5), labels); ax.set_title(t, fontsize=10); ax.set_yscale("log")
axs[0].set_ylabel("tokens / s"); axs[0].legend(fontsize=8.5)
save(fig, "fig_scaleout.png")

# --------------------------------------------------------------------- F7 Pi 4 RAM
rams = ["1GB", "2GB", "4GB", "8GB"]
keys = [f"{m}/{d}" for m in MODELS for d in ("q4", "q8")]
Z = np.zeros((len(keys), len(rams)))
for j, g in enumerate(rams):
    for i, k in enumerate(keys):
        v = P["pi4_ram"][g][k]
        Z[i, j] = 0 if v["pi4_alone_fits"] else (1 if v["cluster_fits"] else 2)
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.imshow(Z, cmap=ListedColormap([LIME, ORNG, RASP]), aspect="auto", vmin=0, vmax=2)
ax.set_xticks(range(4), [f"Pi 4 {g}" for g in rams]); ax.set_yticks(range(len(keys)), [k.replace("/", "  ") for k in keys], fontsize=8)
ax.grid(False)
for i in range(len(keys)):
    for j in range(4):
        ax.text(j, i, ["Pi 4", "cluster", "—"][int(Z[i, j])], ha="center", va="center", fontsize=7.5, color=BG)
ax.set_title("Who runs it? (Pi 3B 1 GB + 2 × Orange Pi Zero 512 MB)", fontsize=10)
save(fig, "fig_ram.png")
print("figures written")
