"""E2 — does the cost model predict what the runtime does? Emulated cluster on one host.

Model: SmolLM2-135M shapes (random weights, fp32 on the host), plans from the planner for the
default 4-board cluster at Q8_0. Each stage is its own OS process connected over real TCP.
Each stage call is held to the board's time from the cost model (Q8_0 bytes / board bandwidth,
or FLOPs / board GFLOP/s for long prefills, plus the fixed per-call overhead); the host's real
numpy compute runs inside that time. Links are emulated as latency + bytes / rate. Everything is
slowed by a dilation factor D so that four 'boards' on two host cores do not slow each other
down; reported speeds are multiplied back by D.

What this tests is therefore not the boards' arithmetic (that is the bandwidth model, checked
against published llama.cpp numbers in the README) but everything around it: the pipeline
schedule, overlap of M sequences, real TCP between real processes, framing and Python overhead,
and that the pipeline's tokens equal the single-process tokens.
"""
import json
import pathlib
import sys
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbcllm.config import PRESETS, DTYPE_BYTES               # noqa: E402
from sbcllm.cluster import DEFAULT                            # noqa: E402
from sbcllm.planner import CostModel                          # noqa: E402
from sbcllm.profiler import matvec_bandwidth                  # noqa: E402
from sbcllm.runtime import launch_processes                   # noqa: E402
from sbcllm.model import Stage, random_weights, generate     # noqa: E402

MODEL, DTYPE, D, N_NEW, PROMPT = "smollm2-135m", "q8", 10.0, 16, 8
cfg = PRESETS[MODEL]
host_bw = float(np.median([matvec_bandwidth(mb=192)["gbs"] for _ in range(3)]))
print(f"host weight-streaming bandwidth (fp32 matvec): {host_bw:.1f} GB/s")
nodes = {n.name: n for n in DEFAULT.nodes}
rng = np.random.default_rng(5)
prompts = [list(rng.integers(0, cfg.vocab, PROMPT)) for _ in range(4)]

# reference tokens from one process
W = random_weights(cfg, seed=0)
ref = [generate([Stage(cfg, W, 0, cfg.n_layer, max_pos=256)], p, N_NEW, seq_id=i) for i, p in enumerate(prompts)]
del W


def emu_for(plan):
    out = []
    for i, (n, a, b) in enumerate(plan.stages):
        node = nodes[n]
        nxt = nodes[plan.stages[i + 1][0]] if i + 1 < len(plan.stages) else nodes[plan.stages[0][0]]
        head = b == cfg.n_layer
        nl = b - a
        sbytes = nl * (cm_ref.layer_bytes + cm_ref.kv_layer_bytes / cm_ref.seqs * 0.5) + (cm_ref.head_bytes if head else 0)
        sflops = nl * cm_ref.layer_flops + (cm_ref.head_flops if head else 0)
        out.append({"stage_bytes": sbytes, "stage_flops": sflops, "bw_gbs": node.mem_bw_gbs, "gflops": node.gflops,
                    "t_fixed": cm_ref.t_fixed,
                    "link_mbps": DEFAULT.link_mbps(node, nxt) if n != nxt.name else None,
                    "latency_ms": DEFAULT.link_latency_ms if n != nxt.name else 0.0, "dilation": D})
    return out


runs = []
for seqs in (1, 4):
    cm = CostModel(cfg, DEFAULT, dtype=DTYPE, ctx=PROMPT + N_NEW, seqs=seqs)
    cm_ref = cm
    plans = cm.baselines()[:1] + cm.baselines()[4:] + [cm.best("latency" if seqs == 1 else "throughput")]
    for plan in plans:
        if not plan.mem_ok:
            continue
        procs, pipes, coord = launch_processes(cfg, [(a, b) for _, a, b in plan.stages], emu_for(plan), seed=0, max_pos=256)
        coord.generate([prompts[0]], 2)                                       # warm-up
        coord.reset([0])
        out, t_dec, t_pre = coord.generate(prompts[:seqs], N_NEW)
        coord.shutdown()
        stats = [p.recv() for p in pipes]
        hl = sum(st["host_limited"] for st in stats)
        calls = sum(st["calls"] for st in stats)
        for pr in procs:
            pr.join(timeout=5)
        tps = seqs * (N_NEW - 1) / t_dec * D
        exact = all(out[i] == ref[i] for i in range(seqs))
        row = {"plan": plan.label, "stages": plan.describe(), "seqs": seqs, "predicted_tps": plan.throughput_tps,
               "measured_tps": tps, "error_pct": 100 * (tps / plan.throughput_tps - 1), "tokens_exact": exact, "host_limited_calls": hl, "calls": calls,
               "stage_ms_pred": [1e3 * t for t in plan.stage_times]}
        runs.append(row)
        print(f"M={seqs} {plan.label:<42} {plan.describe():<60} pred {plan.throughput_tps:6.2f}  meas {tps:6.2f} tok/s "
              f"({row['error_pct']:+.1f} %)  exact={exact}  host-limited {hl}/{calls}", flush=True)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "emulated.json").write_text(json.dumps({"host_bw_gbs": host_bw, "dilation": D, "model": MODEL, "dtype": DTYPE,
                                                            "n_new": N_NEW, "prompt": PROMPT, "runs": runs}, indent=1))
