"""E1 — what does the cluster buy, model by model? Exact plans vs the usual splits.

For every preset (real model shapes) at Q8_0 and Q4_0, context 1024:
  latency     (one chat, M = 1): every single board, three common splits (equal layers,
              proportional to free RAM = llama.cpp RPC's default, proportional to bandwidth) and
              the exact optimum.
  throughput  (M = 4 concurrent chats): the Pi 4 alone with batched decoding, the common splits
              (one sequence per slot) and the exact optimum over micro-batch sizes 1, 2, 4.
Plus: scale-out (adding boards one at a time), the Pi 4's RAM size, and a sanity check of the
bandwidth model against a published llama.cpp result on a Pi 4.
"""
import json, pathlib, sys, time, dataclasses
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sbcllm.config import PRESETS                    # noqa: E402
from sbcllm.cluster import DEFAULT, Cluster, Node   # noqa: E402
from sbcllm.planner import CostModel                 # noqa: E402

MODELS = [m for m in PRESETS if m != "tiny-test"]
CTX = 1024


def pdict(p):
    if p is None:
        return None
    return {"label": p.label, "stages": p.describe(), "tps": p.throughput_tps, "latency_s": p.latency_s,
            "mem_ok": p.mem_ok, "stage_ms": [1e3 * t for t in p.stage_times], "hop_ms": [1e3 * t for t in p.hop_times],
            "mem_mb": p.mem_mb, "batch": getattr(p, "batch", 1), "split": [list(s) for s in p.stages]}


out = {"cluster": json.loads(DEFAULT.to_json()), "ctx": CTX, "models": {}}
t_search = []
for m in MODELS:
    cfg = PRESETS[m]
    for dt in ("q8", "q4"):
        r = {"params_b": cfg.total_params() / 1e9}
        cm = CostModel(cfg, DEFAULT, dt, CTX, 1)
        r["latency"] = {"baselines": [pdict(p) for p in cm.baselines()]}
        t0 = time.time()
        r["latency"]["optimal"] = pdict(cm.best("latency"))
        t_search.append(time.time() - t0)
        cm4 = CostModel(cfg, DEFAULT, dt, CTX, 4, batch=1)
        single = CostModel(cfg, DEFAULT, dt, CTX, 4, batch=4).evaluate([("rpi4", 0, cfg.n_layer)], "Pi 4 alone, batched (4)")
        r["throughput"] = {"pi4_batched": pdict(single), "baselines": [pdict(p) for p in cm4.baselines()[4:]],
                           "optimal": pdict(cm4.best("throughput", batches=[1, 2, 4]))}
        out["models"][f"{m}/{dt}"] = r
        lo = r["latency"]["optimal"]
        print(f"{m:15s} {dt}  latency-opt {lo['tps'] if lo else 0:6.2f} tok/s {lo['stages'] if lo else 'does not fit':55s}"
              f" | thr-opt {r['throughput']['optimal']['tps'] if r['throughput']['optimal'] else 0:6.2f}", flush=True)
out["search_seconds_max"] = max(t_search)

# scale-out: boards added one at a time
scale = {}
for m, dt in (("qwen2.5-1.5b", "q8"), ("llama3.2-3b", "q4"), ("qwen2.5-0.5b", "q8")):
    cfg = PRESETS[m]
    rows = []
    for k in range(1, 5):
        cl = Cluster(DEFAULT.nodes[:k], DEFAULT.link_latency_ms, DEFAULT.switch_mbps)
        lat = CostModel(cfg, cl, dt, CTX, 1).best("latency")
        thr = CostModel(cfg, cl, dt, CTX, 4).best("throughput", batches=[1, 2, 4])
        rows.append({"boards": [n.name for n in cl.nodes], "latency": pdict(lat), "throughput": pdict(thr)})
    scale[f"{m}/{dt}"] = rows
out["scale_out"] = scale

# the Pi 4's RAM: which models need the cluster at all?
ram = {}
for gb in (1, 2, 4, 8):
    nodes = [dataclasses.replace(n) for n in DEFAULT.nodes]
    nodes[0].ram_mb = gb * 1024
    cl = Cluster(nodes, DEFAULT.link_latency_ms, DEFAULT.switch_mbps)
    row = {}
    for m in MODELS:
        for dt in ("q8", "q4"):
            cfg = PRESETS[m]
            alone = CostModel(cfg, cl, dt, CTX, 1).evaluate([("rpi4", 0, cfg.n_layer)])
            best = CostModel(cfg, cl, dt, CTX, 1).best("latency")
            row[f"{m}/{dt}"] = {"pi4_alone_fits": alone.mem_ok, "cluster_fits": best is not None,
                                "best_tps": best.throughput_tps if best else None,
                                "boards_used": len(best.stages) if best else 0}
    ram[f"{gb}GB"] = row
out["pi4_ram"] = ram

# sanity check against a published Pi 4 llama.cpp number (Llama-3.2-1B INT8: 2.72 tok/s, ICCV 2025
# workshop supplement, Yoon et al., Table 3)
cfg = PRESETS["llama3.2-1b"]
p = CostModel(cfg, DEFAULT, "q8", 128, 1).evaluate([("rpi4", 0, cfg.n_layer)])
cm = CostModel(cfg, DEFAULT, "q8", 128, 1)
bytes_tok = cfg.n_layer * cm.layer_bytes + cm.head_bytes
out["sanity_pi4_llama32_1b_q8"] = {"predicted_tps": p.throughput_tps, "published_tps": 2.72,
                                   "bytes_per_token_gb": bytes_tok / 1e9,
                                   "implied_bandwidth_gbs": bytes_tok * 2.72 / 1e9}
print("sanity:", out["sanity_pi4_llama32_1b_q8"])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "planner.json").write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
