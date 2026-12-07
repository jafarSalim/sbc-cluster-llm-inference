"""Command line.

  python -m sbcllm plan     --model llama3.2-3b --dtype q4 [--cluster cluster.json] [--seqs 4]
  python -m sbcllm profile                                  # on each board: bandwidth, GFLOP/s, free RAM
  python -m sbcllm worker   --ckpt model.safetensors --model smollm2-135m --layers 0:20 --port 9000
                            [--next HOST:PORT]              # last stage: --next is the coordinator
  python -m sbcllm run      --model smollm2-135m --first HOST:PORT --listen 9100 --prompt-ids 1,2,3 --n 32
  python -m sbcllm demo     [--model smollm2-135m] [--plan "0:20,20:30"]   # all stages on this machine
"""
import argparse
import json
import sys
import time
import numpy as np
from .config import PRESETS
from .cluster import DEFAULT, Cluster
from .planner import CostModel


def _hp(s):
    h, p = s.rsplit(":", 1)
    return h, int(p)


def cmd_plan(a):
    cfg = PRESETS[a.model]
    cl = Cluster.load(a.cluster) if a.cluster else DEFAULT
    cm = CostModel(cfg, cl, a.dtype, a.ctx, a.seqs)
    rows = cm.baselines()
    obj = "latency" if a.seqs == 1 else "throughput"
    best = cm.best(obj, batches=None if a.seqs == 1 else [b for b in (1, 2, 4, 8) if a.seqs % b == 0])
    if best:
        rows.append(best)
    print(f"{cfg.name}  {a.dtype}  ctx {a.ctx}  {a.seqs} sequence(s)  ({cfg.total_params() / 1e9:.2f} B parameters)\n")
    for p in rows:
        mem = "  ".join(f"{m:5.0f}" for m in p.mem_mb)
        print(f"{p.label:<46} {p.throughput_tps:7.2f} tok/s  {'ok ' if p.mem_ok else 'OOM'}  {p.describe()}   MB: {mem}")
    if best:
        print(f"\nllama.cpp: --tensor-split {best.tensor_split(cfg)}   (device order: {', '.join(n for n, _, _ in best.stages)})")
        print("this runtime: start the workers with --layers " + " / ".join(f"{n} {a_}:{b}" for n, a_, b in best.stages))
    else:
        print("\nthe model does not fit this cluster at this precision")


def cmd_profile(a):
    from .profiler import profile
    print(json.dumps(profile(), indent=1))


def cmd_worker(a):
    from .weights import load_stage
    from .model import Stage
    from .runtime import Worker
    cfg = PRESETS[a.model]
    first, last = map(int, a.layers.split(":"))
    st = Stage(cfg, load_stage(a.ckpt, cfg, first, last), first, last, max_pos=a.max_pos)
    w = Worker(st, "0.0.0.0", a.port)
    print(f"stage {first}:{last} listening on :{w.port}; connecting to {a.next} ...", flush=True)
    while True:
        try:
            w.connect_downstream(_hp(a.next))
            break
        except OSError:
            time.sleep(1)
    w.start()
    w.join()


def cmd_run(a):
    from .runtime import Coordinator
    cfg = PRESETS[a.model]
    c = Coordinator(_hp(a.first), cfg.d_model)
    c.back.close()
    import socket
    c.back = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c.back.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    c.back.bind(("0.0.0.0", a.listen))
    c.back.listen(1)
    c.connect()
    c.accept_last()
    prompt = [int(t) for t in a.prompt_ids.split(",")]
    out, t_dec, t_pre = c.generate([prompt], a.n)
    print(json.dumps({"tokens": out[0], "prefill_s": t_pre, "decode_tok_s": (a.n - 1) / t_dec}))
    c.shutdown()


def cmd_demo(a):
    from .model import Stage, random_weights, generate
    from .runtime import launch_local
    cfg = PRESETS[a.model]
    bounds = [tuple(map(int, s.split(":"))) for s in a.plan.split(",")] if a.plan else [(0, cfg.n_layer)]
    W = random_weights(cfg, 0)
    stages = [Stage(cfg, W, f, l, max_pos=256) for f, l in bounds]
    workers, coord = launch_local(stages)
    prompt = list(range(1, 9))
    out, t_dec, _ = coord.generate([prompt], a.n)
    ref = generate([Stage(cfg, W, 0, cfg.n_layer, max_pos=256)], prompt, a.n)
    print(f"{len(stages)} stage(s) over TCP: {out[0]}")
    print(f"one process          : {ref}")
    print("identical" if out[0] == ref else "DIFFERENT", f"- {(a.n - 1) / t_dec:.1f} tok/s on this host")
    coord.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sbcllm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--model", default="llama3.2-3b", choices=PRESETS)
    p.add_argument("--dtype", default="q4", choices=["fp32", "fp16", "q8", "q4"]); p.add_argument("--cluster")
    p.add_argument("--ctx", type=int, default=1024); p.add_argument("--seqs", type=int, default=1)
    p.set_defaults(f=cmd_plan)
    p = sub.add_parser("profile"); p.set_defaults(f=cmd_profile)
    p = sub.add_parser("worker"); p.add_argument("--ckpt", required=True); p.add_argument("--model", required=True, choices=PRESETS)
    p.add_argument("--layers", required=True); p.add_argument("--port", type=int, default=9000); p.add_argument("--next", required=True)
    p.add_argument("--max-pos", type=int, default=2048); p.set_defaults(f=cmd_worker)
    p = sub.add_parser("run"); p.add_argument("--model", required=True, choices=PRESETS); p.add_argument("--first", required=True)
    p.add_argument("--listen", type=int, default=9100); p.add_argument("--prompt-ids", required=True); p.add_argument("--n", type=int, default=32)
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("demo"); p.add_argument("--model", default="smollm2-135m", choices=PRESETS); p.add_argument("--plan")
    p.add_argument("--n", type=int, default=12); p.set_defaults(f=cmd_demo)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
