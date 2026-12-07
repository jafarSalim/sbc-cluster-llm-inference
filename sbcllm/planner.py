"""Cost model and exact planner for pipeline-parallel decoding on a heterogeneous cluster.

A plan = an ordered list of (node, first_layer, last_layer). The first stage also does the
token-embedding lookup (read from a memory-mapped file: no RAM, negligible time); the last stage
holds the final norm + LM head (vocab x d weights, streamed every token) and samples the next
token, which it sends back to the first stage.

Per token, stage s on node n costs
    t_s = max(bytes_s / bw_n, flops_s / flops_n) + t_fixed
(decode reads every weight once per token, so it is bandwidth-bound on these boards), and each
hop costs latency + payload / link rate (payload: d_model float32 activations, or 4 bytes for the
token on the way back).

Objectives
  latency     one sequence: seconds per token = sum of stages + sum of hops
  throughput  M sequences decoded concurrently, in micro-batches of b sequences (M/b micro-batches
              in flight). A stage processes a micro-batch with one pass over its weights:
                  t_s(b) = max((weight bytes + b * KV bytes) / bw, b * flops / FLOP/s) + t_fixed
              tokens/s = M / max(sum_s t_s(b) + sum(hops), (M/b) * max_s t_s(b))
              b = M is plain batched decoding (what a single board does best); b = 1 is one
              sequence per pipeline slot (what the TCP runtime in this repository implements).
Memory: each stage's weights + KV cache (M sequences x ctx tokens) must fit the node's usable RAM.

The search is exhaustive over every ordered subset of nodes and every split of the layers into
contiguous ranges, so the answer is optimal for the model (for 4 boards and 32 layers that is a
few hundred thousand candidates, < 2 s).
"""
import itertools
from dataclasses import dataclass, field
import numpy as np
from .config import DTYPE_BYTES

T_FIXED = 0.4e-3          # per-stage per-token overhead (Python, framing), seconds


@dataclass
class Plan:
    stages: list                 # [(node_name, first, last)]
    latency_s: float
    throughput_tps: float
    mem_ok: bool
    stage_times: list = field(default_factory=list)
    hop_times: list = field(default_factory=list)
    mem_mb: list = field(default_factory=list)
    label: str = ""

    def describe(self):
        return " → ".join(f"{n}[{a}:{b}]" for n, a, b in self.stages)

    def tensor_split(self, cfg):
        """llama.cpp --tensor-split proportions (layers per device, in device order)."""
        return ",".join(str(b - a) for _, a, b in self.stages)


class CostModel:
    def __init__(self, cfg, cluster, dtype="q8", ctx=1024, seqs=1, t_fixed=T_FIXED, batch=1):
        self.cfg, self.cl, self.dtype, self.ctx, self.seqs, self.t_fixed = cfg, cluster, dtype, ctx, seqs, t_fixed
        self.batch = batch
        bpp = DTYPE_BYTES[dtype]
        self.layer_bytes = cfg.layer_params() * bpp
        self.head_bytes = cfg.vocab * cfg.d_model * bpp + cfg.d_model * 4
        self.layer_flops = cfg.layer_flops_per_token(ctx // 2)
        self.head_flops = 2 * cfg.vocab * cfg.d_model
        self.kv_layer_bytes = cfg.kv_bytes_per_token_per_layer(2) * ctx * seqs
        self.nodes = {n.name: n for n in cluster.nodes}

    def stage_time(self, node, n_layers, has_head, batch=None):
        B = self.batch if batch is None else batch
        b = n_layers * (self.layer_bytes + B * self.kv_layer_bytes / self.seqs * 0.5) + (self.head_bytes if has_head else 0)
        fl = B * (n_layers * self.layer_flops + (self.head_flops if has_head else 0))
        return max(b / (node.mem_bw_gbs * 1e9), fl / (node.gflops * 1e9)) + self.t_fixed

    def stage_mem(self, n_layers, has_head):
        return n_layers * (self.layer_bytes + self.kv_layer_bytes) + (self.head_bytes if has_head else 0)

    def hop(self, a, b, nbytes):
        if a.name == b.name:
            return 0.0
        return self.cl.link_latency_ms * 1e-3 + nbytes * 8 / (self.cl.link_mbps(a, b) * 1e6)

    def evaluate(self, stages, label=""):
        nodes = [self.nodes[n] for n, _, _ in stages]
        L = self.cfg.n_layer
        ts, mems, ok = [], [], True
        for (n, a, b), node in zip(stages, nodes):
            head = b == L
            ts.append(self.stage_time(node, b - a, head))
            m = self.stage_mem(b - a, head)
            mems.append(m / 1e6)
            ok &= m <= node.usable_bytes
        B = self.batch
        act = B * self.cfg.d_model * 4 + 16
        hops = [self.hop(nodes[i], nodes[i + 1], act) for i in range(len(nodes) - 1)] + [self.hop(nodes[-1], nodes[0], 16 * B)]
        lat = sum(ts) + sum(hops)
        M = self.seqs
        thr = M / max(lat, M / B * max(ts))
        p = Plan(list(stages), lat, thr, bool(ok), ts, hops, mems, label)
        p.batch = B
        return p

    # ------------------------------------------------------------------ search
    def best(self, objective="latency", max_stages=None, require=None, batches=None):
        """Exhaustive search. objective: 'latency' (min s/token) or 'throughput' (max tokens/s).
        require: optional set of node names that must be used. batches: micro-batch sizes to try
        (default: the current one; for throughput pass e.g. every divisor of M)."""
        if batches is not None:
            res = []
            for b in batches:
                cm = CostModel(self.cfg, self.cl, self.dtype, self.ctx, self.seqs, self.t_fixed, b)
                p = cm.best(objective, max_stages, require)
                if p is not None:
                    res.append(p)
            if not res:
                return None
            return max(res, key=lambda p: p.throughput_tps) if objective == "throughput" else min(res, key=lambda p: p.latency_s)
        L = self.cfg.n_layer
        names = list(self.nodes)
        best = None
        kmax = min(len(names), max_stages or len(names), L)
        for k in range(1, kmax + 1):
            for order in itertools.permutations(names, k):
                if require and not set(require) <= set(order):
                    continue
                for cuts in itertools.combinations(range(1, L), k - 1):
                    bounds = (0,) + cuts + (L,)
                    stages = [(order[i], bounds[i], bounds[i + 1]) for i in range(k)]
                    p = self._fast_eval(stages)
                    if p is None:
                        continue
                    key = p[0] if objective == "latency" else -p[1]
                    if best is None or key < best[0]:
                        best = (key, stages)
        if best is None:
            return None
        return self.evaluate(best[1], label=f"optimal ({objective})" + (f", micro-batch {self.batch}" if self.seqs > 1 else ""))

    def _fast_eval(self, stages):
        L = self.cfg.n_layer
        tot, mx = 0.0, 0.0
        prev = None
        first = None
        for n, a, b in stages:
            node = self.nodes[n]
            head = b == L
            if self.stage_mem(b - a, head) > node.usable_bytes:
                return None
            t = self.stage_time(node, b - a, head)
            tot += t
            mx = max(mx, t)
            if prev is not None:
                tot += self.hop(prev, node, self.batch * self.cfg.d_model * 4 + 16)
            else:
                first = node
            prev = node
        tot += self.hop(prev, first, 16 * self.batch)
        M = self.seqs
        return tot, M / max(tot, M / self.batch * mx)

    # ------------------------------------------------------------------ baselines
    def split_by(self, weights, order=None, label=""):
        """Contiguous split with layer counts proportional to `weights` (dict node -> weight),
        rounded like llama.cpp does for --tensor-split."""
        names = order or [n for n in self.nodes if weights.get(n, 0) > 0]
        w = np.array([weights[n] for n in names], float)
        cum = np.round(np.cumsum(w) / w.sum() * self.cfg.n_layer).astype(int)
        bounds = [0] + list(cum)
        stages = [(n, bounds[i], bounds[i + 1]) for i, n in enumerate(names) if bounds[i + 1] > bounds[i]]
        return self.evaluate(stages, label)

    def baselines(self):
        L = self.cfg.n_layer
        out = []
        for n in self.nodes:
            out.append(self.evaluate([(n, 0, L)], label=f"single board: {n}"))
        names = list(self.nodes)
        out.append(self.split_by({n: 1 for n in names}, names, "equal layers, all boards"))
        out.append(self.split_by({n: self.nodes[n].usable_bytes for n in names}, names, "by free memory (llama.cpp-style default)"))
        out.append(self.split_by({n: self.nodes[n].mem_bw_gbs for n in names}, names, "by memory bandwidth"))
        return out
