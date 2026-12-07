"""A Llama-family decoder in NumPy, split into stages.

A stage owns a contiguous range of transformer layers (and optionally the embedding and/or the
LM head). It keeps the KV cache of every sequence that passes through it. Running all stages one
after another gives exactly the same numbers as running the whole model in one process: the tests
check bit-for-bit equality.
"""
import numpy as np


def rms_norm(x, w, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def rope_tables(head_dim, max_pos, theta):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.outer(np.arange(max_pos), inv)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x, cos, sin):
    """x: [n_head, T, head_dim] (HF 'rotate_half' convention), cos/sin: [T, head_dim/2]."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[None], sin[None]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


class Layer:
    def __init__(self, cfg, w):
        self.cfg = cfg
        self.w = w                    # dict of float32 arrays (HF layout: weight[out, in])

    def forward(self, x, start_pos, kv, cos, sin):
        """x: [T, d] activations of T new tokens at positions start_pos..start_pos+T-1.
        kv: dict with 'k', 'v' arrays [n_kv, ctx, head_dim] grown in place."""
        c, w = self.cfg, self.w
        T = x.shape[0]
        h = rms_norm(x, w["input_layernorm"], c.norm_eps)
        q, k, v = h @ w["q_proj"].T, h @ w["k_proj"].T, h @ w["v_proj"].T
        if "q_bias" in w:                     # Qwen2 has biases on q, k, v
            q, k, v = q + w["q_bias"], k + w["k_bias"], v + w["v_bias"]
        q = q.reshape(T, c.n_head, c.head_dim).transpose(1, 0, 2)
        k = k.reshape(T, c.n_kv_head, c.head_dim).transpose(1, 0, 2)
        v = v.reshape(T, c.n_kv_head, c.head_dim).transpose(1, 0, 2)
        cs, sn = cos[start_pos:start_pos + T], sin[start_pos:start_pos + T]
        q, k = apply_rope(q, cs, sn), apply_rope(k, cs, sn)
        kv["k"] = k if kv.get("k") is None else np.concatenate([kv["k"], k], axis=1)
        kv["v"] = v if kv.get("v") is None else np.concatenate([kv["v"], v], axis=1)
        K, V = kv["k"], kv["v"]
        rep = c.n_head // c.n_kv_head
        if rep > 1:
            K, V = np.repeat(K, rep, axis=0), np.repeat(V, rep, axis=0)
        att = q @ K.transpose(0, 2, 1) / np.sqrt(c.head_dim)                 # [H, T, ctx]
        ctx = K.shape[1]
        mask = np.triu(np.full((T, ctx), -np.inf, dtype=np.float32), k=ctx - T + 1)
        att = att + mask[None]
        att = np.exp(att - att.max(-1, keepdims=True))
        att = att / att.sum(-1, keepdims=True)
        o = (att @ V).transpose(1, 0, 2).reshape(T, c.d_model)
        x = x + o @ w["o_proj"].T
        h = rms_norm(x, w["post_attention_layernorm"], c.norm_eps)
        x = x + (silu(h @ w["gate_proj"].T) * (h @ w["up_proj"].T)) @ w["down_proj"].T
        return x.astype(np.float32)


class Stage:
    """Layers [first, last) of the model, plus the embedding if first == 0 and the final norm
    and LM head if last == n_layer."""

    def __init__(self, cfg, weights, first, last, max_pos=4096):
        self.cfg, self.first, self.last = cfg, first, last
        self.layers = [Layer(cfg, weights["layers"][i]) for i in range(first, last)]
        self.embed = weights["embed_tokens"] if first == 0 else None
        if last == cfg.n_layer:
            self.norm = weights["norm"]
            self.head = weights["lm_head"] if "lm_head" in weights else weights["embed_tokens"]
        else:
            self.norm = self.head = None
        self.cos, self.sin = rope_tables(cfg.head_dim, max_pos, cfg.rope_theta)
        self.cache = {}                  # seq_id -> [kv dict per layer]

    def reset(self, seq_id=None):
        if seq_id is None:
            self.cache.clear()
        else:
            self.cache.pop(seq_id, None)

    def run(self, seq_id, start_pos, x):
        """x: token ids [T] (first stage) or activations [T, d]. Returns activations, or logits
        of the last position if this stage holds the LM head."""
        if self.embed is not None:
            x = self.embed[np.asarray(x, dtype=np.int64)].astype(np.float32)
        kvs = self.cache.setdefault(seq_id, [dict() for _ in self.layers])
        for layer, kv in zip(self.layers, kvs):
            x = layer.forward(x, start_pos, kv, self.cos, self.sin)
        if self.head is not None:
            h = rms_norm(x[-1:], self.norm, self.cfg.norm_eps)
            return (h @ self.head.T)[0]
        return x


def random_weights(cfg, seed=0, first=0, last=None, dtype=np.float32):
    """Random weights with the model's exact shapes (timing and exactness tests). Layer i always
    gets the same values for a given seed, so a board can build just its own layers."""
    last = cfg.n_layer if last is None else last
    d, f, kv = cfg.d_model, cfg.d_ff, cfg.kv_dim

    def mk(rng, *shape, s=None):
        return (rng.standard_normal(shape, dtype=np.float32) * (s or 1.0 / np.sqrt(shape[-1]))).astype(dtype)

    W = {"norm": np.ones(d, np.float32), "layers": [None] * cfg.n_layer}
    if first == 0 or (last == cfg.n_layer and cfg.tied):
        W["embed_tokens"] = mk(np.random.default_rng(seed + 100000), cfg.vocab, d, s=1.0)
    if last == cfg.n_layer and not cfg.tied:
        W["lm_head"] = mk(np.random.default_rng(seed + 100001), cfg.vocab, d)
    for i in range(first, last):
        r = np.random.default_rng(seed + i)
        W["layers"][i] = {"q_proj": mk(r, d, d), "k_proj": mk(r, kv, d), "v_proj": mk(r, kv, d), "o_proj": mk(r, d, d),
                          "gate_proj": mk(r, f, d), "up_proj": mk(r, f, d), "down_proj": mk(r, d, f),
                          "input_layernorm": np.ones(d, np.float32), "post_attention_layernorm": np.ones(d, np.float32)}
    return W


def generate(stages, prompt, n_new, seq_id=0, greedy=True):
    """Run the stages in sequence (one process). Returns the new token ids."""
    toks = list(prompt)
    pos = 0
    x = np.asarray(toks)
    out = []
    for _ in range(n_new):
        y = x
        for st in stages:
            y = st.run(seq_id, pos, y)
        pos += len(x)
        nxt = int(np.argmax(y))
        out.append(nxt)
        x = np.asarray([nxt])
    return out
