"""Read and write safetensors checkpoints with NumPy only (no torch, no safetensors package):
an 8-byte little-endian header length, a JSON header {name: {dtype, shape, data_offsets}}, then
the raw tensors. Hugging Face Llama/Qwen/SmolLM names are mapped to this repository's layout,
and each board loads only the tensors of its own layers (memory-mapped, so nothing else is read).
"""
import json
import struct
import numpy as np

DT = {"F32": np.float32, "F16": np.float16, "BF16": "bf16", "I8": np.int8, "I32": np.int32}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def load(path, want=None):
    """Return {name: float32 array} for tensors whose name passes `want(name)`."""
    hdr, base = read_header(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, meta in hdr.items():
        if name == "__metadata__" or (want and not want(name)):
            continue
        a, b = meta["data_offsets"]
        raw = mm[base + a: base + b]
        dt = DT[meta["dtype"]]
        if dt == "bf16":
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = raw.view(dt)
        out[name] = np.asarray(arr.reshape(meta["shape"]), dtype=np.float32)
    return out


def save(path, tensors):
    hdr, off, blobs = {}, 0, []
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dt = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16"}[arr.dtype]
        b = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


HF = {"self_attn.q_proj.weight": "q_proj", "self_attn.k_proj.weight": "k_proj", "self_attn.v_proj.weight": "v_proj",
      "self_attn.o_proj.weight": "o_proj", "mlp.gate_proj.weight": "gate_proj", "mlp.up_proj.weight": "up_proj",
      "mlp.down_proj.weight": "down_proj", "input_layernorm.weight": "input_layernorm",
      "post_attention_layernorm.weight": "post_attention_layernorm"}


def load_stage(path, cfg, first, last):
    """Weights for layers [first, last) (+ embedding / final norm / LM head when needed) from a
    Hugging Face style checkpoint (model.layers.N.self_attn.q_proj.weight, ...)."""
    need_embed = first == 0 or (last == cfg.n_layer and cfg.tied)

    def want(n):
        if n.startswith("model.layers."):
            return first <= int(n.split(".")[2]) < last
        if n == "model.embed_tokens.weight":
            return need_embed
        if n in ("model.norm.weight", "lm_head.weight"):
            return last == cfg.n_layer
        return False

    t = load(path, want)
    W = {"layers": [None] * cfg.n_layer, "norm": t.get("model.norm.weight")}
    if "model.embed_tokens.weight" in t:
        W["embed_tokens"] = t["model.embed_tokens.weight"]
    if "lm_head.weight" in t:
        W["lm_head"] = t["lm_head.weight"]
    for i in range(first, last):
        W["layers"][i] = {v: t[f"model.layers.{i}.{k}"] for k, v in HF.items()}
        for b in ("q", "k", "v"):
            key = f"model.layers.{i}.self_attn.{b}_proj.bias"
            if key in t:
                W["layers"][i][f"{b}_bias"] = t[key]
    return W


def to_hf(W, cfg):
    """This repository's layout -> HF tensor names (used to write test checkpoints)."""
    t = {"model.embed_tokens.weight": W["embed_tokens"], "model.norm.weight": W["norm"]}
    if "lm_head" in W:
        t["lm_head.weight"] = W["lm_head"]
    for i, L in enumerate(W["layers"]):
        for k, v in HF.items():
            t[f"model.layers.{i}.{k}"] = L[v]
        for b in ("q", "k", "v"):
            if f"{b}_bias" in L:
                t[f"model.layers.{i}.self_attn.{b}_proj.bias"] = L[f"{b}_bias"]
    return t
