import sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sbcllm.config import PRESETS
from sbcllm.cluster import DEFAULT, Cluster, Node
from sbcllm.planner import CostModel
from sbcllm.model import Stage, random_weights, generate
from sbcllm.runtime import launch_local, Emulation
from sbcllm import weights


def test_preset_sizes_match_published_parameter_counts():
    # published: SmolLM2-135M 134.5 M, Qwen2.5-0.5B 494 M, Llama-3.2-1B 1.24 B, Llama-3.2-3B 3.21 B
    for name, ref in (("smollm2-135m", 134.5e6), ("qwen2.5-0.5b", 494e6), ("llama3.2-1b", 1.236e9), ("llama3.2-3b", 3.213e9)):
        assert abs(PRESETS[name].total_params() / ref - 1) < 0.01, name


def test_pipeline_over_tcp_is_exact():
    cfg = PRESETS["tiny-test"]
    W = random_weights(cfg, 3)
    ref = generate([Stage(cfg, W, 0, cfg.n_layer, 64)], [1, 2, 3], 10)
    stages = [Stage(cfg, W, a, b, 64) for a, b in ((0, 2), (2, 3), (3, 6))]
    workers, coord = launch_local(stages)
    out, _, _ = coord.generate([[1, 2, 3], [4, 5]], 10)
    coord.shutdown()
    assert out[0] == ref
    assert out[1] == generate([Stage(cfg, W, 0, cfg.n_layer, 64)], [4, 5], 10, seq_id=7)


def test_safetensors_roundtrip_with_qwen_biases():
    cfg = PRESETS["tiny-test"]
    W = random_weights(cfg, 1)
    rng = np.random.default_rng(0)
    for L in W["layers"]:
        for b, n in (("q", cfg.d_model), ("k", cfg.kv_dim), ("v", cfg.kv_dim)):
            L[f"{b}_bias"] = rng.standard_normal(n).astype(np.float32) * 0.1
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "m.safetensors"
        weights.save(p, weights.to_hf(W, cfg))
        part = [Stage(cfg, weights.load_stage(p, cfg, a, b), a, b, 64) for a, b in ((0, 4), (4, 6))]
        full = Stage(cfg, W, 0, cfg.n_layer, 64)
        assert generate(part, [5, 6, 7], 8) == generate([full], [5, 6, 7], 8)


def test_planner_optimum_beats_every_baseline_and_respects_memory():
    for m in ("smollm2-360m", "tinyllama-1.1b", "llama3.2-3b"):
        cm = CostModel(PRESETS[m], DEFAULT, "q4", 1024, 1)
        best = cm.best("latency")
        assert best.mem_ok
        for p in cm.baselines():
            if p.mem_ok:
                assert best.latency_s <= p.latency_s + 1e-12
        for (n, a, b), mb in zip(best.stages, best.mem_mb):
            assert mb * 1e6 <= cm.nodes[n].usable_bytes


def test_too_big_model_has_no_plan():
    assert CostModel(PRESETS["llama3.2-3b"], DEFAULT, "q8", 1024, 1).best("latency") is None


def test_batched_single_board_formula():
    cfg = PRESETS["smollm2-135m"]
    cm = CostModel(cfg, DEFAULT, "q8", 1024, 4, batch=4)
    p = cm.evaluate([("rpi4", 0, cfg.n_layer)])
    t = cm.stage_time(cm.nodes["rpi4"], cfg.n_layer, True, 4)
    assert abs(p.throughput_tps - 4 / t) < 1e-9


def test_board_emulation_holds_the_modelled_time():
    e = Emulation(stage_bytes=27e6, bw_gbs=2.7, gflops=9.0, t_fixed=0.0, dilation=1.0)
    import time
    t0 = time.perf_counter()
    e.after_compute(0.0, 1)
    assert abs(time.perf_counter() - t0 - 0.01) < 0.004
