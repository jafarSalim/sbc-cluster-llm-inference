"""Model architectures (Llama family: RMSNorm, RoPE, grouped-query attention, SwiGLU) and their
memory / traffic per layer. The presets are the published shapes of real checkpoints, so the
planner's numbers are those of the real models; the weights themselves are loaded on the boards
from safetensors files (sbcllm/weights.py)."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layer: int
    d_model: int
    n_head: int
    n_kv_head: int
    d_ff: int
    vocab: int
    tied: bool = True
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self):
        return self.d_model // self.n_head

    @property
    def kv_dim(self):
        return self.n_kv_head * self.head_dim

    def layer_params(self):
        d, f, kv = self.d_model, self.d_ff, self.kv_dim
        return d * d + 2 * d * kv + d * d + 3 * d * f + 2 * d        # q, k, v, o, gate/up/down, 2 norms

    def embed_params(self):
        return self.vocab * self.d_model

    def total_params(self):
        return self.n_layer * self.layer_params() + self.embed_params() * (1 if self.tied else 2) + self.d_model

    def layer_flops_per_token(self, ctx=0):
        """Multiply-adds x2 for one decode token, plus attention over ctx cached tokens."""
        return 2 * (self.layer_params() - 2 * self.d_model) + 4 * ctx * self.n_head * self.head_dim

    def kv_bytes_per_token_per_layer(self, bytes_per=2):
        return 2 * self.kv_dim * bytes_per

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "smollm2-135m": ModelConfig("SmolLM2-135M", 30, 576, 9, 3, 1536, 49152, True, 100000.0),
    "smollm2-360m": ModelConfig("SmolLM2-360M", 32, 960, 15, 5, 2560, 49152, True, 100000.0),
    "qwen2.5-0.5b": ModelConfig("Qwen2.5-0.5B", 24, 896, 14, 2, 4864, 151936, True, 1000000.0),
    "tinyllama-1.1b": ModelConfig("TinyLlama-1.1B", 22, 2048, 32, 4, 5632, 32000, False, 10000.0),
    "llama3.2-1b": ModelConfig("Llama-3.2-1B", 16, 2048, 32, 8, 8192, 128256, True, 500000.0),
    "qwen2.5-1.5b": ModelConfig("Qwen2.5-1.5B", 28, 1536, 12, 2, 8960, 151936, True, 1000000.0),
    "qwen2.5-3b": ModelConfig("Qwen2.5-3B", 36, 2048, 16, 2, 11008, 151936, True, 1000000.0),
    "llama3.2-3b": ModelConfig("Llama-3.2-3B", 28, 3072, 24, 8, 8192, 128256, True, 500000.0),
    "tiny-test": ModelConfig("tiny-test", 6, 64, 4, 2, 128, 97, False, 10000.0),
}

DTYPE_BYTES = {"fp32": 4.0, "fp16": 2.0, "q8": 1.0625, "q4": 0.5625}   # q8/q4: llama.cpp Q8_0 / Q4_0 incl. scales
