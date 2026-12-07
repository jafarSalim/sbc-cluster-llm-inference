"""Boards and links. A board is described by what decode speed depends on: how fast it can stream
weights from RAM (decode reads every weight once per token), how fast it computes, how much RAM is
left for the model, and its network port."""
import json
from dataclasses import dataclass, field, asdict


@dataclass
class Node:
    name: str
    host: str = "127.0.0.1"
    port: int = 0
    ram_mb: float = 1024           # total RAM
    reserved_mb: float = 220       # OS + runtime + activations, not available for weights
    mem_bw_gbs: float = 1.0        # effective weight-streaming bandwidth (GB/s)
    gflops: float = 4.0            # sustained GFLOP/s at decode shapes
    nic_mbps: float = 100          # Ethernet line rate (Mbit/s)

    @property
    def usable_bytes(self):
        return max(0.0, (self.ram_mb - self.reserved_mb) * 1e6)


@dataclass
class Cluster:
    nodes: list
    link_latency_ms: float = 0.35  # one-way small-message latency through the switch (Python sockets)
    switch_mbps: float = 1000

    def link_mbps(self, a, b):
        return min(a.nic_mbps, b.nic_mbps, self.switch_mbps) * 0.94          # TCP goodput

    def to_json(self):
        return json.dumps({"link_latency_ms": self.link_latency_ms, "switch_mbps": self.switch_mbps,
                           "nodes": [asdict(n) for n in self.nodes]}, indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls([Node(**n) for n in d["nodes"]], d.get("link_latency_ms", 0.35), d.get("switch_mbps", 1000))


# Default profiles for the boards in this repository's cluster. Bandwidth = tinymembench memcpy
# figures published for these boards (Pi 4: 2.7 GB/s, Pi 3B: 1.3 GB/s; Orange Pi Zero, H2+ DDR3:
# ~0.6 GB/s). They are assumptions until `python -m sbcllm profile` replaces them with your boards'
# measurements. RAM sizes: change them to your boards' (the Pi 4 comes with 1-8 GB).
DEFAULT = Cluster([
    Node("rpi4", ram_mb=2048, reserved_mb=260, mem_bw_gbs=2.7, gflops=9.0, nic_mbps=1000),
    Node("rpi3b", ram_mb=1024, reserved_mb=220, mem_bw_gbs=1.3, gflops=3.6, nic_mbps=100),
    Node("opi0-a", ram_mb=512, reserved_mb=130, mem_bw_gbs=0.6, gflops=2.0, nic_mbps=100),
    Node("opi0-b", ram_mb=512, reserved_mb=130, mem_bw_gbs=0.6, gflops=2.0, nic_mbps=100),
])
