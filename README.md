<p align="center">
  <img src="assets/hero.svg" alt="An LLM on four little boards, planned exactly" width="100%"/>
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-a3e635?style=flat-square">
  <img alt="deps" src="https://img.shields.io/badge/deps-numpy%20only-22d3ee?style=flat-square">
  <img alt="boards" src="https://img.shields.io/badge/Pi%204%20%C2%B7%20Pi%203B%20%C2%B7%202%C3%97%20Orange%20Pi%20Zero-e11d48?style=flat-square">
  <img alt="tests" src="https://img.shields.io/badge/tests-7%20passing-fb923c?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-a78bfa?style=flat-square">
</p>

# LLM inference on a heterogeneous SBC cluster, with an exact pipeline planner

Four boards that usually sit in a drawer: a **Raspberry Pi 4 (2 GB)**, a **Raspberry Pi 3B
(1 GB)** and **two Orange Pi Zero (512 MB)** on one Ethernet switch. Can they run a language
model together, and when is that better than the Pi 4 on its own?

This repository answers that with numbers instead of hope:

* **`sbcllm.planner`** is a cost model and an **exact planner**. It searches every ordered
  subset of boards and every contiguous split of the layers, which takes under 0.6 s. For a
  model, a precision and a workload (one chat, or several at once) it returns which boards to
  use and which layers each one holds. It also reports when the plan does not fit, and the
  matching `llama.cpp --tensor-split`.
* **`sbcllm.runtime`** is a pipeline-parallel decoder over TCP in pure NumPy: Llama-family
  layers (RMSNorm, RoPE, GQA, SwiGLU, Qwen biases), a KV cache per sequence, and several
  sequences in flight. It has a safetensors reader that loads only a board's own layers, and a
  command-line tool for real boards.
* **Experiments** cover 8 real model shapes from 135 M to 3.2 B parameters at Q8_0 and Q4_0,
  against the splits people usually use. The runtime itself is checked against the cost model
  with four processes talking real TCP.

<p align="center"><img src="assets/demo.gif" alt="pipeline vs Pi 4 alone" width="86%"/></p>

*Four chats at once with SmolLM2-360M (Q4_0). Top: the Pi 4 alone, decoding a batch of four.
Bottom: the planner's 4-board pipeline. Every board is busy all the time, and the pipeline
gives 20.3 tokens/s against 11.4.*

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Experiments and figures](#experiments-and-figures)
- [Run it on your boards](#run-it-on-your-boards)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Related work](#related-work)

## Results at a glance

The board profiles are in `configs/cluster_default.json`. The context is 1024 tokens. All
numbers are from the cost model (E1). The runtime reproduces the model within 2.1 % (E2).

**One chat (latency).** If the model fits in the Pi 4, **the Pi 4 alone is the fastest
option**. Adding boards only adds network hops and slower memory. The common splits are 2.3–3.5×
slower than the Pi 4 alone, and for bigger models they do not fit at all.

| model (Q4_0) | Pi 4 alone | equal layers, 4 boards | split by free memory | exact optimum |
|---|---|---|---|---|
| SmolLM2-360M | 11.4 tok/s | 3.4 | 4.6 | **11.4** (Pi 4) |
| TinyLlama-1.1B | 4.2 | 1.3 | 1.8 | **4.2** (Pi 4) |
| Qwen2.5-1.5B | 2.8 | 0.85 | 1.1 | **2.8** (Pi 4) |
| Qwen2.5-3B | 1.4 | does not fit | 0.6 | **1.4** (Pi 4) |
| **Llama-3.2-3B** | **does not fit** (1925 MB) | does not fit | does not fit | **1.19** (Pi 3B L0–2 → Pi 4 L3–27) |

**Four chats at once (throughput).** Here the cluster does help. Compared with the Pi 4 alone
decoding a batch of 4, the exact pipeline gives **×1.34–1.39 at Q8_0** and **×1.65–1.82 at
Q4_0** for every model from 135 M to 1.5 B. For example, SmolLM2-360M Q4 goes from 11.4 to
20.3 tok/s and TinyLlama Q4 from 4.2 to 7.2. Llama-3.2-3B Q4 runs at 2.41 tok/s, on the cluster
only.

**Runtime vs cost model (E2).** Ten plans were run on four OS processes over real TCP with
SmolLM2-135M shapes. The measured tokens/s were within **0.1–2.1 %** of the prediction, and the
generated tokens were **identical** to a single-process run in **10/10** cases.

**Sanity check of the bandwidth model.** For Llama-3.2-1B at INT8 on a Pi 4, the model predicts
2.05 tok/s. A published llama.cpp measurement reports 2.72 tok/s (Yoon *et al.*, ICCV 2025
workshop supplement, Table 3). The default Pi 4 bandwidth (2.7 GB/s, memcpy) is therefore
**about 25 % conservative**. The effective decode bandwidth is about 3.6 GB/s.

## How it works

### Cost model

Decoding reads every weight once per token, and on these boards that is the bottleneck. A stage
of `l` layers on board `n`, processing a micro-batch of `b` sequences, takes

```
t(n, l, b) = max( (l·layer_bytes + b·KV_bytes [+ LM head]) / bandwidth_n ,  b·FLOPs / GFLOP/s_n ) + t_fixed
```

A hop costs `latency + b·d_model·4 bytes / link rate`. The link rate is the slower NIC, which
is 100 Mb/s for the Pi 3B and the Orange Pis.

* For **one chat**, a token takes the sum of the stage times plus the hops.
* For **M chats**, the pipeline carries M/b micro-batches:
  `tokens/s = M / max(Σt + Σhops, (M/b)·max t)`, so the slowest stage sets the rate.
* **Memory:** each stage's weights plus its KV cache (M sequences × context) must fit in the
  board's free RAM. The embedding table is memory-mapped on the first board, and the LM head
  lives on the last.

### Exact planner

The planner enumerates every ordered subset of boards (up to 4! orderings) and every set of
contiguous cut points. For 36 layers on 4 boards that is about 160 k candidates, which takes
under 0.6 s in Python. It keeps the best plan that fits, for latency or for throughput (over
micro-batches 1, 2, 4). The order of the boards matters because the board holding the LM head
streams `vocab × d` extra bytes every token. The planner often puts that head on the Pi 4 and a
small slice of layers on the Pi 3B in front of it.

### Runtime

* Each board runs a `Worker` that owns a `Stage`: a contiguous range of layers, plus the
  embedding on the first stage and the final norm and LM head on the last.
* Token ids enter stage 0, activations flow downstream as `float32[T, d]` frames, and the last
  stage sends the next token back to the coordinator.
* Several sequences are in flight at once, one per pipeline slot, each with its own KV cache.
* The wire format is a 21-byte header (`SBC1`, kind, sequence, position, count, payload length)
  followed by the payload.

## Experiments and figures

| script | what | time |
|---|---|---|
| `experiments/e1_planner.py` | 8 models × 2 precisions × (latency, throughput): Pi 4 alone, 3 common splits, the exact optimum; scale-out; Pi 4 RAM size; sanity check | ~30 s |
| `experiments/e2_emulated.py` | 10 plans executed by 4 processes over TCP, against the cost model; token exactness | ~10 min |

### One chat

![latency](assets/fig_latency.png)

An × marks a plan that does not fit in RAM. The exact optimum is the Pi 4 alone for every model
that fits it. Llama-3.2-3B Q4 is the one model that needs the cluster, and the planner finds a
2-board plan.

### Four chats at once

![throughput](assets/fig_throughput.png)

The labels give the gain over the Pi 4 alone decoding a batch of four. At Q4_0 the Pi 4 becomes
compute-bound with a batch of 4. The other boards then add arithmetic, not only memory, which is
why the gain is larger there.

### Why the usual splits fail on the 3 B model

![memory](assets/fig_memory.png)

Splitting by free memory gives the last Orange Pi three layers *plus* the 222 MB LM head, and
that does not fit in its 380 MB. Equal layers overflow both Orange Pis. The optimum uses only
the Pi 4 and the Pi 3B.

### What a pipeline looks like

![timeline](assets/fig_timeline.png)

Four chats (colours) are in flight through four boards, following the planner's stage times.
The Pi 3B holds 8 layers, the Orange Pis 4 each, and the Pi 4 the rest plus the head, so that
no stage waits long for another.

### Runtime against the cost model

![emulation](assets/fig_emulation.png)

Each "board" is a separate OS process, and the hops are real TCP sockets. A stage call is held
to the board's modelled time: the host's NumPy compute runs inside it, and calls where the host
was slower are counted (0–2 out of 264). Links are emulated as latency + bytes/rate. Everything
is slowed by a factor of 10 so that four boards on two host cores do not disturb each other.

This experiment therefore tests the pipeline schedule, the overlap of four sequences, framing,
Python and TCP overhead, and correctness. It does not test the boards' arithmetic; that is the
bandwidth model and its sanity check above.

### Scale-out and the Pi 4's RAM

![scale](assets/fig_scaleout.png)

![ram](assets/fig_ram.png)

With a 4 GB or 8 GB Pi 4, every model here runs on the Pi 4 alone, Q8 3 B models included. With
1 GB, the cluster is needed from TinyLlama Q8 upwards. Set your Pi 4's RAM in
`configs/cluster_default.json`; boards ship with 1, 2, 4 or 8 GB.

## Run it on your boards

On each board (Python 3.9+ and NumPy only):

```bash
git clone https://github.com/jafarSalim/sbc-cluster-llm-inference && cd sbc-cluster-llm-inference
pip install numpy
python3 -m sbcllm profile          # bandwidth, GFLOP/s, free RAM → put them in configs/cluster.json
```

On your PC, plan with your measured profiles:

```bash
python3 -m sbcllm plan --model smollm2-135m --dtype fp32 --cluster configs/cluster.json
python3 -m sbcllm plan --model llama3.2-3b  --dtype q4   --cluster configs/cluster.json   # for llama.cpp
```

**Run the plan with this repository's runtime.** It computes in float32, so plan with
`--dtype fp32` and use a small model. Copy the HF `model.safetensors` (e.g. SmolLM2-135M) to
every board; each board memory-maps it and loads only its own layers.

```bash
# PC 192.168.1.10, Pi 4 .11 (layers 20-29 + head), Pi 3B .12 (layers 0-19 + embedding)
# last stage first; --next is where its output goes (the coordinator for the last stage)
pi4$   python3 -m sbcllm worker --ckpt model.safetensors --model smollm2-135m --layers 20:30 --port 9000 --next 192.168.1.10:9100
pi3b$  python3 -m sbcllm worker --ckpt model.safetensors --model smollm2-135m --layers 0:20  --port 9000 --next 192.168.1.11:9000
pc$    python3 -m sbcllm run --model smollm2-135m --first 192.168.1.12:9000 --listen 9100 --prompt-ids 1,504,3874,314 --n 32
```

**Run the plan with llama.cpp's RPC backend at Q8/Q4.** Start `rpc-server` on each board, then
pass the planner's `--tensor-split` with the devices in the printed order.

Try everything on one machine:

```bash
python3 -m sbcllm demo --plan 0:12,12:20,20:26,26:30     # 4 stages over TCP, checks tokens vs one process
python3 -m pytest -q tests                               # 7 tests, ~1 s
bash experiments/run_all.sh                              # E1 + E2 + figures + GIF
```

## Repository layout

```
sbcllm/config.py     model presets (published shapes), bytes per parameter for Q8_0 / Q4_0
sbcllm/cluster.py    boards and links (configs/cluster_default.json)
sbcllm/planner.py    cost model, exact planner, common splits
sbcllm/model.py      NumPy Llama/Qwen layers with KV cache; random weights for tests
sbcllm/runtime.py    TCP pipeline: Worker, Coordinator, board emulation, local launchers
sbcllm/weights.py    safetensors read/write (NumPy only), per-stage loading, HF names
sbcllm/profiler.py   bandwidth / GFLOP/s / free RAM / RTT on a board
sbcllm/__main__.py   plan · profile · worker · run · demo
experiments/         e1_planner.py · e2_emulated.py · run_all.sh
figures/             make_figures.py · make_gif.py
results/             planner.json · emulated.json · logs
```

## Limitations

* **The boards were not measured for this repository.** Bandwidths are published tinymembench
  figures (Pi 4 2.7, Pi 3B 1.3, Orange Pi Zero about 0.6 GB/s). GFLOP/s values (9, 3.6 and 2)
  and reserved RAM are assumptions. Run `python3 -m sbcllm profile` on your boards and use your
  numbers. The one external check (Pi 4, Llama-3.2-1B INT8) says the model is about 25 %
  conservative on the Pi 4. There is no such check for the Pi 3B or the Orange Pi Zero.
* **The throughput results depend on the GFLOP/s assumptions.** With a batch of 4, the Pi 4 is
  compute-bound in the model, and a faster Pi 4 kernel would shrink the cluster's advantage.
* **The runtime is float32 NumPy, not quantised.** The Q8_0/Q4_0 numbers apply to running the
  plans with llama.cpp. The runtime here is meant for correctness, experiments and small fp32
  models; at fp32 it is 4× slower per parameter than Q8_0.
* **The runtime implements micro-batch 1 only** (one sequence per pipeline slot). Plans with
  micro-batch 2, which the planner chooses for some Q8 models, are model-only.
* **The emulation does not test the boards' arithmetic**, only everything around it (see E2).
  Thermal throttling, the Pi 3B's USB-attached Ethernet and the Orange Pi's drivers are not
  modelled.
* **Prefill is not optimised**: one pass per stage, which is fine for short prompts. The KV
  cache grows by concatenation.
* **Sampling is greedy** in the runtime. Top-k/top-p would be a few lines in the last stage.

## Related work

* **llama.cpp RPC backend.** It distributes layers over remote devices; `--tensor-split`
  controls the proportions. This planner produces those proportions.
* **distributed-llama.** It uses tensor parallelism across Raspberry Pis and other devices,
  which suits identical boards. This repository targets mismatched boards with pipeline
  parallelism.
* **exo, and research on heterogeneous edge inference.** These partition layers over unequal
  devices using heuristics such as memory proportions. The point here is that an exhaustive
  search is cheap at cluster sizes like this, and that it can say "use one board".

## Licence

MIT. See `LICENSE`.
