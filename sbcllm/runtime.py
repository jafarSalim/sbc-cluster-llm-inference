"""Pipeline-parallel runtime over TCP.

Each board runs a worker that owns one Stage (a contiguous range of layers, built from a
safetensors checkpoint or from random weights for tests). The coordinator (on the first board)
sends token ids to stage 0; every stage forwards its activations to the next; the last stage
returns the logits' argmax (the next token) to the coordinator. Several sequences can be in
flight at once, one per pipeline slot, which is how the cluster's boards all work at the same
time.

Wire format (little endian):  magic 'SBC1' | kind u8 | seq u32 | pos u32 | n u32 | payload
  kind 0 = token ids (int32[n]), 1 = activations (float32[n, d]), 2 = next token (int32[1] + float32 logit max),
  kind 3 = reset sequence, 9 = shutdown
"""
import socket
import struct
import threading
import time
import numpy as np

HDR = struct.Struct("<4sBIII")
MAGIC = b"SBC1"


def send_msg(sock, kind, seq, pos, arr):
    data = np.ascontiguousarray(arr).tobytes() if arr is not None else b""
    n = 0 if arr is None else (arr.shape[0] if arr.ndim else 1)
    sock.sendall(HDR.pack(MAGIC, kind, seq, pos, n) + struct.pack("<I", len(data)) + data)


def _recvn(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock, d_model):
    magic, kind, seq, pos, n = HDR.unpack(_recvn(sock, HDR.size))
    if magic != MAGIC:
        raise ValueError("bad frame")
    ln, = struct.unpack("<I", _recvn(sock, 4))
    data = _recvn(sock, ln)
    if kind == 0:
        arr = np.frombuffer(data, np.int32)
    elif kind == 1:
        arr = np.frombuffer(data, np.float32).reshape(n, d_model)
    elif kind == 2:
        arr = np.frombuffer(data, np.float32)
    else:
        arr = None
    return kind, seq, pos, arr


class Emulation:
    """Makes a fast host behave like a slower board and a slower link.

    Compute, two modes:
      * board model (stage_bytes given): a call that processes n tokens takes
            max(stage_bytes / bw, n * stage_flops / flops) + t_fixed
        i.e. the board's time from the cost model; the host's real compute must fit inside it
        (calls where it does not are counted in `host_limited`).
      * stretch (compute_factor): the measured host time is multiplied by compute_factor.
    link_mbps / latency_ms: every outgoing message waits latency + bytes*8/rate first.
    dilation: everything (compute and network) is additionally stretched by this factor, so that
    several emulated boards sharing a few host cores do not slow each other down; measured
    times are divided by it afterwards."""

    def __init__(self, compute_factor=1.0, link_mbps=None, latency_ms=0.0, dilation=1.0,
                 stage_bytes=None, stage_flops=0.0, bw_gbs=None, gflops=None, t_fixed=0.0):
        self.cf, self.mbps, self.lat, self.dil = compute_factor, link_mbps, latency_ms, dilation
        self.sb, self.sf, self.bw, self.gf, self.tf = stage_bytes, stage_flops, bw_gbs, gflops, t_fixed
        self.host_limited = 0

    def after_compute(self, t_compute, n_tokens=1):
        if self.sb is not None:
            target = max(self.sb / (self.bw * 1e9), n_tokens * self.sf / (self.gf * 1e9)) + self.tf
            extra = target * self.dil - t_compute
            if extra < 0:
                self.host_limited += 1
        else:
            extra = t_compute * (self.cf * self.dil - 1)
        if extra > 0:
            time.sleep(extra)

    def before_send(self, nbytes):
        t = self.lat * 1e-3
        if self.mbps:
            t += nbytes * 8 / (self.mbps * 1e6)
        if t > 0:
            time.sleep(t * self.dil)


class Worker(threading.Thread):
    """Listens for the upstream connection, runs its stage, forwards downstream (or returns the
    token to the coordinator if it holds the LM head)."""

    def __init__(self, stage, host="0.0.0.0", port=0, downstream=None, emu=None):
        super().__init__(daemon=True)
        self.stage, self.downstream, self.emu = stage, downstream, emu or Emulation()
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.compute_s = 0.0
        self.calls = 0
        self.stop_flag = False

    def connect_downstream(self, addr):
        s = socket.create_connection(addr)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.down = s

    def run(self):
        conn, _ = self.srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        d = self.stage.cfg.d_model
        while True:
            try:
                kind, seq, pos, arr = recv_msg(conn, d)
            except ConnectionError:
                break
            if kind == 9:
                if getattr(self, "down", None):
                    send_msg(self.down, 9, 0, 0, None)
                break
            if kind == 3:
                self.stage.reset(seq)
                if getattr(self, "down", None):
                    send_msg(self.down, 3, seq, 0, None)
                continue
            t0 = time.perf_counter()
            y = self.stage.run(seq, pos, arr)
            dt = time.perf_counter() - t0
            self.emu.after_compute(dt, len(arr))
            self.compute_s += dt
            self.calls += 1
            if self.stage.head is not None:
                nxt = int(np.argmax(y))
                payload = np.array([nxt, 0], np.int32).view(np.float32)
                payload[1] = float(y[nxt])
                self.emu.before_send(24)
                send_msg(self.down, 2, seq, pos + len(arr), payload)
            else:
                self.emu.before_send(y.nbytes + 24)
                send_msg(self.down, 1, seq, pos, y.astype(np.float32))
        conn.close()


class Coordinator:
    """Feeds sequences into stage 0 and collects next tokens from the last stage."""

    def __init__(self, first_addr, d_model):
        self.d = d_model
        self.back = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.back.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.back.bind(("0.0.0.0", 0))
        self.back.listen(1)
        self.back_port = self.back.getsockname()[1]
        self.first_addr = first_addr
        self.up = None
        self.ret = None

    def connect(self):
        self.up = socket.create_connection(self.first_addr)
        self.up.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def accept_last(self):
        self.ret, _ = self.back.accept()

    def generate(self, prompts, n_new):
        """Decode len(prompts) sequences concurrently (one per pipeline slot). Returns
        (tokens per sequence, wall time of the decode phase, time of the prefill)."""
        S = len(prompts)
        pos = [0] * S
        out = [[] for _ in range(S)]
        t0 = time.perf_counter()
        for s, p in enumerate(prompts):
            send_msg(self.up, 0, s, 0, np.asarray(p, np.int32))
        done_prefill = 0
        t_dec = None
        remaining = S * n_new
        while remaining:
            kind, s, p, arr = recv_msg(self.ret, self.d)
            if kind != 2:                 # a reset acknowledged by the last stage
                continue
            nxt = int(arr.view(np.int32)[0])
            if not out[s]:
                pos[s] = len(prompts[s])
                done_prefill += 1
                if done_prefill == S:
                    t_dec = time.perf_counter()
            else:
                pos[s] += 1
            out[s].append(nxt)
            remaining -= 1
            if len(out[s]) < n_new:
                send_msg(self.up, 0, s, pos[s], np.asarray([nxt], np.int32))
        t1 = time.perf_counter()
        return out, (t1 - (t_dec or t0)), ((t_dec or t1) - t0)

    def reset(self, seqs):
        for s in seqs:
            send_msg(self.up, 3, s, 0, None)

    def shutdown(self):
        send_msg(self.up, 9, 0, 0, None)


def launch_local(stages, emus=None):
    """Start one worker thread per stage on this host, wired in a pipeline, and a coordinator.
    (For real boards, run `python -m sbcllm worker` on each and `python -m sbcllm run`.)"""
    emus = emus or [Emulation() for _ in stages]
    workers = [Worker(st, "127.0.0.1", 0, emu=e) for st, e in zip(stages, emus)]
    coord = Coordinator(("127.0.0.1", workers[0].port), stages[0].cfg.d_model)
    for i, w in enumerate(workers[:-1]):
        w.connect_downstream(("127.0.0.1", workers[i + 1].port))
    workers[-1].connect_downstream(("127.0.0.1", coord.back_port))
    for w in workers:
        w.start()
    coord.connect()
    coord.accept_last()
    return workers, coord


# ---------------------------------------------------------------------------- one process per board
def _proc_main(pipe, cfg, first, last, seed, emu_kw, max_pos):
    from .model import Stage, random_weights
    st = Stage(cfg, random_weights(cfg, seed, first, last), first, last, max_pos=max_pos)
    w = Worker(st, "127.0.0.1", 0, emu=Emulation(**emu_kw))
    pipe.send(w.port)
    down = pipe.recv()
    w.connect_downstream(down)
    w.start()
    w.join()
    pipe.send({"compute_s": w.compute_s, "calls": w.calls, "host_limited": w.emu.host_limited})


def launch_processes(cfg, bounds, emu_kws, seed=0, max_pos=1024):
    """One OS process per stage (each 'board' gets its own interpreter), random weights built
    inside each process from the seed. bounds: [(first, last)]. Returns (procs, pipes, coord)."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    procs, pipes, ports = [], [], []
    for (a, b), kw in zip(bounds, emu_kws):
        p1, p2 = ctx.Pipe()
        pr = ctx.Process(target=_proc_main, args=(p2, cfg, a, b, seed, kw, max_pos), daemon=True)
        pr.start()
        procs.append(pr)
        pipes.append(p1)
    ports = [p.recv() for p in pipes]
    coord = Coordinator(("127.0.0.1", ports[0]), cfg.d_model)
    for i, p in enumerate(pipes):
        p.send(("127.0.0.1", ports[i + 1]) if i + 1 < len(pipes) else ("127.0.0.1", coord.back_port))
    coord.connect()
    coord.accept_last()
    return procs, pipes, coord
