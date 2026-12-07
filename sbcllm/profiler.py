"""Measure what the cost model needs on the board it runs on: weight-streaming bandwidth (a
matrix-vector product over a matrix much larger than the caches, which is exactly the decode
inner loop), sustained GFLOP/s at the same shape, usable RAM, and the round-trip time to peers."""
import socket
import time
import numpy as np


def matvec_bandwidth(mb=128, repeats=8, dtype=np.float32):
    n = int(np.sqrt(mb * 1e6 / np.dtype(dtype).itemsize))
    W = np.random.default_rng(0).standard_normal((n, n), dtype=np.float32).astype(dtype)
    x = np.ones(n, dtype)
    W @ x
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        W @ x
        t.append(time.perf_counter() - t0)
    best = min(t)
    return {"gbs": W.nbytes / best / 1e9, "gflops": 2 * n * n / best / 1e9, "matrix_mb": W.nbytes / 1e6}


def mem_available_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def rtt_ms(host, port, n=50):
    s = socket.create_connection((host, port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.sendall(b"x")
        s.recv(1)
        t.append(time.perf_counter() - t0)
    s.close()
    return 1e3 * float(np.median(t))


def echo_server(port):          # pragma: no cover - run on the peer during profiling
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    c, _ = srv.accept()
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        b = c.recv(1)
        if not b:
            break
        c.sendall(b)


def profile():
    r = matvec_bandwidth()
    return {"mem_bw_gbs": round(r["gbs"], 2), "gflops": round(r["gflops"], 2), "mem_available_mb": mem_available_mb()}
