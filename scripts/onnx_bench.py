#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rl_deploy2orin.onnx_policy import OnnxPolicy


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark ONNX policy inference latency.")
    ap.add_argument("--model", type=str, default=str(REPO_ROOT / "models" / "policy_recomo.onnx"))
    ap.add_argument("--stats", type=str, default=str(REPO_ROOT / "models" / "policy_recomo_stats.npz"))
    ap.add_argument("--provider", type=str, default="auto", help="auto|tensorrt|cuda|cpu")
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    pol = OnnxPolicy(model_path=args.model, stats_path=args.stats, provider=args.provider)
    print(f"Model: {args.model}")
    print(f"Providers: {pol.providers}")
    print(f"obs_dim={pol.obs_dim}, act_dim={pol.act_dim}")

    obs = np.random.randn(pol.obs_dim).astype(np.float32)

    # warmup
    for _ in range(10):
        pol.predict(obs)

    ts = []
    for _ in range(int(args.iters)):
        t0 = time.perf_counter()
        act = pol.predict(obs)
        ts.append((time.perf_counter() - t0) * 1e3)

    ts = np.asarray(ts, dtype=np.float64)
    act = np.asarray(act, dtype=np.float32).reshape(-1)
    print(f"Action range: [{act.min():+.3f}, {act.max():+.3f}]")
    print(
        f"Latency (ms): mean={ts.mean():.3f} p50={np.percentile(ts,50):.3f} "
        f"p95={np.percentile(ts,95):.3f} max={ts.max():.3f}"
    )


if __name__ == "__main__":
    main()

