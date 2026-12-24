"""Generate ragged inputs, tune a method, or audit a legacy TVM log."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from .operators import Layout, Problem
from .tuning import audit_tvm, tune


def workload_ids(pattern, rows, adapters, seed):
    """Section 4.1 request distributions, before contiguous run encoding."""
    if rows < 1 or adapters < 1:
        raise ValueError("positive rows and adapter count required")
    rng = np.random.default_rng(seed)
    if pattern == "distinct":
        return list(range(rows)), rows
    if pattern == "identical":
        return [0] * rows, 1
    if pattern == "uniform":
        count = math.ceil(math.sqrt(rows))
        return rng.integers(count, size=rows).tolist(), count
    if pattern == "skewed":
        weights = np.arange(1, adapters + 1, dtype=float) ** -1.5
        return rng.choice(adapters, size=rows, p=weights / weights.sum()).tolist(), adapters
    raise ValueError("unknown request pattern")


def make_problem(args):
    if any(
        v <= 0
        for v in [
            args.rows,
            args.in_features,
            args.out_features,
            args.rank,
            args.adapters,
            args.segments,
        ]
    ):
        raise ValueError("all dimensions must be positive")
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device=device, dtype=dtype)

    n = args.rows
    if args.workload == "ragged":
        count = args.adapters
        offsets = tuple(round(n * (i / args.segments) ** 1.4) for i in range(args.segments + 1))
        layout = Layout(offsets, tuple(i % count for i in range(args.segments)))
    else:
        ids, count = workload_ids(args.workload, n, args.adapters, args.seed)
        layout = Layout.from_ids(ids)
    return Problem(
        draw(n, args.in_features),
        draw(count, args.in_features, args.rank) / (args.in_features**0.5),
        draw(count, args.rank, args.out_features) / (args.rank**0.5),
        layout,
        draw(n, args.out_features),
        args.scale,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-tvm", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--backend", choices=["auto", "torch", "triton", "tvm"], default="auto")
    parser.add_argument("--rows", "--batch-size", type=int, default=33)
    parser.add_argument("--in-features", type=int, default=128)
    parser.add_argument("--out-features", type=int, default=256)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--adapters", type=int, default=4)
    parser.add_argument(
        "--workload",
        choices=("ragged", "distinct", "uniform", "skewed", "identical"),
        default="ragged",
    )
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--measurement-batch", type=int, default=3)
    parser.add_argument("--mutation-iterations", type=int, default=300)
    parser.add_argument("--segments", type=int, default=7)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args(argv)
    if args.audit_tvm:
        audit = audit_tvm(args.audit_tvm)
        print(json.dumps(audit, indent=2, allow_nan=False))
        return 0 if audit["usable"] else 2
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    p = make_problem(args)
    stream = None
    if args.outdir:
        args.outdir.mkdir(parents=True, exist_ok=True)
        if any(args.outdir.iterdir()):
            parser.error("use a new or empty output directory")
        stream = (args.outdir / "trials.jsonl").open("x")

    def log(row):
        if stream:
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        if not row["valid"]:
            print("Rejected trial", row["trial"], row["reason"], file=sys.stderr)

    try:
        result = tune(
            p,
            backend=args.backend,
            trials=args.trials,
            repeats=args.repeats,
            inner=args.inner,
            warmup=args.warmup,
            record=log,
            seed=args.seed,
            population=args.population,
            measurement_batch=args.measurement_batch,
            mutation_iterations=args.mutation_iterations,
        )
    finally:
        if stream:
            stream.close()
    result.update(
        workload=args.workload, seed=args.seed, scale=args.scale, input_source="generated_tensors"
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.outdir:
        (args.outdir / "result.json").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
