"""Measure eligible implementations and rank them using their actual latency."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .operators import Plan, Problem, candidates, ieee_matmul, prepare, reference


def _sync(p):
    if p.x.is_cuda:
        torch.cuda.synchronize(p.x.device)


def _valid_time(us):
    return (
        isinstance(us, (int, float))
        and not isinstance(us, bool)
        and math.isfinite(us)
        and 0 < us < 1e10
    )


def audit_tvm(path: Path) -> dict:
    """Parse TVM auto-scheduler v0.6 records without running any schedule."""
    counts = Counter()
    records = []
    with Path(path).open(encoding="utf8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                costs, code, _, _ = row["r"]
                if row.get("v") != "v0.6" or not isinstance(code, int) or isinstance(code, bool):
                    raise ValueError("invalid TVM version or result")
                if code != 0:
                    counts[f"error_{code}"] += 1
                    continue
                if (
                    not isinstance(costs, list)
                    or not costs
                    or not all(_valid_time(v) for v in costs)
                ):
                    counts["invalid_cost"] += 1
                    continue
                task = row["i"][0]
                if (
                    not isinstance(task, list)
                    or len(task) < 2
                    or not all(isinstance(v, str) and v for v in task[:2])
                ):
                    raise ValueError("invalid TVM workload")
                workload = json.dumps(task, sort_keys=True, allow_nan=False)
                records.append((workload, statistics.median(costs), line_number))
            except (IndexError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
                counts["malformed"] += 1
    by_workload = {}
    for key, value, line in records:
        if key not in by_workload or value < by_workload[key]["median_seconds"]:
            by_workload[key] = {"line": line, "median_seconds": value}
    return {"usable": len(records), "rejected": dict(counts), "best_per_workload": by_workload}


def _tolerance(dtype):
    return {
        torch.float32: (2e-4, 2e-5),
        torch.float16: (1e-2, 3e-3),
        torch.bfloat16: (4e-2, 3e-2),
        torch.float64: (1e-10, 1e-11),
    }[dtype]


def _check(expected, out):
    if expected.shape != out.shape or expected.dtype != out.dtype or expected.device != out.device:
        raise ValueError("output shape, dtype or device mismatch")
    rtol, atol = _tolerance(out.dtype)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol, equal_nan=False)
    if not torch.isfinite(out).all():
        raise ValueError("non-finite output")
    return (out - expected).abs().max().item()


def _time_us(p, fn, inner):
    # Set the same precision for the two paths before starting the timer.
    with ieee_matmul(p):
        _sync(p)
        start = time.perf_counter_ns()
        for _ in range(inner):
            result = fn()
        _sync(p)
        elapsed = (time.perf_counter_ns() - start) / (inner * 1000)
    if not _valid_time(elapsed):
        raise RuntimeError("invalid timer reading")
    return elapsed, result


def _measure(p, plan, expected, warmup, repeats, inner):
    row = {"plan": asdict(plan)}
    try:
        begin = time.perf_counter()
        fn = prepare(p, plan)
        err = _check(expected, fn())
        for _ in range(warmup):
            fn()
        _sync(p)
        setup = time.perf_counter() - begin
        times = []
        for _ in range(repeats):
            latency, last = _time_us(p, fn, inner)
            times.append(latency)
        err = max(err, _check(expected, last))
        row.update(
            valid=True,
            samples_us=times,
            median_us=statistics.median(times),
            setup_seconds=setup,
            max_abs_error=err,
        )
    except (RuntimeError, ValueError, TypeError, ImportError, AssertionError, OverflowError) as exc:
        # Never treat a failed launch as an observation. Do not continue on
        # context-corrupting CUDA faults: the next synchronization must succeed.
        _sync(p)
        row.update(valid=False, reason=f"{type(exc).__name__}: {str(exc)[:600]}")
    return row


def select_valid(trials):
    eligible = []
    for row in trials:
        if not isinstance(row, dict):
            continue
        t = row.get("samples_us")
        if (
            row.get("valid") is not True
            or not isinstance(t, list)
            or not t
            or not all(_valid_time(v) for v in t)
        ):
            continue
        error = row.get("max_abs_error")
        if (
            not _valid_time(row.get("median_us"))
            or row["median_us"] != statistics.median(t)
            or type(error) not in (float, int)
            or not math.isfinite(error)
            or error < 0
        ):
            continue
        try:
            Plan(**row["plan"])
        except (TypeError, KeyError, ValueError):
            continue
        eligible.append(row)
    if not eligible:
        raise RuntimeError("no eligible timings; see the rejected candidates")
    return min(eligible, key=lambda row: row["median_us"])


def _features(p, plan):
    rows, cols, red, warps = plan.rows or 1, plan.cols or 1, plan.reduction or 1, plan.warps or 1
    tiles = sum(math.ceil((hi - lo) / rows) for lo, hi, _ in p.layout.segments)
    _, _, k, r, o = p.key[:5]
    programs = tiles * (math.ceil(r / min(cols, max(16, r))) + math.ceil(o / cols))
    return [
        1.0,
        math.log2(rows),
        math.log2(cols),
        math.log2(red),
        math.log2(warps),
        math.log2(tiles),
        math.log2(programs),
        math.log2(rows * cols / warps),
        math.ceil(k / red) * red / k,
        math.ceil(o / cols) * cols / o,
        tiles * rows / len(p.x),
        float(plan.backend == "batched"),
        float(plan.backend == "segmented"),
        float(plan.backend == "triton_fused"),
    ]


def _next(p, remaining, measured):
    # Seed several different tile families, then mutate measured elites
    # and use ridge regression to screen their untried one-coordinate edits.
    valid = [r for r in measured if r["valid"]]
    tried = {v["plan"]["backend"] for v in measured}
    for i, plan in enumerate(remaining):
        if plan.backend not in tried:
            return remaining.pop(i), "initial"
    if len(valid) < 3:
        return remaining.pop(len(remaining) // 2 if len(measured) % 2 else 0), "initial"
    if len(measured) % 4 == 0:
        return remaining.pop(-1), "explore"
    train = np.asarray([_features(p, Plan(**v["plan"])) for v in valid], dtype=float)
    target = np.log([v["median_us"] for v in valid])
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1.0e-8] = 1.0
    design = (train - mean) / scale
    coef = np.linalg.solve(
        design.T @ design + 0.2 * np.eye(design.shape[1]), design.T @ (target - target.mean())
    )
    elite = sorted(valid, key=lambda v: v["median_us"])[:3]
    neighbors = [
        cfg
        for cfg in remaining
        if any(sum(val != e["plan"][key] for key, val in asdict(cfg).items()) == 1 for e in elite)
    ]
    pool = neighbors or remaining
    chosen = min(
        pool, key=lambda cfg: (float(((np.asarray(_features(p, cfg)) - mean) / scale) @ coef), cfg)
    )
    remaining.remove(chosen)
    return chosen, "predicted_neighbor" if neighbors else "predicted_global"


def _paired(p, plan, expected, warmup, repeats, inner):
    ops = {"reference": prepare(p, Plan("segmented")), "selected": prepare(p, plan)}
    samples = {key: [] for key in ops}
    for fn in ops.values():
        _check(expected, fn())
        for _ in range(warmup):
            fn()
    for i in range(repeats):
        for key in ("reference", "selected") if i % 2 == 0 else ("selected", "reference"):
            us, last = _time_us(p, ops[key], inner)
            _check(expected, last)
            samples[key].append(us)
    base, selected = (statistics.median(samples[key]) for key in ("reference", "selected"))
    return {
        "reference_us": samples["reference"],
        "selected_us": samples["selected"],
        "reference_median_us": base,
        "selected_median_us": selected,
        "reference_over_selected": base / selected,
        "rows_per_second": len(p.x) * 1e6 / selected,
    }


@torch.inference_mode()
def tune(p: Problem, *, backend="auto", trials=12, warmup=3, repeats=9, inner=3, record=None):
    """Return a reusable plan and an audit trail. Search scores are measured medians."""
    if trials < 1 or warmup < 0 or repeats < 1 or inner < 1:
        raise ValueError("positive trials, repeats, inner and nonnegative warmup required")
    expected = reference(p, precise=True)
    if not bool(torch.isfinite(expected).all()):
        raise ValueError("non-finite reference output")
    remaining = candidates(p, backend)
    rows = []
    while remaining and len(rows) < trials:
        plan, strategy = _next(p, remaining, rows)
        row = _measure(p, plan, expected, warmup, repeats, inner)
        row.update(strategy=strategy, trial=len(rows))
        rows.append(row)
        if record is not None:
            record(row)
    choice = select_valid(rows)
    plan = Plan(**choice["plan"])
    comparison = _paired(p, plan, expected, warmup, repeats, inner)
    return {
        "shape_key": p.key,
        "plan": asdict(plan),
        "trials": rows,
        "comparison": comparison,
        "validation_compute_dtype": "float64",
        "timing": "synchronized wall time including dispatch and output allocation, resident inputs",
        "warmup": warmup,
        "repeats": repeats,
        "inner": inner,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(p.x.device) if p.x.is_cuda else "cpu",
        "threads": torch.get_num_threads(),
        "rtol": _tolerance(p.x.dtype)[0],
        "atol": _tolerance(p.x.dtype)[1],
    }


class Dispatcher:
    """Tune on first use of a workload. Rebuild bindings for every new input."""

    def __init__(self, **options):
        self.options = options
        self.results = {}

    @torch.inference_mode()
    def __call__(self, p: Problem):
        if p.key not in self.results:
            self.results[p.key] = tune(p, **self.options)
        return prepare(p, Plan(**self.results[p.key]["plan"]))()
