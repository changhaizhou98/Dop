"""Dop Sections 3.4-3.5. Evolve legal SGMV programs using measured throughput."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, fields, replace

import numpy as np

from .operators import Plan, Problem


def statement_features(problem: Problem, plan: Plan) -> np.ndarray:
    """One feature vector for each innermost computation in the schedule.

    Use the actual segment lengths, tile counts and a static traffic estimate.
    Features describe the generated program, independent of its measured speed.
    """
    t, _, k, r, o = problem.key[:5]
    width = problem.x.element_size()
    segments = problem.layout.segments
    lengths = [hi - lo for lo, hi, _ in segments]
    fused = plan.backend == "triton_fused"
    gpu = plan.backend in {"triton", "triton_fused"}
    rows = []

    def emit(kind, m, n, inner, warps, outputs, depth, parts=1):
        if gpu or plan.backend == "rows":
            tiles = sum(math.ceil(v / m) for v in lengths)
        elif plan.backend == "segmented":
            tiles = len(segments)
        else:
            tiles = math.ceil(t / m)
        columns = math.ceil(outputs / n)
        ops = 2 * t * depth * outputs
        # Inner computation traffic per tile including the output write.
        read = width * (columns * t * depth + tiles * depth * outputs)
        writes = width * t * outputs * parts
        if kind == "shrink" and fused:
            writes = 0
        if kind == "expand" and fused:
            read = width * tiles * depth * outputs
        if kind == "combine":
            ops, read, writes = t * outputs * depth, 4 * t * outputs * depth, t * outputs * width
        if kind == "gather":
            ops, read, writes = 0, t * depth * outputs * width, t * depth * outputs * width
        if kind == "finish":
            ops, read, writes = (
                t * outputs,
                t * outputs * width * (1 + int(problem.residual is not None)),
                t * outputs * width,
            )
        traffic = read + writes
        rows.append(
            [
                1.0,
                *[float(kind == s) for s in ("shrink", "expand", "combine", "gather", "finish")],
                *[
                    float(plan.backend == s)
                    for s in ("segmented", "rows", "batched", "tvm", "triton", "triton_fused")
                ],
                math.log2(m),
                math.log2(n),
                math.log2(inner),
                math.log2(warps),
                math.log2(parts),
                float(plan.stages),
                float(plan.local),
                float(plan.parallel),
                float(plan.fuse_add),
                math.log2(tiles),
                math.log2(columns),
                math.log2(ops + 1),
                math.log2(traffic + 1),
                math.log2(ops / max(traffic, 1) + 1),
                tiles * m / t,
                columns * n / outputs,
                math.ceil(depth / (parts * inner)) * parts * inner / depth,
                math.log2(m * n / warps),
                math.log2(1 + len(set(problem.layout.adapters))),
                math.log2(1 + max(lengths)),
                math.log2(1 + len(lengths)),
            ]
        )

    m = plan.rows or 1
    n = plan.cols or 1
    warps = plan.warps or 1
    br = max(16, 1 << (r - 1).bit_length())
    if plan.backend == "batched":
        emit("gather", 1, r, k, 1, r, k)
        emit("gather", 1, o, r, 1, o, r)
    shrink_n = (br if fused else min(64, br)) if gpu else n
    emit("shrink", m, shrink_n, plan.reduction or 1, warps, r, k)
    bk = min(plan.reduction, max(16, br // plan.split_k)) if gpu else 1
    emit(
        "expand",
        plan.expand_rows or m,
        plan.expand_cols or n,
        bk,
        plan.expand_warps or warps,
        o,
        r,
        plan.split_k,
    )
    if plan.split_k > 1:
        emit("combine", 1, 256, plan.split_k, 1, o, plan.split_k)
    if not plan.fuse_add and (problem.residual is not None or problem.scale != 1.0):
        emit("finish", 1, o, 1, 1, o, 1)
    return np.asarray(rows, dtype=np.float64)


@dataclass(frozen=True)
class ThroughputModel:
    """Shared linear statement predictor. Training labels are measured rows/s."""

    coefficients: np.ndarray

    @classmethod
    def fit(cls, programs, throughputs):
        # Sum statement features before fitting, which for linear f is
        # exactly sum_s f(s). Scaling both sides by sqrt(y) gives the
        # paper's y * (sum_s f(s) - y)^2 objective without a log transform.
        design = np.stack([features.sum(0) for features in programs])
        y = np.asarray(throughputs, dtype=np.float64)
        if y.shape != (len(design),) or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError("need one positive finite measured throughput per program")
        scale = np.maximum(np.abs(design).max(0), 1.0)
        weights = np.sqrt(y / y.max())
        solution, *_ = np.linalg.lstsq((design / scale) * weights[:, None], y * weights, rcond=None)
        return cls(solution / scale)

    def predict(self, statements):
        return float(np.sum(statements @ self.coefficients))


def crossover(shrink: Plan, expand: Plan) -> Plan:
    """Inherit the producer and consumer nodes with compatible intermediate layouts."""
    if shrink.backend != expand.backend:
        raise ValueError("cross only compatible program structures")
    if shrink.backend == "tvm":
        return replace(
            shrink,
            expand_rows=expand.expand_rows,
            expand_cols=expand.expand_cols,
            parallel=expand.parallel,
            local=expand.local,
        )
    if shrink.backend in {"triton", "triton_fused"}:
        return replace(
            shrink,
            cols=expand.cols,
            expand_rows=expand.expand_rows,
            expand_warps=expand.expand_warps,
            split_k=expand.split_k,
            fuse_add=expand.fuse_add,
        )
    return shrink


class Evolution:
    """Random initial annotations followed by elitism, mutation and node crossover."""

    def __init__(self, problem, plans, seed):
        self.problem = problem
        self.rng = random.Random(seed)
        self.plans = list(dict.fromkeys(plans))
        self.legal = set(self.plans)
        self.features = {}
        self.axes = {
            field.name: sorted({getattr(p, field.name) for p in self.plans})
            for field in fields(Plan)
        }
        self.by_sketch = defaultdict(list)
        for plan in self.plans:
            self.by_sketch[plan.sketch].append(plan)

    def sample(self, remaining, count):
        # Uniformly sample a legal annotation within a sketch. Cycle
        # across sketches before repeating one with many annotations.
        available = {k: [p for p in v if p in remaining] for k, v in self.by_sketch.items()}
        result = []
        while len(result) < count:
            keys = [k for k, v in available.items() if v]
            if not keys:
                break
            self.rng.shuffle(keys)
            for key in keys:
                choices = available[key]
                result.append(choices.pop(self.rng.randrange(len(choices))))
                if len(result) == count:
                    break
        return result

    def features_of(self, plan):
        if plan not in self.features:
            self.features[plan] = statement_features(self.problem, plan)
        return self.features[plan]

    def mutate(self, parent):
        # Tile sizes, thread ownership, compiler annotations and computation
        # location are changed only when there is a legal resulting schedule.
        names = list(self.axes)
        self.rng.shuffle(names)
        for name in names:
            if name == "backend":
                continue
            values = [v for v in self.axes[name] if v != getattr(parent, name)]
            self.rng.shuffle(values)
            for value in values:
                try:
                    child = replace(parent, **{name: value})
                except ValueError:
                    continue
                if child in self.legal:
                    return child
        return parent

    def propose(self, measured, remaining, count, iterations, population):
        """Generate an unmeasured batch. Predictions only order hardware trials."""
        valid = [row for row in measured if row["valid"]]
        if len(valid) < 2:
            return [(p, "initial", None) for p in self.sample(remaining, count)], None
        trained = [Plan(**row["plan"]) for row in valid]
        y = [row["rows_per_second"] for row in valid]
        model = ThroughputModel.fit([self.features_of(p) for p in trained], y)
        estimates = {}

        def score(p):
            if p not in estimates:
                estimates[p] = model.predict(self.features_of(p))
            return estimates[p]

        observed = dict(zip(trained, y, strict=True))
        elite = sorted(trained, key=observed.__getitem__, reverse=True)[: max(1, population // 3)]
        fresh = self.sample(remaining, max(count, population - len(elite)))
        pool = {p: "sample" for p in fresh}
        active = [*elite, *fresh]
        stats = {
            "training_programs": len(valid),
            "mutation_iterations": iterations,
            "mutations": 0,
            "crossovers": 0,
        }

        def parent(group):
            return max(self.rng.choices(group, k=3), key=score)

        for i in range(iterations):
            first = parent(active)
            mates = [p for p in active if p.backend == first.backend and p != first]
            child = None
            if mates and i % 2 == 0:
                second = parent(mates)
                mixed = crossover(first, second)
                if mixed in self.legal and mixed not in (first, second):
                    child = mixed
                    source = "crossover"
                    stats["crossovers"] += 1
            if child is None:
                child = self.mutate(first)
                source = "mutation"
                if child != first:
                    stats["mutations"] += 1
            if child in remaining:
                pool.setdefault(child, source)
                if child not in active:
                    active.append(child)
            # Keep measured elites plus strong predicted children, and
            # periodically introduce a fresh program from the wider space.
            if len(active) > population:
                children = sorted((p for p in active if p not in elite), key=score, reverse=True)
                active = [*elite, *children[: population - len(elite)]]
            if (i + 1) % population == 0:
                new = self.rng.choice(self.plans)
                if new in remaining and new not in active:
                    active[-1] = new
                    pool.setdefault(new, "sample")
        ranked = sorted(pool, key=score, reverse=True)[:count]
        stats["unmeasured_pool"] = len(pool)
        return [(p, "predicted_" + pool[p], score(p)) for p in ranked], stats
