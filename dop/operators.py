"""Inference operators for a batch partitioned into contiguous adapter segments."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral

import torch


@dataclass(frozen=True)
class Layout:
    """Offsets partition all rows. Adapter IDs can repeat and lengths can be zero."""

    offsets: tuple[int, ...]
    adapters: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "offsets", tuple(self.offsets))
        object.__setattr__(self, "adapters", tuple(self.adapters))
        if not self.adapters or len(self.offsets) != len(self.adapters) + 1:
            raise ValueError("need one more boundary than adapter IDs")
        if any(
            isinstance(v, bool) or not isinstance(v, Integral)
            for v in (*self.offsets, *self.adapters)
        ):
            raise TypeError("integer boundaries and adapter IDs required")
        if (
            self.offsets[0] != 0
            or self.offsets[-1] <= 0
            or any(a > b for a, b in zip(self.offsets, self.offsets[1:], strict=False))
        ):
            raise ValueError(
                "boundaries must start at zero, be nondecreasing and cover at least one row"
            )
        if min(self.adapters) < 0:
            raise ValueError("adapter IDs must be non-negative")

    @classmethod
    def from_ids(cls, ids) -> Layout:
        """Run-length encode one adapter ID per input row without sorting the batch."""
        if isinstance(ids, torch.Tensor):
            if ids.ndim != 1:
                raise ValueError("use a vector of adapter IDs")
            ids = ids.tolist()
        boundaries = [0]
        adapters = []
        for i, adapter in enumerate(ids):
            if isinstance(adapter, bool) or not isinstance(adapter, Integral):
                raise TypeError("expected integer adapter IDs")
            if not adapters or adapter != adapters[-1]:
                if adapters:
                    boundaries.append(i)
                adapters.append(int(adapter))
        if not adapters:
            raise ValueError("empty batch")
        boundaries.append(i + 1)
        return cls(tuple(boundaries), tuple(adapters))

    @property
    def segments(self):
        return tuple(
            (i, j, k)
            for i, j, k in zip(self.offsets[:-1], self.offsets[1:], self.adapters, strict=True)
            if j > i
        )

    def tokens(self, device):
        return torch.tensor(
            [k for i, j, k in self.segments for _ in range(i, j)], device=device, dtype=torch.int32
        )


@dataclass(frozen=True, order=True)
class Plan:
    backend: str
    rows: int = 0
    cols: int = 0
    reduction: int = 0
    warps: int = 0
    # A zero expansion annotation inherits its shrink counterpart.
    expand_rows: int = 0
    expand_cols: int = 0
    expand_warps: int = 0
    stages: int = 0
    split_k: int = 1
    fuse_add: bool = False
    local: bool = False
    parallel: bool = False

    @property
    def sketch(self):
        """Structural choices before loop and tile annotations."""
        return self.backend, self.local, self.split_k > 1, self.fuse_add

    def __post_init__(self):
        nums = (
            self.rows,
            self.cols,
            self.reduction,
            self.warps,
            self.expand_rows,
            self.expand_cols,
            self.expand_warps,
            self.stages,
            self.split_k,
        )
        if any(type(n) is not int or n < 0 for n in nums) or not self.split_k:
            raise ValueError("invalid schedule dimensions")
        if any(type(f) is not bool for f in (self.fuse_add, self.local, self.parallel)):
            raise ValueError("schedule switches must be boolean")
        if self.backend in {"segmented", "batched", "rows"} and (
            not any(nums[1:-1])
            and self.split_k == 1
            and not (self.fuse_add or self.local or self.parallel)
            and ((self.backend == "rows") == bool(self.rows))
        ):
            return
        if (
            self.backend == "tvm"
            and self.rows in (1, 2, 4, 8)
            and self.cols in (1, 2, 4, 8, 16, 32)
            and self.expand_rows in (0, 1, 2, 4, 8)
            and self.expand_cols in (0, 1, 2, 4, 8, 16, 32)
            and not any((self.reduction, self.warps, self.expand_warps, self.stages))
            and self.split_k == 1
            and not self.fuse_add
        ):
            return
        if (
            self.backend in {"triton", "triton_fused"}
            and self.rows in (16, 32, 64)
            and self.cols in (16, 32, 64, 128)
            and self.reduction in (16, 32, 64)
            and self.warps in (2, 4, 8)
            and self.stages in (0, 2, 3, 4)
            and not (self.local or self.parallel)
            and self.expand_cols == 0
        ):
            if (
                self.backend == "triton_fused"
                and self.split_k == 1
                and not self.expand_rows
                and not self.expand_warps
            ):
                return
            if (
                self.backend == "triton"
                and self.split_k in (1, 2, 4)
                and self.expand_rows in (0, 16, 32, 64)
                and self.expand_warps in (0, 2, 4, 8)
            ):
                return
        raise ValueError(f"invalid operator plan {self}")


@dataclass(frozen=True)
class Problem:
    x: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    layout: Layout
    residual: torch.Tensor | None = None
    scale: float = 1.0

    def __post_init__(self):
        if self.x.ndim != 2 or self.a.ndim != 3 or self.b.ndim != 3:
            raise ValueError("expected x[T,I], A[N,I,R], B[N,R,O]")
        n, i, r = self.a.shape
        if min(n, i, r, self.b.shape[2]) <= 0 or self.x.shape[1] != i or self.b.shape[:2] != (n, r):
            raise ValueError("incompatible or empty projection shapes")
        if self.x.shape[0] != self.layout.offsets[-1] or max(self.layout.adapters) >= n:
            raise ValueError("layout must cover all rows with valid adapter IDs")
        if self.residual is not None and self.residual.shape != (len(self.x), self.b.shape[-1]):
            raise ValueError("residual must have shape [T,O]")
        if not math.isfinite(self.scale):
            raise ValueError("scale must be finite")
        if self.x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("use a floating point tensor")
        for t in (self.a, self.b, self.residual):
            if t is not None and (t.device != self.x.device or t.dtype != self.x.dtype):
                raise ValueError("input tensors must have the same device and dtype")

    @property
    def key(self):
        return (
            self.x.shape[0],
            *self.a.shape,
            self.b.shape[-1],
            self.layout.offsets,
            self.layout.adapters,
            str(self.x.dtype),
            str(self.x.device),
            self.residual is not None,
            float(self.scale),
            tuple(t.stride() for t in (self.x, self.a, self.b, self.residual) if t is not None),
        )

    def finish(self, y):
        y = y * self.scale if self.scale != 1.0 else y
        return y if self.residual is None else y + self.residual


@contextmanager
def ieee_matmul(p: Problem):
    """Keep the comparison and the selected PyTorch plan on the same FP32 path."""
    previous = torch.get_float32_matmul_precision()
    change = p.x.dtype == torch.float32 and previous != "highest"
    if change:
        torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        if change:
            torch.set_float32_matmul_precision(previous)


def _bind_torch(p, op):
    def run():
        if p.x.dtype != torch.float32 or torch.get_float32_matmul_precision() == "highest":
            return op()
        with ieee_matmul(p):
            return op()

    return run


def reference(p: Problem, *, precise: bool = False) -> torch.Tensor:
    """Use FP64 for validation, including both contractions, scale and residual."""
    dtype = torch.float64 if precise else p.x.dtype

    def evaluate():
        blocks = [
            (p.x[lo:hi].to(dtype) @ p.a[k].to(dtype)) @ p.b[k].to(dtype)
            for lo, hi, k in p.layout.segments
        ]
        return p.finish(torch.cat(blocks)).to(p.x.dtype)

    if precise:
        return evaluate()
    return _bind_torch(p, evaluate)()


def prepare(p: Problem, plan: Plan) -> Callable[[], torch.Tensor]:
    """Bind a validated layout and resident tensors. Setup is outside each timed call."""
    if plan.backend == "segmented":
        slices = [(p.x[lo:hi], p.a[k], p.b[k]) for lo, hi, k in p.layout.segments]

        def segmented():
            return p.finish(torch.cat([(x @ a) @ b for x, a, b in slices]))

        return _bind_torch(p, segmented)
    if plan.backend == "batched":
        ids = p.layout.tokens(p.x.device)

        def batched():
            hidden = torch.bmm(p.x.unsqueeze(1), p.a.index_select(0, ids))
            return p.finish(torch.bmm(hidden, p.b.index_select(0, ids)).squeeze(1))

        return _bind_torch(p, batched)
    if plan.backend == "rows":
        chunks = [
            (start, min(end, start + plan.rows), k)
            for begin, end, k in p.layout.segments
            for start in range(begin, end, plan.rows)
        ]

        def tiled():
            result = p.x.new_empty((len(p.x), p.b.shape[-1]))
            for lo, hi, k in chunks:
                torch.mm(p.x[lo:hi] @ p.a[k], p.b[k], out=result[lo:hi])
            return p.finish(result)

        return _bind_torch(p, tiled)
    if plan.backend == "tvm":
        from .llvm import prepare_tvm

        return prepare_tvm(p, plan)
    if plan.backend in {"triton", "triton_fused"}:
        if p.x.device.type != "cuda":
            raise ValueError("Triton requires a CUDA input")
        from .gpu import prepare_triton

        return prepare_triton(p, plan)
    raise ValueError(f"unknown plan {plan}")


@torch.inference_mode()
def lora_sgmv(x, a, b, layout, *, residual=None, scale=1.0, plan=None):
    """Return residual + scale * x A[id] B[id] without mutating any input."""
    if plan is None:
        plan = Plan("segmented")
    return prepare(Problem(x, a, b, layout, residual, scale), plan)()


def candidates(p: Problem, backend: str) -> list[Plan]:
    """Derive graph sketches, then bind legal per-node loop annotations."""
    from itertools import product

    if backend == "auto":
        backend = "triton" if p.x.is_cuda else "torch"
    if backend == "torch":
        return [Plan("segmented"), Plan("batched")] + [Plan("rows", m) for m in (1, 4, 16, 64)]
    result = []
    if backend == "tvm":
        # Compute the intermediate globally or under an expand row tile.
        # Each contraction has independent unroll and vector widths.
        tiles = list(product((1, 2, 4, 8), (1, 4, 8, 16)))
        for local, parallel in product((False, True), repeat=2):
            for (m, n), (u, v) in product(tiles, repeat=2):
                if local and m > u:
                    continue
                result.append(
                    Plan("tvm", m, n, expand_rows=u, expand_cols=v, local=local, parallel=parallel)
                )
        return result
    if backend != "triton":
        raise ValueError("expected auto, torch, tvm or triton")
    rank = p.a.shape[-1]
    finish = [False, True] if p.residual is not None or p.scale != 1.0 else [False]
    # A fused graph keeps the intermediate entirely inside one program.
    if rank <= 64:
        for m, n, k, w, s, add in product(
            (16, 32, 64), (32, 64, 128), (16, 32, 64), (2, 4), (2, 4), finish
        ):
            result.append(Plan("triton_fused", m, n, k, w, stages=s, fuse_add=add))
    # Materialization permits independent thread ownership and split-K
    # reduction on expand. Only legal producer/consumer bindings are listed.
    splits = [s for s in (1, 2, 4) if s <= rank]
    for m, n, k, w, u, v, s, parts, add in product(
        (16, 32, 64),
        (32, 64, 128),
        (16, 32, 64),
        (2, 4),
        (16, 32, 64),
        (2, 4),
        (2, 4),
        splits,
        finish,
    ):
        result.append(
            Plan(
                "triton",
                m,
                n,
                k,
                w,
                expand_rows=u,
                expand_warps=v,
                stages=s,
                split_k=parts,
                fuse_add=add,
            )
        )
    return result
