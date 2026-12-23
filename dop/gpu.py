"""Triton SGMV with explicit tile ownership and masks for ragged segments."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sgmv(
    x,
    weights,
    out,
    tile_map,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    start = tl.load(tile_map + tile * 3)
    end = tl.load(tile_map + tile * 3 + 1)
    adapter = tl.load(tile_map + tile * 3 + 2).to(tl.int64)
    rows = start + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + tl.arange(0, BK)
        lhs = tl.load(
            x + rows[:, None].to(tl.int64) * K + inner[None, :],
            mask=(rows[:, None] < end) & (inner[None, :] < K),
            other=0.0,
        )
        rhs = tl.load(
            weights + (adapter * K + inner[:, None]) * N + cols[None, :],
            mask=(inner[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(lhs, rhs, input_precision="ieee")
    tl.store(
        out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        mask=(rows[:, None] < end) & (cols[None, :] < N),
    )


@triton.jit
def _fused(
    x,
    a,
    b,
    y,
    tile_map,
    K: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Each program owns a row tile inside one segment. Keep the result
    # of X @ A in registers for every output tile of this segment.
    tile = tl.program_id(0)
    start = tl.load(tile_map + tile * 3)
    end = tl.load(tile_map + tile * 3 + 1)
    adapter = tl.load(tile_map + tile * 3 + 2).to(tl.int64)
    rows = (start + tl.arange(0, BM)).to(tl.int64)
    rank = tl.arange(0, BR)
    hidden = tl.zeros((BM, BR), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + tl.arange(0, BK)
        xs = tl.load(
            x + rows[:, None] * K + inner[None, :],
            mask=(rows[:, None] < end) & (inner[None, :] < K),
            other=0.0,
        )
        wa = tl.load(
            a + (adapter * K + inner[:, None]) * R + rank[None, :],
            mask=(inner[:, None] < K) & (rank[None, :] < R),
            other=0.0,
        )
        hidden += tl.dot(xs, wa, input_precision="ieee")
    left = hidden.to(x.dtype.element_ty)
    for group in range(tl.cdiv(N, BN)):
        cols = group * BN + tl.arange(0, BN)
        wb = tl.load(
            b + (adapter * R + rank[:, None]) * N + cols[None, :],
            mask=(rank[:, None] < R) & (cols[None, :] < N),
            other=0.0,
        )
        val = tl.dot(left, wb, input_precision="ieee")
        tl.store(
            y + rows[:, None] * N + cols[None, :],
            val,
            mask=(rows[:, None] < end) & (cols[None, :] < N),
        )


def prepare_triton(p, plan):
    if p.x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("supported CUDA types are float16, bfloat16 and float32")
    if not all(t.is_contiguous() for t in (p.x, p.a, p.b)):
        raise ValueError("Triton expects contiguous x, A and B")
    t, _, k, r, o = p.key[:5]
    bm, bn, bk = plan.rows, plan.cols, plan.reduction
    tiles = [(start, hi, idx) for lo, hi, idx in p.layout.segments for start in range(lo, hi, bm)]
    mapping = torch.tensor(tiles, dtype=torch.int64, device=p.x.device)
    hidden_cols = min(bn, max(16, triton.next_power_of_2(r)))
    inner = min(bk, max(16, triton.next_power_of_2(r)))

    if plan.backend == "triton_fused":
        if r > 64:
            raise ValueError("fused projection supports ranks up to 64")
        br = max(16, triton.next_power_of_2(r))

        def fused():
            with torch.cuda.device(p.x.device):
                y = p.x.new_empty((t, o))
                _fused[(len(tiles),)](
                    p.x, p.a, p.b, y, mapping, k, r, o, bm, br, bn, bk, num_warps=plan.warps
                )
                return p.finish(y)

        return fused

    def run():
        with torch.cuda.device(p.x.device):
            h = p.x.new_empty((t, r))
            y = p.x.new_empty((t, o))
            _sgmv[(len(tiles), triton.cdiv(r, hidden_cols))](
                p.x, p.a, h, mapping, k, r, bm, hidden_cols, bk, num_warps=plan.warps
            )
            _sgmv[(len(tiles), triton.cdiv(o, bn))](
                h, p.b, y, mapping, r, o, bm, bn, inner, num_warps=plan.warps
            )
            return p.finish(y)

    return run
