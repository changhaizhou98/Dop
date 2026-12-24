"""Triton implementations of the shrink, expand and accumulation nodes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _write(
    out,
    residual,
    offsets,
    rhs_offsets,
    mask,
    value,
    scale,
    EPILOGUE: tl.constexpr,
    ADD: tl.constexpr,
):
    if EPILOGUE:
        value = value * scale
        if ADD:
            value += tl.load(residual + rhs_offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + offsets, value, mask=mask)


@triton.jit
def _sgmv(
    x,
    weights,
    out,
    tile_map,
    residual,
    scale,
    T: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
    EPILOGUE: tl.constexpr,
    ADD: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
):
    tile = tl.program_id(0)
    start = tl.load(tile_map + tile * 3)
    end = tl.load(tile_map + tile * 3 + 1)
    adapter = tl.load(tile_map + tile * 3 + 2).to(tl.int64)
    rows = (start + tl.arange(0, BM)).to(tl.int64)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    # Each grid plane owns one disjoint reduction interval. Ragged ranks
    # need both a per-plane upper bound and masks for the last row tile.
    begin = (K * part) // PARTS
    limit = (K * (part + 1)) // PARTS
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(K, PARTS * BK)):
        inner = begin + block * BK + tl.arange(0, BK)
        lhs = tl.load(
            x + rows[:, None] * K + inner[None, :],
            mask=(rows[:, None] < end) & (inner[None, :] < limit),
            other=0.0,
        )
        rhs = tl.load(
            weights + (adapter * K + inner[:, None]) * N + cols[None, :],
            mask=(inner[:, None] < limit) & (cols[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(lhs, rhs, input_precision="ieee")
    mask = (rows[:, None] < end) & (cols[None, :] < N)
    offsets = (part.to(tl.int64) * T + rows[:, None]) * N + cols[None, :]
    rhs_offsets = rows[:, None] * RS0 + cols[None, :] * RS1
    _write(out, residual, offsets, rhs_offsets, mask, acc, scale, EPILOGUE, ADD)


@triton.jit
def _combine(
    partials,
    out,
    residual,
    scale,
    T: tl.constexpr,
    N: tl.constexpr,
    PARTS: tl.constexpr,
    EPILOGUE: tl.constexpr,
    ADD: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < T * N
    result = tl.zeros((BLOCK,), tl.float32)
    for part in tl.static_range(PARTS):
        result += tl.load(partials + offsets + part * T * N, mask=mask, other=0.0)
    rhs_offsets = (offsets // N) * RS0 + (offsets % N) * RS1
    _write(out, residual, offsets, rhs_offsets, mask, result, scale, EPILOGUE, ADD)


@triton.jit
def _fused(
    x,
    a,
    b,
    y,
    tile_map,
    residual,
    scale,
    K: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EPILOGUE: tl.constexpr,
    ADD: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
):
    # A single program retains a complete low-rank tile on chip.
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
        offsets = rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < end) & (cols[None, :] < N)
        rhs_offsets = rows[:, None] * RS0 + cols[None, :] * RS1
        _write(y, residual, offsets, rhs_offsets, mask, val, scale, EPILOGUE, ADD)


def prepare_triton(p, plan):
    if p.x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("supported CUDA types are float16, bfloat16 and float32")
    if not all(t.is_contiguous() for t in (p.x, p.a, p.b)):
        raise ValueError("Triton expects contiguous x, A and B")
    t, _, k, r, o = p.key[:5]
    bm, bn, bk = plan.rows, plan.cols, plan.reduction
    if plan.split_k > r:
        raise ValueError("split count exceeds the reduction length")

    def tiles(size):
        entries = [
            (start, hi, idx) for lo, hi, idx in p.layout.segments for start in range(lo, hi, size)
        ]
        return torch.tensor(entries, dtype=torch.int64, device=p.x.device)

    shrink = tiles(bm)
    br = max(16, triton.next_power_of_2(r))
    add = p.residual is not None
    rhs = p.residual if add else p.x
    sr, sc = rhs.stride()
    epilogue = plan.fuse_add
    stages = plan.stages or 3
    if plan.backend == "triton_fused":
        if r > 64:
            raise ValueError("fused projection supports ranks up to 64")

        def fused():
            with torch.cuda.device(p.x.device):
                y = p.x.new_empty((t, o))
                _fused[(len(shrink),)](
                    p.x,
                    p.a,
                    p.b,
                    y,
                    shrink,
                    rhs,
                    p.scale,
                    k,
                    r,
                    o,
                    bm,
                    br,
                    bn,
                    bk,
                    epilogue,
                    add,
                    sr,
                    sc,
                    num_warps=plan.warps,
                    num_stages=stages,
                )
                return y if epilogue else p.finish(y)

        return fused

    expand_rows = plan.expand_rows or bm
    expand = shrink if expand_rows == bm else tiles(expand_rows)
    expand_warps = plan.expand_warps or plan.warps
    hidden_cols = min(64, br)
    parts = plan.split_k
    inner = min(bk, max(16, triton.next_power_of_2(triton.cdiv(r, parts))))

    def run():
        with torch.cuda.device(p.x.device):
            h = p.x.new_empty((t, r))
            y = p.x.new_empty((t, o))
            _sgmv[(len(shrink), triton.cdiv(r, hidden_cols), 1)](
                p.x,
                p.a,
                h,
                shrink,
                rhs,
                1.0,
                t,
                k,
                r,
                bm,
                hidden_cols,
                bk,
                1,
                False,
                False,
                0,
                0,
                num_warps=plan.warps,
                num_stages=stages,
            )
            output = y if parts == 1 else p.x.new_empty((parts, t, o), dtype=torch.float32)
            _sgmv[(len(expand), triton.cdiv(o, bn), parts)](
                h,
                p.b,
                output,
                expand,
                rhs,
                p.scale,
                t,
                r,
                o,
                expand_rows,
                bn,
                inner,
                parts,
                epilogue and parts == 1,
                add,
                sr,
                sc,
                num_warps=expand_warps,
                num_stages=stages,
            )
            if parts > 1:
                _combine[(triton.cdiv(t * o, 256),)](
                    output, y, rhs, p.scale, t, o, parts, epilogue, add, sr, sc, 256
                )
            return y if epilogue else p.finish(y)

    return run
