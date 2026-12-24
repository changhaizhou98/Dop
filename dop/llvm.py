"""TVM tensor expressions for both stages of low-rank adapter application."""

from __future__ import annotations

from functools import lru_cache


@lru_cache
def _compile(shape, plan):
    """Cache generated code only, never input buffers or results."""
    import tvm
    from tvm import te

    t, n, k, r, o = shape
    x = te.placeholder((t, k), "float32", "x")
    a = te.placeholder((n, k, r), "float32", "a")
    b = te.placeholder((n, r, o), "float32", "b")
    ids = te.placeholder((t,), "int32", "adapter")
    i = te.reduce_axis((0, k), "i")
    j = te.reduce_axis((0, r), "j")
    hidden = te.compute(
        (t, r), lambda s, h: te.sum(x[s, i] * a[ids[s], i, h], axis=i), name="shrink"
    )
    out = te.compute(
        (t, o), lambda s, c: te.sum(hidden[s, j] * b[ids[s], j, c], axis=j), name="expand"
    )
    sch = tvm.s_tir.Schedule(te.create_prim_func([x, a, b, ids, out]))

    def tile(block, m, n, parallel):
        rows, cols, reduce = sch.get_loops(block)[-3:]
        ro, ri = sch.split(rows, factors=[None, m])
        co, ci = sch.split(cols, factors=[None, n])
        sch.reorder(ro, co, reduce, ri, ci)
        if parallel:
            sch.parallel(ro)
        sch.unroll(ri)
        sch.vectorize(ci)
        return ro

    shrink, expand = sch.get_sblock("shrink"), sch.get_sblock("expand")
    outer = tile(
        expand, plan.expand_rows or plan.rows, plan.expand_cols or plan.cols, plan.parallel
    )
    if plan.local:
        sch.compute_at(shrink, outer, preserve_unit_loops=True)
    tile(shrink, plan.rows, plan.cols, plan.parallel and not plan.local)

    return tvm.compile(sch.mod, target="llvm")


def prepare_tvm(p, plan):
    import torch

    if p.x.device.type != "cpu" or p.x.dtype != torch.float32:
        raise ValueError("TVM LLVM requires float32 CPU inputs")
    import tvm

    shape = p.key[:5]
    module = _compile(shape, plan)
    fn = module["main"]
    inputs = []
    copies = []
    for value in (p.x, p.a, p.b, p.layout.tokens("cpu")):
        tensor = value.detach()
        # DLPack requires 64-byte alignment for these TVM buffers. Contiguous
        # PyTorch views and tensors backed by NumPy may start at an offset.
        if not tensor.is_contiguous() or tensor.data_ptr() % 64:
            aligned = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu")
            copies.append((aligned, tensor))
            tensor = aligned
        inputs.append(tvm.runtime.from_dlpack(tensor))

    def run():
        # Refresh staged values on each call, including timed invocations.
        for dst, src in copies:
            dst.copy_(src)
        result = torch.empty((shape[0], shape[4]), dtype=torch.float32, device="cpu")
        fn(*inputs, tvm.runtime.from_dlpack(result))
        return p.finish(result)

    return run
