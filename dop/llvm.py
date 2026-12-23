"""TVM tensor expressions for both stages of low-rank adapter application."""

from __future__ import annotations


def prepare_tvm(p, plan):
    import torch

    if p.x.device.type != "cpu" or p.x.dtype != torch.float32:
        raise ValueError("TVM LLVM requires float32 CPU inputs")
    import tvm
    from tvm import te

    t, n, k, r, o = p.key[:5]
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
    for name in ("shrink", "expand"):
        block = sch.get_sblock(name)
        rows, cols, reduce = sch.get_loops(block)
        ro, ri = sch.split(rows, factors=[None, plan.rows])
        co, ci = sch.split(cols, factors=[None, plan.cols])
        sch.reorder(ro, co, reduce, ri, ci)
        sch.unroll(ri)
        sch.vectorize(ci)

    module = tvm.compile(sch.mod, target="llvm")
    # Export an independent tensor for every invocation to avoid aliasing
    # an earlier result. All arguments use the runtime's DLPack bridge.
    inputs = [
        tvm.runtime.from_dlpack(v.detach().contiguous())
        for v in (p.x, p.a, p.b, p.layout.tokens("cpu"))
    ]
    fn = module["main"]

    def run():
        result = torch.empty((t, o), dtype=torch.float32)
        fn(*inputs, tvm.runtime.from_dlpack(result))
        return p.finish(result)

    return run
