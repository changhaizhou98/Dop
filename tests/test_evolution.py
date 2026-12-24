"""Section 3 numerical, search and hardware checks."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from dop import Layout, Plan, Problem, candidates, prepare, reference, tune
from dop.cli import workload_ids
from dop.evolution import Evolution, ThroughputModel, crossover, statement_features


def ragged(device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(27)

    def draw(*dims):
        return torch.randn(*dims, generator=g).to(device=device, dtype=dtype)

    return Problem(
        draw(21, 35),
        draw(3, 35, 37) / 35**0.5,
        draw(3, 37, 51) / 37**0.5,
        Layout((0, 0, 1, 19, 20, 21), (2, 1, 0, 1, 2)),
        draw(51, 21).T,
        -0.375,
    )


def test_cost_model_is_throughput_weighted_and_additive():
    features = [np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0]]), np.array([[1.0, 1.0]])]
    y = np.array([1.0, 4.0, 3.0])
    design = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    expected = np.linalg.solve(design.T @ np.diag(y) @ design, design.T @ (y * y))
    model = ThroughputModel.fit(features, y)
    np.testing.assert_allclose(model.coefficients, expected)
    np.testing.assert_allclose([model.predict(x) for x in features], design @ expected)
    with pytest.raises(ValueError):
        ThroughputModel.fit(features, [1.0, 0.0, 2.0])


def test_structural_and_per_node_choices():
    p = ragged()
    plans = candidates(p, "triton")
    a = Plan("triton", 16, 32, 16, 2, expand_rows=16, expand_warps=2, stages=2)
    b = Plan(
        "triton", 64, 64, 32, 4, expand_rows=32, expand_warps=4, stages=4, split_k=2, fuse_add=True
    )
    child = crossover(a, b)
    assert child in plans and child != a and child != b
    assert child.rows == a.rows and child.reduction == a.reduction and child.stages == a.stages
    assert child.cols == b.cols and child.expand_rows == b.expand_rows and child.fuse_add
    assert child.split_k == 2 and child.expand_warps == 4
    assert len(statement_features(p, b)) == 3
    e = Evolution(p, plans, seed=10)
    for _ in range(50):
        q = e.mutate(b)
        assert q != b and q in e.legal
    with pytest.raises(ValueError):
        crossover(a, Plan("triton_fused", 16, 32, 16, 2))
    with pytest.raises(ValueError):
        Plan("triton_fused", 16, 32, 16, 2, split_k=2)


def test_workloads_are_reproducible_and_preserve_request_order():
    for pattern in ("distinct", "uniform", "skewed", "identical"):
        ids, n = workload_ids(pattern, 125, 16, 8)
        assert (ids, n) == workload_ids(pattern, 125, 16, 8)
        assert Layout.from_ids(ids).tokens("cpu").tolist() == ids
        if pattern == "distinct":
            assert n == len(set(ids)) == 125
        if pattern == "uniform":
            assert n == 12 and max(ids) < n
        if pattern == "identical":
            assert ids == [0] * 125 and n == 1
        if pattern == "skewed":
            assert n == 16 and ids.count(0) > ids.count(15)


@pytest.mark.parametrize("local,parallel", [(True, False), (False, True), (True, True)])
def test_independent_llvm_loops(local, parallel):
    pytest.importorskip("tvm")
    p = ragged()
    plan = Plan("tvm", 2, 4, expand_rows=4, expand_cols=8, local=local, parallel=parallel)
    torch.testing.assert_close(prepare(p, plan)(), reference(p, precise=True), rtol=2e-4, atol=2e-5)


def test_hardware_batches_update_the_cost_model():
    p = ragged()
    result = tune(
        p, trials=6, warmup=1, repeats=3, inner=1, measurement_batch=1, mutation_iterations=30
    )
    updates = result["search"]["updates"]
    assert [u["training_programs"] for u in updates] == [3, 4, 5]
    assert sum(u["mutation_iterations"] for u in updates) == 30
    for row in result["trials"]:
        assert row["rows_per_second"] == pytest.approx(len(p.x) * 1e6 / row["median_us"])
    assert result["plan"] == max(result["trials"], key=lambda row: row["rows_per_second"])["plan"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("parts", [1, 2, 4])
@pytest.mark.parametrize("fuse_add", [True, False])
def test_cuda_split_expand_and_strided_residual(parts, fuse_add):
    pytest.importorskip("triton")
    p = ragged("cuda")
    plan = Plan(
        "triton",
        16,
        64,
        32,
        2,
        expand_rows=32,
        expand_warps=4,
        stages=2,
        split_k=parts,
        fuse_add=fuse_add,
    )
    original = p.residual.clone()
    run = prepare(p, plan)
    for _ in range(2):
        torch.testing.assert_close(run(), reference(p, precise=True), rtol=2e-4, atol=2e-5)
    assert torch.equal(original, p.residual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_cuda_epilogue_and_scale_without_residual(dtype):
    pytest.importorskip("triton")
    p = ragged("cuda", dtype)
    for case in [p, replace(p, residual=None)]:
        plan = Plan("triton_fused", 16, 64, 16, 4, stages=2, fuse_add=True)
        atol, rtol = {
            torch.float32: (2e-5, 2e-4),
            torch.float16: (3e-3, 1e-2),
            torch.bfloat16: (3e-2, 4e-2),
        }[dtype]
        torch.testing.assert_close(
            prepare(case, plan)(), reference(case, precise=True), atol=atol, rtol=rtol
        )
