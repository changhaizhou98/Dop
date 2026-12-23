from dataclasses import replace

import pytest
import torch

from dop import Layout, Plan, Problem, candidates, lora_sgmv, prepare, reference


def problem(dtype=torch.float64, device="cpu", scale=-0.375):
    rng = torch.Generator().manual_seed(11)

    def draw(*dims):
        return torch.randn(*dims, generator=rng, dtype=dtype).to(device)

    return Problem(
        draw(9, 13),
        draw(3, 13, 5),
        draw(3, 5, 27),
        Layout((0, 0, 2, 5, 5, 7, 9), (0, 1, 0, 2, 1, 2)),
        draw(9, 27),
        scale,
    )


def oracle(p):
    # Independent row-wise calculation with explicit adapter IDs.
    ids = [1, 1, 0, 0, 0, 1, 1, 2, 2]
    rows = [p.x[i].double() @ (p.a[j].double() @ p.b[j].double()) for i, j in enumerate(ids)]
    out = p.scale * torch.stack(rows)
    if p.residual is not None:
        out += p.residual.double()
    return out.to(p.x.dtype)


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.0, -0.375])
def test_reference_and_all_torch_plans(residual, scale):
    p = problem(scale=scale)
    if not residual:
        p = replace(p, residual=None)
    before = [t.clone() for t in (p.x, p.a, p.b)]
    expected = oracle(p)
    torch.testing.assert_close(reference(p), expected)
    for plan in candidates(p, "torch"):
        y = lora_sgmv(p.x, p.a, p.b, p.layout, residual=p.residual, scale=p.scale, plan=plan)
        torch.testing.assert_close(y, expected)
        if residual:
            assert y.data_ptr() != p.residual.data_ptr()
        assert all(torch.equal(t, u) for t, u in zip(before, (p.x, p.a, p.b), strict=True))


def test_strided_inputs_and_reusable_bindings():
    p = problem()
    other = replace(p, x=p.x.T.contiguous().T)
    assert other.key != p.key
    for plan in candidates(p, "torch"):
        bound = prepare(other, plan)
        first = bound()
        second = bound()
        assert first.data_ptr() != second.data_ptr()
        torch.testing.assert_close(second, oracle(p))


@pytest.mark.parametrize(
    "offsets,ids",
    [
        ((1, 3), (0,)),
        ((0, 2, 1), (0, 1)),
        ((0, 1), ()),
        ((0, 0), (0,)),
        ((0, 1), (-1,)),
        ((0, 1), (False,)),
        ((0, 1.5), (0,)),
    ],
)
def test_reject_invalid_layout(offsets, ids):
    with pytest.raises((TypeError, ValueError)):
        Layout(offsets, ids)


def test_invalid_problem_or_schedule():
    p = problem()
    for changes in [
        {"layout": Layout((0, 9), (3,))},
        {"layout": Layout((0, 7), (0,))},
        {"b": p.b[:, :, :0]},
        {"x": p.x.float()},
        {"residual": p.x},
        {"scale": float("nan")},
    ]:
        with pytest.raises(ValueError):
            replace(p, **changes)
    with pytest.raises(ValueError):
        Plan("triton", 16, 32, 17, 2)
    with pytest.raises(ValueError, match="CUDA"):
        prepare(p, Plan("triton", 16, 32, 16, 2))
    with pytest.raises(ValueError, match="float32"):
        prepare(p, Plan("tvm", 1, 4))


def test_llvm_tail_masks_and_output_ownership():
    pytest.importorskip("tvm")
    p = problem(dtype=torch.float32)
    for plan in (Plan("tvm", 1, 1), Plan("tvm", 4, 8)):
        fn = prepare(p, plan)
        a = fn()
        b = fn()
        torch.testing.assert_close(a, oracle(p), rtol=2e-4, atol=2e-5)
        assert a.data_ptr() != b.data_ptr()
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["triton", "triton_fused"])
def test_gpu_ragged_tiles(backend):
    pytest.importorskip("triton")
    p = problem(torch.float32, "cuda")
    y = prepare(p, Plan(backend, 16, 32, 16, 2))()
    torch.testing.assert_close(y, oracle(p), rtol=2e-4, atol=2e-5)


def test_layout_from_ids_preserves_disjoint_runs():
    ids = torch.tensor([1, 1, 0, 0, 0, 1, 1, 2, 2])
    layout = Layout.from_ids(ids)
    assert layout == Layout((0, 2, 5, 7, 9), (1, 0, 1, 2))
    p = problem()
    torch.testing.assert_close(reference(replace(p, layout=layout)), oracle(p))
    with pytest.raises(ValueError):
        Layout.from_ids([])
    with pytest.raises(TypeError):
        Layout.from_ids([1, True])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_direct_api_when_process_defaults_to_tf32():
    pytest.importorskip("triton")
    from dop import Dispatcher

    gen = torch.Generator(device="cuda").manual_seed(11)

    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float32)

    p = Problem(
        draw(9, 13),
        draw(3, 13, 5) / 13**0.5,
        draw(3, 5, 27) / 5**0.5,
        Layout.from_ids([1, 1, 0, 0, 0, 1, 1, 2, 2]),
        draw(9, 27),
        -0.375,
    )
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        expected = oracle(p)
        torch.testing.assert_close(reference(p, precise=True), expected, atol=2e-5, rtol=2e-4)
        for plan in [
            Plan("segmented"),
            Plan("triton", 16, 32, 16, 2),
            Plan("triton_fused", 16, 32, 16, 2),
        ]:
            torch.testing.assert_close(prepare(p, plan)(), expected, atol=2e-5, rtol=2e-4)
        dispatch = Dispatcher(backend="triton", trials=4, repeats=2, inner=1)
        torch.testing.assert_close(dispatch(p), expected, atol=2e-5, rtol=2e-4)
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_llvm_unaligned_and_strided_inputs_are_refreshed():
    pytest.importorskip("tvm")
    from dop.llvm import _compile

    p = problem(dtype=torch.float32)
    x = torch.empty(p.x.numel() + 1)[1:].view_as(p.x)
    x.copy_(p.x)
    assert x.is_contiguous() and x.data_ptr() % 64 != 0
    a = p.a.transpose(1, 2).contiguous().transpose(1, 2)
    assert not a.is_contiguous()
    p = replace(p, x=x, a=a)
    plan = Plan("tvm", 4, 8)
    run = prepare(p, plan)
    first = run()
    torch.testing.assert_close(first, oracle(p), rtol=2e-4, atol=2e-5)
    p.x.add_(1)
    p.a.mul_(0.25)
    second = run()
    torch.testing.assert_close(second, oracle(p), rtol=2e-4, atol=2e-5)
    assert not torch.equal(first, second)
    hits = _compile.cache_info().hits
    other = problem(dtype=torch.float32)
    torch.testing.assert_close(prepare(other, plan)(), oracle(other), rtol=2e-4, atol=2e-5)
    assert _compile.cache_info().hits == hits + 1
