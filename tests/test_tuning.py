import json
import statistics
from dataclasses import asdict, replace

import pytest
import torch

from dop import Dispatcher, Layout, Plan, Problem, audit_tvm, reference, tune, tuning
from dop.cli import main


def small():
    g = torch.Generator().manual_seed(9)
    return Problem(
        torch.randn(7, 11, generator=g),
        torch.randn(3, 11, 3, generator=g),
        torch.randn(3, 3, 17, generator=g),
        Layout((0, 1, 5, 7), (0, 1, 0)),
    )


def test_timing_only_selects_real_samples():
    trace = []
    run = tune(small(), trials=10, repeats=3, inner=2, warmup=1, record=trace.append)
    assert len(trace) == 6 and trace == run["trials"]
    assert any(t["strategy"].startswith("predicted") for t in trace)
    for row in trace:
        assert row["valid"] and len(row["samples_us"]) == 3
        assert row["median_us"] == statistics.median(row["samples_us"]) > 0
    assert min(trace, key=lambda t: t["median_us"])["plan"] == run["plan"]
    paired = run["comparison"]
    assert paired["reference_over_selected"] == statistics.median(
        paired["reference_us"]
    ) / statistics.median(paired["selected_us"])


def test_correctness_failure_is_preserved_and_cannot_win(monkeypatch):
    p = small()
    good = tuning.prepare

    def prepare(problem, plan):
        if plan.backend == "batched":
            return lambda: torch.zeros_like(reference(problem))
        return good(problem, plan)

    monkeypatch.setattr(tuning, "prepare", prepare)
    result = tune(p, repeats=1, inner=1, warmup=0)
    failed = [row for row in result["trials"] if not row["valid"]]
    assert len(failed) == 1 and "reason" in failed[0] and "median_us" not in failed[0]
    assert result["plan"]["backend"] != "batched"
    monkeypatch.setattr(tuning, "prepare", lambda *args: lambda: torch.zeros(1))
    with pytest.raises(RuntimeError, match="no eligible timings"):
        tune(p, repeats=1, inner=1)


def test_missing_or_invalid_evidence_is_not_ranked():
    valid = {
        "plan": asdict(Plan("segmented")),
        "valid": True,
        "samples_us": [21.0, 23.0, 22.0],
        "median_us": 22.0,
        "max_abs_error": 0.0,
    }
    invalid = [
        {},
        None,
        dict(valid, valid=False),
        dict(valid, samples_us=[]),
        dict(valid, median_us=0.1),
        dict(valid, max_abs_error=float("nan")),
        dict(valid, max_abs_error=None),
        dict(valid, plan={"backend": "unknown"}),
    ]
    invalid += [
        dict(valid, median_us=t, samples_us=[t])
        for t in [True, 0.0, -1.0, 1e10, float("inf"), float("nan")]
    ]
    with pytest.raises(RuntimeError):
        tuning.select_valid(invalid)
    assert tuning.select_valid(invalid + [valid]) == valid


def test_nonfinite_reference_and_bad_repeats_fail():
    p = small()
    with pytest.raises(ValueError):
        tune(p, repeats=0)
    with pytest.raises(ValueError):
        tune(replace(p, x=p.x * float("nan")))


def test_legacy_tvm_audit_separates_workloads_and_rejects_all_failures(tmp_path):
    def record(task="a", code=0, costs=None):
        return json.dumps(
            {
                "v": "v0.6",
                "i": [[task, "cuda"], []],
                "r": [[0.5] if costs is None else costs, code, 0, 0],
            }
        )

    path = tmp_path / "tvm.log"
    failed = [record(code=i, costs=[1e10]) for i in [2, 4, 6]]
    errors = failed + [
        record(costs=[1e10]),
        record(costs=[-1]),
        record(costs=[]),
        record(costs=[float("nan")]),
        "[]",
        "truncated",
    ]
    path.write_text("\n".join(errors))
    assert main(["--audit-tvm", str(path)]) == 2
    path.write_text("\n".join(errors + [record(), record(costs=[0.3, 0.1, 0.2]), record("b")]))
    checked = audit_tvm(path)
    assert checked["usable"] == 3
    assert checked["rejected"] == {
        "error_2": 1,
        "error_4": 1,
        "error_6": 1,
        "invalid_cost": 4,
        "malformed": 2,
    }
    assert sorted(v["median_seconds"] for v in checked["best_per_workload"].values()) == [0.2, 0.5]


def test_dispatch_rebinds_and_retunes_for_new_workloads():
    p = small()
    dispatcher = Dispatcher(trials=2, repeats=1, inner=1)
    torch.testing.assert_close(dispatcher(p), reference(p))
    q = replace(p, x=p.x + 1, b=p.b * 2)
    torch.testing.assert_close(dispatcher(q), reference(q))
    assert len(dispatcher.results) == 1
    changed = replace(p, layout=Layout((0, 7), (2,)))
    torch.testing.assert_close(dispatcher(changed), reference(changed))
    assert len(dispatcher.results) == 2


def test_cli_evidence_and_output_isolation(tmp_path):
    args = ["--outdir", str(tmp_path), "--trials", "3", "--repeats", "2", "--inner", "1"]
    assert main(args) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    trials = [json.loads(s) for s in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert result["trials"] == trials and result["input_source"] == "generated_tensors"
    with pytest.raises(SystemExit):
        main(args)


def test_tuning_restores_matmul_precision_even_after_a_failure():
    p = small()
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        run = tune(p, trials=3, repeats=2, warmup=1, inner=1)
        assert run["validation_compute_dtype"] == "float64"
        assert torch.get_float32_matmul_precision() == "high"
        with pytest.raises(RuntimeError), tuning.ieee_matmul(p):
            assert torch.get_float32_matmul_precision() == "highest"
            raise RuntimeError("abort")
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)
