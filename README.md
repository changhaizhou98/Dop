# Dop

Dop chooses a segmented LoRA operator for a particular batch layout. Each row uses its assigned adapter. The tuner checks the output against a reference, measures the eligible schedules on the current device and selects the one with the lowest median latency.

[AAAI 2025 paper](https://doi.org/10.1609/aaai.v39i21.34453) · [Operators](dop/operators.py) · [Search](dop/tuning.py) · [Citation](citation.bib) · [Source history](HISTORY.md)

This is a new, standalone implementation of the method. It includes no original experiment data, checkpoints or benchmark results. The CLI generates tensors for an operator test. Timing that test cannot establish an end-to-end serving speedup.

## Run on CPU

Use Python 3.10 or newer with PyTorch in a fresh environment.

```bash
git clone https://github.com/changhaizhou98/Dop.git
cd Dop
python -m pip install -e ".[test]"
python examples/dispatch.py
python -m dop --backend torch --outdir runs/cpu
python -m pytest -q
```

The CPU search compares a loop over segments, an indexed batched multiplication and several row tile sizes. `best.py`, `best_search.py` and `scripts/run_search.sh` are also CLI entry points.

## Apply adapters to a batch

Let `x` have shape `[rows, input]`. The adapter banks have shapes `[adapters, input, rank]` and `[adapters, rank, output]`. For a row assigned to adapter `j`, Dop computes `residual + scale * ((x @ A[j]) @ B[j])`. The residual is optional. Inputs share a device and a floating-point dtype. The implementation targets inference with a common rank across adapters.

```python
import torch
from dop import Dispatcher, Layout, Problem, reference

layout = Layout.from_ids([2, 2, 0, 1, 1, 1, 2])
batch = Problem(
    x=torch.randn(7, 32),
    a=torch.randn(3, 32, 4),
    b=torch.randn(3, 4, 64),
    layout=layout,
    residual=torch.randn(7, 64),
    scale=0.25,
)
dispatch = Dispatcher(backend="torch")
output = dispatch(batch)
torch.testing.assert_close(output, reference(batch), rtol=2e-4, atol=2e-5)
```

The layout preserves row order. Explicit boundaries such as `Layout((0, 2, 2, 5), (1, 0, 1))` allow empty segments and repeated adapter IDs. The first boundary must be zero and the last must equal the number of rows.

`Dispatcher` caches the selected plan by shape, layout, tensor strides, dtype, device, residual presence and scale. It binds the current tensors on each call. For fixed buffers, use `fn = prepare(batch, Plan(**result["plan"]))` after `result = tune(batch)`, importing `prepare`, `Plan` and `tune` from `dop`. Bind again when buffers change.

## Run compiled operators

### CUDA

Use a CUDA-enabled build of PyTorch and a compatible Triton installation. The kernels accept contiguous inputs and weights in FP16, BF16 or FP32 on supported NVIDIA hardware. The two-stage kernel writes the low-rank intermediate to device memory. For ranks up to 64, a fused candidate keeps the intermediate within a program while processing output tiles. Both use masked edge tiles and FP32 dot-product accumulation.

```bash
python -m pip install -e ".[cuda]"
python -m dop --backend triton --device cuda --dtype float16 \
  --rows 1024 --in-features 4096 --out-features 11008 --rank 16 \
  --segments 50 --adapters 50 --trials 12 --repeats 11 --inner 5 \
  --outdir runs/cuda
```

### TVM with LLVM

The TVM path compiles both contractions as tensor expressions for FP32 CPU inputs. It searches row unrolling and column vectorization using the current TensorIR scheduling API. Compiled schedules are cached by shape and plan. Strided or unaligned tensors are copied to aligned buffers on every call, including timed calls. The implementation was checked with Apache TVM 0.27.0.post1.

```bash
python -m pip install -e ".[tvm]"
python -m dop --backend tvm --rows 19 --in-features 31 --out-features 67 \
  --rank 7 --trials 8 --repeats 5 --outdir runs/llvm
```

## How a plan wins

1. Enumerate structural choices and legal tiles for the requested backend. Start with several distinct schedules.
2. Compare each candidate with an FP64 reference rounded to the output dtype using the recorded absolute and relative tolerances. Discard failed builds, incorrect answers and invalid timings.
3. Fit a ridge model to the logarithm of observed latencies. Propose one-coordinate changes around the fastest measured schedules and periodically explore outside that neighborhood. The model only decides which schedule to time next.
4. Select the fastest valid median. Time the selected plan and a segmented PyTorch baseline again in alternating order. A ratio below one means the baseline was faster in this comparison.

For FP32 input, PyTorch comparisons temporarily request its highest matmul precision and restore the previous setting. PyTorch exposes this setting process-wide, so isolate tuning from unrelated concurrent workloads that change it.

With `--outdir`, choose an empty directory. `trials.jsonl` records the raw timings or rejection reason for each attempt. `result.json` includes the winning schedule, workload, tolerances and paired measurements. With no valid timing the program exits with an error and writes no winner. The timer synchronizes the device and includes Python dispatch and output allocation for prepared operators. Setup, compilation, transfers to the device and the rest of a serving system are outside this measurement.

## Legacy records

`python -m dop --audit-tvm PATH` inspects a TVM auto-scheduler v0.6 log without executing it. It rejects nonzero error codes, failure sentinels, nonfinite costs and malformed records. Exit status 2 means no usable record. Historic logs are never used for dispatch. The [earlier repository](https://github.com/harrysyz99/Dop/tree/59e50ae0894b1043e275828a157354befd7e67a3) remains available for provenance. See also [Punica](https://github.com/punica-ai/punica), [TVM](https://github.com/apache/tvm) and [Triton](https://github.com/triton-lang/triton).

[Apache-2.0 license](LICENSE)
