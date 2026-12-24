# Dop

Dop searches for a segmented LoRA operator for a batch layout and device. It evolves programs using a cost model trained on measured throughput. Each row uses its assigned adapter. Only numerically verified, timed programs can win.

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

Use a CUDA-enabled build of PyTorch and a compatible Triton installation. The kernels accept contiguous inputs and weights in FP16, BF16 or FP32 on supported NVIDIA hardware. The two-stage kernel materializes the shrink result and permits independent row tiles and warp counts for expansion. Split-K expansion partitions the rank dimension, writes FP32 partials, then combines them before applying scale and residual once. For ranks up to 64, fusion can keep the low-rank tile inside one program. A separate choice fuses the scale and residual into the final write. Edge masks cover partial rows, columns and reductions.

```bash
python -m pip install -e ".[cuda]"
python -m dop --backend triton --device cuda --dtype float16 \
  --rows 1024 --in-features 4096 --out-features 11008 --rank 16 \
  --workload skewed --adapters 50 --trials 12 --repeats 11 --inner 5 \
  --outdir runs/cuda
```

`--workload` supports four request patterns from [Section 4.1](https://ojs.aaai.org/index.php/AAAI/article/view/34453). `distinct` uses one adapter per row, `uniform` samples uniformly from `ceil(sqrt(rows))` adapters, `skewed` uses a finite Zipf distribution with exponent 1.5 over `--adapters`, and `identical` uses a single adapter. The default `ragged` is a separate boundary test controlled by `--segments`. Request order is preserved.

### TVM with LLVM

The TVM path compiles both contractions as tensor expressions for FP32 CPU inputs. The two nodes have independent row unroll and column vector widths. TensorIR also varies parallel row execution and whether shrink is computed globally or inside each expand row tile. Compiled schedules are cached by shape and plan. Strided or unaligned tensors are copied to aligned buffers on every call, including timed calls. The implementation was checked with Apache TVM 0.27.0.post1.

```bash
python -m pip install -e ".[tvm]"
python -m dop --backend tvm --rows 19 --in-features 31 --out-features 67 \
  --rank 7 --trials 8 --repeats 5 --outdir runs/llvm
```

## How a plan wins

The [search implementation](dop/evolution.py) follows Sections 3.4 and 3.5 of the [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/download/34453/36608).

1. Build structural sketches from the shrink and expand graph, then sample legal tile, parallelism, storage and compiler annotations. Measure an initial batch on the requested device.
2. Compare each program with the FP64 reference rounded to the output dtype. Reject failed compilation, incorrect outputs and invalid timings. Record unmodified timing samples. For the fixed workload, an observed throughput `y` is the row count divided by median elapsed seconds.
3. Fit a shared linear statement model `f` on static features including arithmetic intensity, estimated traffic, loop geometry and placement. The program prediction is the sum of statement contributions. Minimize `Σ y (Σ f(s) − y)²` over measured programs by weighted least squares. The paper specifies the loss. The feature mapping and linear model are reference implementation choices.
4. Retain measured elites, add fresh schedules and use predicted throughput in tournament selection. Mutate legal annotations or inherit the shrink and expand nodes from compatible parents. Compile, verify and time the proposed batch, then refit the model. Predictions are logged separately and cannot enter the final ranking.
5. Select the fastest valid median. Measure that plan and a segmented PyTorch baseline again in alternating order. A reference-over-selected ratio below one indicates the reference was faster in this comparison.

`--mutation-iterations` defaults to 300 proposal iterations, distributed across search batches. `--trials` independently limits the number of distinct hardware measurements, including the initial batch and rejected trials. `--population` controls the number of evolving candidates and `--measurement-batch` sets the number to measure per update. `--seed` controls the initial workload and proposal stream. Device timing can change the trajectory. A small finite space can be exhausted early. The six PyTorch plans exercise dispatch and timing. Use TVM or Triton to exercise independent node schedules and crossover.

For FP32 input, PyTorch comparisons temporarily request its highest matmul precision and restore the previous setting. PyTorch exposes this setting process-wide, so isolate tuning from unrelated concurrent workloads that change it.

With `--outdir`, choose an empty directory. `trials.jsonl` records the raw timings or rejection reason for each attempt. `result.json` includes the winning schedule, workload, tolerances and paired measurements. With no valid timing the program exits with an error and writes no winner. The timer synchronizes the device and includes Python dispatch and output allocation for prepared operators. Setup, compilation, transfers to the device and the rest of a serving system are outside this measurement.

## Legacy records

`python -m dop --audit-tvm PATH` inspects a TVM auto-scheduler v0.6 log without executing it. It rejects nonzero error codes, failure sentinels, nonfinite costs and malformed records. Exit status 2 means no usable record. Historic logs are never used for dispatch. The [earlier repository](https://github.com/harrysyz99/Dop/tree/59e50ae0894b1043e275828a157354befd7e67a3) remains available for provenance. See also [Punica](https://github.com/punica-ai/punica), [TVM](https://github.com/apache/tvm) and [Triton](https://github.com/triton-lang/triton).

[Apache-2.0 license](LICENSE)
