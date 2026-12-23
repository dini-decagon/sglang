# 03 — Small-Batch CUDA `gate_sink` & Verify Attention / AR Flags

[Back to Index](./README.md)

- **Measured GPU share:**
  - `_gate_sink_kernel`: **`~5.2%`** of total verify GPU time across `48` attention layers.
  - Attention BF16 all-reduce (`SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE`): **`~8.3%`** of total verify GPU time.
- **Base commit audited:** `0103c5ed1a` (`sgl-project/sglang` `main`).
- **Key files:**
  - `python/sglang/kernels/ops/attention/inkling2_attn.py` (`GATE_SINK_CUDA_MIN_ROWS`, `_gate_sink_kernel`, lines `12–75`)
  - `python/sglang/kernels/jit/csrc/inkling2/gate_sink.cuh` (lines `1–80`)
  - `python/sglang/srt/models/inkling_common/inkling2_attn.py` (`VERIFY_REL_BIAS_MAX_TOKENS`, `ATTN_PUSH_ALL_REDUCE` dispatch)
  - `python/sglang/srt/environ.py` (`SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL`, `SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE`, lines `2683–2690`)

---

## Part A — Fix Small-Batch CUDA `gate_sink.cuh` (Low-Effort, High-Confidence PR)

### Root Cause on `main` (`0103c5ed1a`)

1. `python/sglang/kernels/ops/attention/inkling2_attn.py:12-13` disables the CUDA kernel below `64` rows:
   ```python
   # Below this many rows the Triton _gate_sink_kernel is faster.
   GATE_SINK_CUDA_MIN_ROWS = 64
   ```
   Because `DSPARK` verify runs at `tokens = 8..56` (`bs = 1..7`), **100% of verify batches at the serving knee fall back to the Triton `_gate_sink_kernel`**.

2. Why `gate_sink.cuh` was slower below `64` rows (`python/sglang/kernels/jit/csrc/inkling2/gate_sink.cuh:15-66`):
   - **Severe SM under-utilization (`line 65`):**
     ```cpp
     host::LaunchKernel(y.size(0), H * D / kVec, y.device())
     ```
     At `tokens = 8..56`, it launches only `8..56` CTAs on a `148`-SM `B200` — leaving **`62%` to `95%` of SMs completely idle**!
   - **Unvectorized scalar FP32 loads of `x` (`lines 47, 53`):**
     ```cpp
     float const* xr = x + row * sx + source_head * D + col % D;
     ...
     for (int i = 0; i < kVec; ++i)
       out[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(xr[i], sigmoid(__bfloat162float(gh[i]))), scale));
     ```
     `xr` is read as `4` separate 32-bit loads (`xr[0..3]`) instead of a single `float4` (`16`-byte) load (assuming 16-byte alignment, guaranteed when `D = 128` and `sx % 4 == 0`).
   - **Sub-optimal `kVec = 4` (`uint2`, `8`-byte) vs `kVec = 8` (`uint4`, `16`-byte) for `gate` and `y`:**
     With `H = 8..16` per rank and `D = 128`, `H * D = 1024..2048` BF16 elements per row (`2..4 KB`). Using `kVec = 4` with `128` threads/CTA (i.e. `512` elements/CTA) or `kVec = 8` with `64` or `128` threads/CTA allows splitting each row across `kParts = 2, 4, or 8` CTAs so small `tokens` saturate all `148` SMs!

### Proposed Design for `gate_sink.cuh`

1. **Multi-CTA row splitting for small `rows`:**
   - Choose `kBlockThreads = 128` (4 warps — optimal occupancy and low launch overhead) and `kVec = 4` (`float4` load for `x`, `uint2` load/store for `gate`/`y`) or `kVec = 8` (`2 x float4` for `x`, `uint4` for `gate`/`y`):
     - With `H = 16, D = 128` (`2048` elements/row) and `kBlockThreads = 128, kVec = 4` (`512` elements/CTA): `parts = 4` CTAs per row (`tokens = 32` -> `128` CTAs; `tokens = 48` -> `192` CTAs).
     - For `tokens <= 16` (or `H = 8, D = 128`, `1024` elements/row): `kBlockThreads = 64, kVec = 4` (`256` elements/CTA) gives `4..8` CTAs per row (`tokens = 16` -> `64..128` CTAs; `tokens = 8` -> `32..64` CTAs).
   - Keep `parts = (H * D) / (kBlockThreads * kVec)` compile-time constant (`grid = rows * parts`), mapping `row = blockIdx.x / parts`, `col = (blockIdx.x % parts) * (kBlockThreads * kVec) + threadIdx.x * kVec`.
2. **Vectorized 16-byte loads & stores:**
   - Replace scalar `xr[i]` reads with `float4 xv = *reinterpret_cast<float4 const*>(xr);` (check alignment guard `x.data_ptr() % 16 == 0 && sx % 4 == 0`, always true for FA4 output `[tokens, padded_H, 128]`).
   - With `kVec = 8`, use `uint4` for `gate` load and `y` store + `2 x float4` for `x`, reducing instruction count and memory transactions.
3. **Preserve PDL overlap (`lines 42–46`):**
   - Keep `gate` and `sink` loads **before** `griddepcontrol.wait;` so they overlap with the tail of FA4 attention!
   - Note: `lse` and `x` are produced by FA4, so they MUST remain after `griddepcontrol.wait;`.
   - Emit `griddepcontrol.launch_dependents;` right after `griddepcontrol.wait;` (matching existing lines `45–46`) so `wo_ud` GEMM can overlap prologue setup.
4. **Lower `GATE_SINK_CUDA_MIN_ROWS` from `64` to `1`** (or benchmark exact crossover on B200 across `rows = 1..512`, `H in {4, 8, 12, 16}`, `GROUP != PADDED_GROUP` and `GROUP == PADDED_GROUP`).

### Numerics Check

- Uses the exact same PTX `sigmoid` (`__fmul_rn(-x, 1.4426950408889634f)` -> `ex2.approx.f32` -> `__fadd_rn(e, 1.0f)` -> `rcp.approx.f32`) and exact same multiply order `__float2bfloat16_rn(__fmul_rn(__fmul_rn(x, sigmoid(gate)), scale))`.
- Result is **100% bitwise identical** to both existing `gate_sink.cuh` and Triton `_gate_sink_kernel`.

---

## Part B — Zero-Code Flag Experiments on `4x B200`

Two existing Inkling-2 flags in `python/sglang/srt/environ.py:2686-2690` are disabled / overridden by default and directly target `~5.2%` + `~8.3%` of verify GPU time:

### 1. `SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1`

- **Current default:** `False` (`environ.py:2686`), capped at `VERIFY_REL_BIAS_MAX_TOKENS = 32` (`srt/models/inkling_common/inkling2_attn.py:65`).
- **What it does:** Routes verify attention through the split-KV relative-bias decode kernel (`paged_rel_bias_decode`) followed by fused `_combine_gate_sink_kernel` (`kernels/ops/attention/inkling2_attn.py:90`).
- **Why test it:**
  - **Completely eliminates `_gate_sink_kernel`**, **eliminates head-group padding (`PADDED_GROUP > GROUP`)**, and avoids sheared relative-bias padding in `prologue.cuh` (`compact = True`)!
  - Caveat noted in `environ.py:2684`: changes softmax reduction order (split-KV vs FA4).
- **Experiment plan:**
  1. Benchmark `VERIFY_REL_BIAS_KERNEL=1` vs `0` on `4x B200` across `bs = 1, 2, 4` (`tokens = 8, 16, 32`) at short (`ctx = 128`) and long (`ctx = 8192, 16384`) KV lengths.
  2. Check prefill-vs-decode KL consistency and greedy/eval quality (using SGLang's KL test helper).
  3. If it wins cleanly at `tokens <= 32`, test raising `VERIFY_REL_BIAS_MAX_TOKENS` from `32` to `64` (note `environ.py:2683` comment already mentions "up to 64 tokens") and optimizing `_combine_gate_sink_kernel` in CUDA if it shows up in traces.

### 2. `SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE=0` (Multimem One-Shot vs Push AR)

- **Current default:** `True` (`environ.py:2689`), meaning decode and verify attention all-reduce uses push all-reduce (`all_reduce` rank-order FP32 sum / `attn_tp_group.all_reduce`) instead of `oneshot_all_reduce` (NVLink multimem).
- **Why test it:**
  - Attention BF16 all-reduce is **`~8.3%`** of total verify GPU time on `4x B200`.
  - With `ATTN_PUSH_ALL_REDUCE=0`, `wo_ud` writes directly into the symmetric one-shot buffer (`output_tensor = oneshot_all_reduce_input(...)`), avoiding an extra copy and using hardware `multimem.ld_reduce`.
  - Note `_oneshot_blocks` (`inkling2_comm.py:119-123`) was tuned on `GB300 TP4`, not `B200 TP4`:
    ```python
    return 1 if tokens == 1 else 4 if tokens <= 4 else 8 if tokens <= 8 else 32
    ```
    At `tokens = 8..56` (`74 KB .. 516 KB` BF16), sweeping `blocks in {8, 16, 32, 64}` on `4x B200` may yield a better configuration.
  - Check numerics/KL impact: multimem accumulates in BF16 for one-shot (`tokens <= 64`) unless `acc_f32=True` (currently only supported on in-place sizes). Verify KL divergence and model accuracy before enabling by default!

---

## Verification & Benchmarking Plan

- **Unit tests:**
  - Run `test/registered/unit/models/test_inkling2_attention_kernels.py` and `test/registered/unit/models/test_inkling2.py`.
  - Add parameterized `test_gate_sink_small_batch_parity` covering `rows in {1, 2, 4, 8, 16, 24, 32, 48, 56, 63, 64, 128, 512}`, `H in {4, 8, 12, 16}`, `GROUP in {4, 6, 8}`, `PADDED_GROUP in {GROUP, 8, 16}`, non-contiguous `sx`/`sg`/`sl0`/`sl1`/`ss` strides, and verify **bitwise identity** against Triton `_gate_sink_kernel`.
- **CUDA graph capture/replay test:** Capture at `rows = 8, 32, 56`; mutate `x`, `gate`, `lse`, `sink`; verify bitwise parity.
- **B200 microbenchmark:** Alternating CUDA-graph replay comparison of Triton `_gate_sink_kernel` vs existing `gate_sink.cuh` vs split-CTA vectorized `gate_sink.cuh` across `rows = 1..256`.
- **E2E check:** Same-host `4x B200` alternating step-latency check (`c = 1, 2, 4, 6`).
