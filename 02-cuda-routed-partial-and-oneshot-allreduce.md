# 02 — CUDA `routed_partial` & One-Shot Multimem All-Reduce Fusion

[Back to Index](./README.md)

- **Measured GPU share:** `~11.5%` of total verify GPU time on `4x B200` / `4x B300` (`_routed_partial` `~5.9%` + FP32 all-reduce and BF16 cast `~5.6%`).
- **Base commit audited:** `0103c5ed1a` (`sgl-project/sglang` `main`).
- **Key files:**
  - `python/sglang/kernels/ops/moe/inkling2_moe.py` (`_routed_partial`, `routed_partial`, lines `350–411`)
  - `python/sglang/kernels/jit/csrc/inkling2/routed_rows.cuh` (existing CUDA JIT reference for `routed_rows`)
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` (`_routed_output`, lines `1405–1435`)
  - `python/sglang/kernels/ops/communication/inkling2_comm.py` (`_OneShotAllReduce`, `FP32_ONESHOT_MAX_TOKENS`, lines `112–240`)
  - `python/sglang/kernels/ops/communication/inkling_all_reduce.py` (multimem one-shot kernels)

---

## Current Bottlenecks on `main` (`0103c5ed1a`)

At `tokens >= PARTIAL_COMBINE_MIN_TOKENS` (`16`, i.e., `bs = 2..7` in DSPARK verify where `tokens = 16..56`), `Inkling2MoE._routed_output` (`python/sglang/srt/models/inkling_common/inkling2_moe.py:1410-1419`) runs:

```python
if (
    self.ep_size > 1
    and envs.SGLANG_OPT_INKLING2_EP_PARTIAL_COMBINE.get()
    and src2dst.numel() >= PARTIAL_COMBINE_MIN_TOKENS * top_k
):
    partial_sums = routed_partial(
        down, offsets, src2dst, top_k, nvfp4_scales=nvfp4_scales
    )
    out = group.all_reduce(partial_sums).to(out_dtype)
    return out if combine else RoutedOutput(out, None, 0)
```

There are **four compounding inefficiencies** across all `48` MoE layers:

1. **Triton `_routed_partial` executes unguarded binary search + scale loads on out-of-range rows (`inkling2_moe.py:373-381`):**
   ```python
   for k in tl.static_range(TOP_K):
       row = tl.load(Src2Dst + src * TOP_K + k)
       inside = (row >= lo) & (row < hi)
       x = tl.load(X + row.to(tl.int64) * N + cols, (cols < N) & inside, other=0)
       if SCALED:
           x = x * _nvfp4_row_scale(
               XAmax, WAmax, WDenominator, _row_expert(Offsets, row, E, SEARCH), row
           )
       total += tl.where(inside, x.to(tl.bfloat16).to(tl.float32), 0.0)
   ```
   - On `EP4`, `~75%` of `k in 0..7` have `inside == False`.
   - Yet Triton runs `_row_expert(Offsets, row, E, SEARCH)` (`7` dependent global-memory loads per `k` with **no shared-memory caching of `Offsets`**) AND loads `XAmax[row]`, `WAmax[e]`, `WDenominator` unconditionally on every iteration!
   - Grid is `(tokens, cdiv(4608, 1024)) = (tokens, 5)`: at `tokens = 16`, only `80` CTAs run on a `148`-SM B200, and the 5th block only processes `512` of `1024` columns.

2. **No CUDA JIT kernel (unlike `routed_rows.cuh`):**
   - `routed_rows.cuh` already caches `offsets[0..E]` in `__shared__ int bounds[kMaxExperts + 1]` **before** `griddepcontrol.wait;` so metadata loads overlap with the tail of the `w2` GEMM via PDL!
   - `_routed_partial` has no CUDA implementation yet and waits on `gdc_wait()` before reading `Offsets` and `Src2Dst`.

3. **Generic `group.all_reduce(partial_sums)` + extra `.to(out_dtype)` kernel at `tokens = 16..56`:**
   - `partial_sums` is `FP32 [16..56, 4608]` (`295 KB` to `1.03 MB`).
   - `group.all_reduce` copies into/out of IPC buffers or runs NCCL/CustomAR on FP32, and then `.to(out_dtype)` launches an **entirely separate kernel** reading `1 MB` FP32 and writing `512 KB` BF16 — only for `mlp_sconv.routed_decode_epilogue` (or the residual add) to read it back immediately.
   - Meanwhile, `inkling2_comm.py:113` already has NVLink `multimem` one-shot infrastructure (`oneshot_all_reduce`), but caps FP32 at `FP32_ONESHOT_MAX_TOKENS = 8` (never hit when `PARTIAL_COMBINE_MIN_TOKENS = 16`!).

4. **Bug/footgun to fix in `inkling2_comm.py:213` if extending FP32 one-shot:**
   - `_ONESHOT` caches reducers by `key = (group.device_group.group_name, cols, tag)` — **without `dtype` in the key**! Calling `oneshot_all_reduce_input` for both `BF16` and `FP32` with the same `cols` and `tag=""` would return the wrong dtype buffer. Include `dtype` in `key` (or require distinct `tag="moe_fp32"` AND add `dtype` to `key`).

---

## Proposed Design

### Part A — CUDA JIT `routed_partial.cuh` (Standalone PR #1)

Create `python/sglang/kernels/jit/csrc/inkling2/routed_partial.cuh` (registered in `python/sglang/kernels/ops/moe/inkling2_moe.py`), following the exact conventions of `routed_rows.cuh`:

- **Pre-PDL-wait work (overlaps with `w2` GEMM tail):**
  1. Load `offsets[0..experts]` into `__shared__ int s_offsets[kMaxExperts + 1]`.
  2. Compute `rcp = __frcp_rn(__fmul_rn(1536.0f, *w_denominator))` (when `SCALED`).
  3. Load this token's `top_k` `src2dst` entries into registers/SMEM (`int rows[TOP_K]`, `float scales[TOP_K]`).
  4. For each `k in 0..TOP_K-1`: **only if `row >= lo && row < hi`**, run binary search on `s_offsets` in shared memory (zero global loads!) and prefetch `scales[k] = __fmul_rn(__fmul_rn(x_amax[row], w_amax[e]), rcp)`. Mark out-of-range entries `row = -1`.
  5. Compact the active `(row, scale)` list (typically only `0..3` entries on `EP4`!) while **preserving ascending `k` order** so FP32 summation order is bitwise identical to Triton `_routed_partial`!
- **Post-PDL-wait work (`griddepcontrol.wait;`):**
  - Loop only over the `active_count` (`~2` instead of `8`) active rows!
  - Load `float4` (when `X` is FP32) or `uint4` (when `X` is BF16, e.g., after Note 01 Part B or MXFP8!), apply `__float2bfloat16_rn(__fmul_rn(v, scale))` -> `__bfloat162float` (or directly `__bfloat162float` when `X` is already scaled BF16!), accumulate in FP32, and store `float4` to `out` (accepting an optional pre-allocated `out` tensor so Part B can pass the symmetric multicast buffer directly!).
  - Emit `griddepcontrol.launch_dependents;` immediately after stores (or right after the final read, before stores if no consumer overlaps with writes — follow `routed_rows.cuh:102` ordering).
- **Grid sizing (`H = 4608`):**
  - `4608 = 9 * 512 = 18 * 256 = 36 * 128`.
  - With `kVec = 4` (`16`-byte `float4` loads) and `128` threads/CTA (`512` elements/CTA), **`kChunks = 9`** gives exact division with **zero masked tail threads** (`9 * 512 = 4608`)!
  - At `tokens = 16`, grid is `16 * 9 = 144` CTAs — **97.3% SM fill on a 148-SM B200** (vs `80` CTAs / `54%` fill in Triton)! At `tokens = 32`, `288` CTAs (`~2` waves); at `tokens = 56`, `504` CTAs.
  - Also support general `H % 64 == 0` via template `kChunks` (e.g., `H / (128 * 4)` when divisible, fallback for arbitrary `H`).

### Part B — Direct-to-Multimem FP32 One-Shot All-Reduce with BF16 Output (PR #1 or Stacked PR #2)

1. Allow `routed_partial(..., out=...)` to write directly into a symmetric one-shot buffer from `oneshot_all_reduce_input(group, tokens, hidden, torch.float32, tag="moe_partial")` — zero intermediate HBM copy!
2. Raise `FP32_ONESHOT_MAX_TOKENS` in `inkling2_comm.py:113` from `8` to `64` (buffer size for `3` regions of `64 * 4608 * 4` bytes = only `3.54 MB` total per rank!) and tune `_oneshot_blocks(tokens, torch.float32)` on `4x B200` for `tokens = 16, 24, 32, 48, 56, 64` (compare `16, 32, 64, 128` blocks; also compare full one-shot vs in-place `v3`/`v3b` at `tokens = 32..64`).
3. Add an `out_dtype=torch.bfloat16` variant of `inkling_multimem_full_oneshot` (reading FP32 via `multimem.ld_reduce.relaxed.sys.global.add.v4.f32`, converting to `__nv_bfloat162` in registers, and writing `uint2` BF16 to `output`):
   - **Eliminates the standalone `.to(out_dtype)` kernel completely** across all `48` layers!
   - Cuts output write traffic of the all-reduce kernel by **2x** (`FP32 -> BF16`).
   - Preserves exact FP32 NVLink multicast reduction precision (identical to `group.all_reduce(partial_sums).to(torch.bfloat16)`).
4. **Verify determinism / rank-order requirements:**
   - Check whether `is_batch_invariant_mode_enabled()` or KL tests expect deterministic rank-order FP32 summation vs hardware `multimem.ld_reduce.add.f32`. Gate behind `not is_batch_invariant_mode_enabled()` (or confirm how `multicast_all_reduce` / `oneshot_all_reduce` handles batch-invariant mode in `inkling2_attn.py`).
5. **Also compare `PARTIAL_COMBINE_MIN_TOKENS` (`16`) vs `RoutedExchange` at `tokens = 8`:**
   - With CUDA `routed_partial` + direct multimem FP32->BF16 all-reduce, re-benchmark `tokens = 8` (`bs = 1` verify) against `routed_rows` + `RoutedExchange.combine`. At `tokens = 8`, `routed_partial` transfers `8 * 4608 * 4 = 147 KB` vs `RoutedExchange`'s `64 * 4608 * 2 = 590 KB` (`4x` less data!). Lowering `PARTIAL_COMBINE_MIN_TOKENS` to `8` (or `4`) may also accelerate `bs = 1` verify.

### Part C (Stretch) — Fuse `multimem.ld_reduce` into `mlp_sconv` Decode/Verify Epilogue

- When `combine=False` (`RoutedOutput`), inspect `Inkling2MLP` / `sconv.cuh` to see whether `routed_decode_epilogue` consumes the BF16 MoE output directly. If the next kernel immediately reads the BF16 output from HBM, fusing `multimem.ld_reduce` into the epilogue removes one more `512 KB` HBM round-trip per layer.

---

## Verification & Benchmarking Plan

- **Unit tests:**
  - Extend `test/registered/unit/models/test_inkling2_moe_kernels.py` with `test_routed_partial_cuda_parity` covering FP32 & BF16 inputs, `SCALED = True/False`, `tokens in {1, 8, 16, 24, 32, 48, 56, 64, 128}`, `H in {2304, 4608}`, `EP1/EP4` slices (`offsets` covering empty rank, all-local rank, mixed ranks), and `out=` preallocated buffer.
  - Verify **bitwise identical** output between Triton `_routed_partial` and CUDA `routed_partial.cuh` (exact top-k accumulation order and BF16 rounding).
  - Test `oneshot_all_reduce` FP32->BF16 on `4x B200` (including CUDA graph capture and 10+ replays across alternating symmetric slots to verify zero slot corruption).
- **Benchmarks on `4x B200`:**
  - Standalone microbenchmark: Triton `_routed_partial` vs CUDA `routed_partial.cuh` at `tokens = 8, 16, 24, 32, 48, 56, 64`.
  - Combined `routed_partial + all_reduce + .to(bf16)` vs `CUDA routed_partial(out=symm) + multimem FP32->BF16` inside CUDA graphs across `tokens = 8..64`, sweeping `_oneshot_blocks` (`8, 16, 32, 64, 128`).
  - End-to-end `4x B200` `Inkling-2-Small` alternating A/B step latency (`c = 1, 2, 4, 6`, `ctx = 128` and `ctx = 8192`) and greedy/logprob parity check.
