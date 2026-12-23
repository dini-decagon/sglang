# 01 — Routed NVFP4 Quantization & CuTe GEMM Epilogue Overhaul

[Back to Index](./README.md)

- **Measured GPU share:** `25%–30%` of total verify GPU time on `4x B200` / `4x B300` (`swiglu_quantize_routed` alone `9.7%–10.9%`; grouped NVFP4 `routed_swap_matmul` for `w13` + `w2` `15%–19%`).
- **Base commit audited:** `0103c5ed1a` (`sgl-project/sglang` `main`).
- **Status:** Not yet implemented on SM100. Several key patterns in Part A already exist on SM120 (`routed_quant_sm120.cuh` and `moe_nvfp4_quant_lowm_sm120.cuh`), which provides an in-tree reference for exact NVFP4 numerics.

---

## Current Dataflow on `main` (`0103c5ed1a`)

For verify batches with `tokens < 64`, `Inkling2MoE._nvfp4_routed` (`python/sglang/srt/models/inkling_common/inkling2_moe.py:739-767`) executes:

1. `routed_expert_matmul` (`python/sglang/kernels/ops/gemm/inkling2_nvfp4.py:47-82`):
   - Calls `routed_quant.cuh::quantize_routed<4608>` (`kSplit = 2`, `E = 8`, `576` threads/CTA).
   - Calls `inkling2_cute_grouped_nvfp4.py::routed_swap_matmul` for `w13`, writing **FP32 `[rows, 4608]`** (`18,432 bytes/row`).
2. `routed_swiglu_expert_matmul` (`python/sglang/kernels/ops/gemm/inkling2_nvfp4.py:85-115`):
   - Calls `routed_quant.cuh::swiglu_quantize_routed<2304>` (`kSplit = 4`, `E = 4`, `576` threads/CTA), reading **FP32 `[rows, 4608]`**, scaling each value by `acc_amax[row] * w_amax[expert] * rcp`, **immediately rounding to BF16**, applying `capped_swiglu` + BF16 rounding, and quantizing to NVFP4.
   - Calls `inkling2_cute_grouped_nvfp4.py::routed_swap_matmul` for `w2`, again writing **FP32 `[rows, 4608]`** (`18,432 bytes/row`).
3. `_routed_output` -> `_routed_partial` (`python/sglang/kernels/ops/moe/inkling2_moe.py:350-382`):
   - Reads **FP32 `[rows, 4608]`**, multiplies by `x_amax[row] * w_amax[expert] * rcp`, and **immediately rounds to BF16** before accumulating into FP32 token sums.

---

## Part A — Optimize `routed_quant.cuh` (Standalone PR #1, Lowest Risk)

### Bottlenecks Verified in `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh`

1. **576x redundant FP32 division per row (`lines 46–49`):**
   - `quantize_part` runs on every thread of the `576`-thread CTA (`K = 4608`, `kSplit = 2`, `288 * 2 = 576`; `N = 2304`, `kSplit = 4`, `144 * 4 = 576`).
   - Every thread independently computes:
     ```cpp
     float encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
     float decoder = device::math::rcp_nr_ftz(encoder);
     float outer = __fmul_rn(amax, float(1.0 / 1536.0));
     ```
   - `amax` is uniform across the entire CTA. Thread `0` can compute `(amax, encoder, decoder, outer)` once inside `block_max_reduce` and broadcast through 4 floats in shared memory (`s_enc_dec_out[4]`), exactly as in `moe_nvfp4_quant_lowm_sm120.cuh:40-64`.
   - Note: Keep `device::math::rcp_nr_ftz(encoder)` (matching PR https://github.com/sgl-project/sglang/pull/52630) instead of `__fdiv_rn(1.0f, enc)` if exact bitwise parity with current `main` is required.

2. **2x–4x redundant per-block E4M3 scale rounding and reciprocals (`lines 50–56`):**
   - In `swiglu_quantize_routed<2304>` (`kSplit = 4`), all `4` lanes sharing a 16-value block hold the same `block_max` and redundantly execute `2x e4m3_round` + `2x rcp_nr_ftz`.
   - In `quantize_routed<4608>` (`kSplit = 2`), both lanes redundantly execute them.
   - Fix: Compute `scale6`, `scale4`, `bits6`, `bits4`, `inverse6`, `inverse4` only on `part == 0` (`(threadIdx.x & (kSplit - 1)) == 0`) and broadcast via `__shfl_sync(0xFFFFFFFFu, val, group_leader)` (reference: `quantize_part_fast4` in `moe_nvfp4_quant_lowm_sm120.cuh:66-102`).

3. **Unpacked 2-byte value stores and 1-byte scale stores (`lines 174–194`):**
   - `store_part` writes `uint16_t` (`2` bytes) per thread when `E == 4` (`swiglu_quantize_routed`) and `uint32_t` (`4` bytes) when `E == 8` (`quantize_routed`).
   - `x_scales` is written as a single `uint8_t` (`1` byte) by `part == 0` only, causing `4` separate 1-byte global writes for 4 consecutive scale bytes in the same `128x4` CUTLASS scale atom.
   - Fix: Pack across lanes with warp shuffles before storing (reference: `moe_nvfp4_quant_lowm_sm120.cuh:175-204`):
     - For `E == 4` (`kSplit = 4`): 4 consecutive lanes pack `4 x uint16_t` into one `uint2` (`8`-byte store on `part == 0`), and 4 consecutive 16-element blocks (lanes `0, 4, 8, 12` and `16, 20, 24, 28`) pack `4 x uint8_t` scales into one `uint32_t` (`4`-byte store on `(threadIdx.x & 15) == 0`).
     - For `E == 8` (`kSplit = 2`): 2 lanes pack `2 x uint32_t` into one `uint2` (`8`-byte store on `part == 0`), and 4 blocks (lanes `0, 2, 4, 6`, etc.) pack `4 x uint8_t` scales into one `uint32_t` (`4`-byte store on `(threadIdx.x & 7) == 0`).
   - Note on alignment: Check CUTLASS `scale_offset(local, col, scale_k)` (`line 105`): for `col = 4 * g + {0, 1, 2, 3}`, `col / 4` is constant and `col % 4` is `0, 1, 2, 3`, so the 4 scale bytes are contiguous and 4-byte aligned (`((local / 32) % 4) * 4`).

4. **Idle-CTA work and full-expert scan in `zero_tails` (`lines 150–165`, `249`, `329`, `427–429`):**
   - `grid_size(rows, sm_count)` launches `min(rows, 4 * sm_count)` CTAs where `rows = tokens * top_k` (global routed rows across all EP ranks!).
   - On `EP4` at `bs = 4` (`tokens = 32`), `rows = 256` CTAs launch, while this rank only owns `~64` local rows (`s_offsets[E] - s_offsets[0]`). `~192` CTAs do `0` quantization rows, yet all `256` CTAs load `s_offsets[0..96]` and execute `zero_tails` scanning all `experts * atoms` (`96 * 72 = 6,912` atoms in `quantize_routed`, `96 * 36 = 3,456` atoms in `swiglu_quantize_routed`).
   - Fix:
     - Replace `zero_tails` with per-expert `zero_expert_tail` called ONLY by the CTA handling `row == s_offsets[expert + 1] - 1` (exact pattern in `routed_quant_sm120.cuh:24-37, 90, 151`).
     - Compute `row_expert` once per row (only by thread `0`, broadcast via shared memory!) instead of binary-searching `s_offsets` on all `576` threads (`line 246` and `line 298` currently run `row_expert` on every thread!).
     - Even better: check whether `routed_swap_matmul` with `token_tile = 32` (`max_expert_rows <= 32`) needs rows `32..127` zeroed in the 128-row scale atom. Verify against `Sm100BlockScaledPersistentDenseGemmKernel` TMA SFB load geometry (`inkling2_cute_grouped_nvfp4.py`) before reducing tail-zeroing bounds from `128` to `32` — if `tcgen05` SFB TMA always loads a full `128`-row atom, keep zeroing to `128` (still vastly cheaper via `zero_expert_tail`).
   - Also check `swiglu_quantize_routed` line 298: currently `row_expert` runs for EVERY thread inside the `row` loop; moving `expert` + `scale` + `gamma` + `scale_row_off` lookup to thread `0` (shared memory) eliminates `575` redundant binary searches and `575` redundant scalar loads per row.

5. **Token-deduplicated `quantize_routed` (2x fewer quantizations on EP4, up to 8x on EP1):**
   - Currently `quantize_routed` loops over routed rows (`[s_offsets[0], s_offsets[E])`), re-reading `x[source]` (`9 KB`) and re-quantizing the same token once for every local expert it routes to (`~2x` on `EP4`, `8x` on `EP1`).
   - Port SM120's `nvfp4_quant_dedup_lowm_kernel` (`moe_nvfp4_quant_lowm_sm120.cuh:107-207`) to general `experts`, `top_k`, and EP offset ranges `[s_offsets[0], s_offsets[E])`:
     - Launch `min(tokens, 4 * sm_count)` CTAs (one CTA per unique token `t`), check which of its `top_k` slots land in `[s_offsets[0], s_offsets[E])` via `src2dst[t * top_k + k]` and `ids[t * top_k + k]`.
     - If `0` slots land on this rank, skip the token immediately (saves `~10–15%` of tokens at `EP4`, much more at `EP8`!).
     - Otherwise quantize `x[t]` **once**, pack `uint2` values + `uint32_t` scales, and scatter to each local `dst` slot.
     - Handle `zero_expert_tail` either via an atomic/last-row check (`dst == s_offsets[e + 1] - 1`) after scattering `dst`.
     - **Important caveat:** Check if `x` has `tokens` small (e.g. `tokens = 8..32` on a `148`-SM B200): `1` CTA per token uses only `8..32` CTAs instead of `16..64` CTAs on `EP4`. Benchmark both `1` CTA/token and `2` CTAs/token (or compare dedup vs non-dedup at `tokens = 8, 16, 32, 56, 128`) on B200 before deciding the crossover threshold!

6. **Minor `capped_swiglu` micro-optimizations (`lines 252–270`):**
   - `gate_cap` and `up_cap` are compile-time/kernel-invariant constants per call: precompute `inv_gate_cap = 1.0f / gate_cap` and `inv_up_cap = 1.0f / up_cap` once before the loop? Careful: `__fmul_rn(gate, inv_gate_cap)` may differ by 1 ULP from `__fdiv_rn(gate, gate_cap)` — check if `gate_cap`/`up_cap` are powers of two or verify bitwise / KL parity before replacing `__fdiv_rn`.

---

## Part B — Fuse Per-Row Scaling + BF16 Output into `routed_swap_matmul` (Stacked PR #2, Highest Traffic Win)

### Root Cause in `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py`

In `Sm100BlockScaledPersistentDenseGemmKernel.kernel` (`lines 1451–1526`):

```python
tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

acc_vec = tTR_rAcc.load()
acc_vec = acc_vec.to(self.c_dtype)   # <--- currently Float32!
tRS_rC.store(acc_vec)
```

Because `out` is `torch.float32` (`inkling2_nvfp4.py:32`, `inkling2_cute_grouped_nvfp4.py:1862`):
- Both `w13` (`[rows, 4608]`) and `w2` (`[rows, 4608]`) allocate `4 bytes/elem` in SMEM (`c_bytes_per_stage`), TMA-store `18.4 KB/row` to HBM, and force the consumer (`swiglu_quantize_routed` or `_routed_partial`) to read `18.4 KB/row` back from HBM.
- Yet **every consumer immediately multiplies by `scale = acc_amax[row] * w_amax[expert] * rcp` and rounds to BF16**:
  - `routed_quant.cuh:310-316`:
    ```cpp
    float scale = __fmul_rn(__fmul_rn(acc_amax[row], w_amax[expert]), rcp);
    float gate = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a[2 * i], scale)));
    float up   = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a[2 * i + 1], scale)));
    ```
  - `inkling2_moe.py:378-381`:
    ```python
    x = x * _nvfp4_row_scale(XAmax, WAmax, WDenominator, _row_expert(...), row)
    total += tl.where(inside, x.to(tl.bfloat16).to(tl.float32), 0.0)
    ```
  - `routed_rows.cuh:75, 89`:
    ```cpp
    values[i] = __float2bfloat16_rn(__fmul_rn(In<T>::get(raw, i), scale));
    ```

### Proposed Design (Mirroring SM120's `nvfp4_expert_matmul_lowm_scaled`)

1. Add an optional scaled-BF16 output mode (`c_dtype = cutlass.BFloat16`) to `_RoutedSwapGemm` / `Sm100BlockScaledPersistentDenseGemmKernel`, taking `(x_amax, w_amax, w_denominator)`.
2. Inside the epilogue prefetch block (`lines 1403–1417`), the warp ALREADY knows `prefetch_l_idx` (the expert ID!) and `out_row = offsets[prefetch_l_idx] + prefetch_m_idx` (`tidx < prefetch_num_m`, i.e., `32` or `128` rows):
   - Prefetch `smem_row_scales[tidx] = (x_amax[out_row] * w_amax[prefetch_l_idx]) * rcp` alongside `smem_out_ptrs[tidx]`!
   - Note: `combine_prefetch_bytes` (`line 1729`) ALREADY reserved `num_m_rows * 4` bytes for `topk_weights`! Zero extra SMEM needed!
   - Overlap the `x_amax` + `w_amax` global loads with the MMA pipeline stall (`acc_pipeline.consumer_wait`), exactly like `smem_out_ptrs`.
3. Inside the subtile loop (`lines 1461–1464`):
   - Multiply `acc_vec` by the per-row scale loaded from `smem_row_scales` (matching the exact `tTR_rAcc` row-coord mapping — note in swap-AB, `M_mma = N_weight = 128` and `N_mma = token_rows = 32 or 128`, so each element along the `N_mma` / subtile axis multiplies by its row's `smem_row_scales[m_row]`).
   - Cast `acc_vec.to(cutlass.BFloat16)` and store to `tRS_rC` -> `tRS_sC` -> `cp_bulk_store`.
4. **Cascading benefits:**
   - **2x smaller `c_bytes_per_stage` in SMEM:** Frees SMEM for more `num_ab_stage` or `num_c_stage` in `_compute_stages` (`lines 1732–1752`).
   - **2x smaller HBM allocations and TMA store traffic** for BOTH `w13` and `w2`.
   - **2x less HBM read traffic** in `swiglu_quantize_routed` (read `BF16` with `uint4` loads like `routed_quant_sm120.cuh:127-132` and `moe_nvfp4_quant_lowm_sm120.cuh:249`!) AND in `routed_partial` / `routed_rows` (`SCALED = false`!).
   - **Zero `row_expert` binary searches or `x_amax`/`w_amax` loads** needed in `swiglu_quantize_routed` (only `expert` for `scale_base`), `routed_partial`, or `routed_rows`!
   - **Exact BF16 rounding match** to current `main` (check exact FP32 multiply rounding order `(x_amax * w_amax) * rcp` vs `acc * scale`).

### Edge Cases to Check Carefully

- **CuTeDSL AOT cache key:** Remember PR https://github.com/sgl-project/sglang/pull/57622 (`SGLANG_CUTE_AOT_CACHE_DIR`). Include output dtype / scaled mode in `_compile` cache key so AOT artifacts never collide.
- **`rcp` precision:** Match `__frcp_rn(__fmul_rn(1536.0f, *w_denominator))` (IEEE round-to-nearest reciprocal, not approximate `rcp.approx`) so outputs stay bitwise identical.
- **TMA `cp_bulk_store` alignment:** `epi_tile[0].shape * c_dtype_bytes`: with `epi_tile[0] = 128` (or `64`) and `c_dtype_bytes = 2`, byte count is `256` (or `128`), still 16-byte aligned.

---

## Part C (Stretch) — Fuse `capped_swiglu` into `w13` Epilogue (Stacked PR #3)

- Because `w13` packs interleaved `(gate, up)` columns `[2*i, 2*i+1]` into width `2 * N = 4608`, every `128`-column `mma_inst_shape_mnk[0]` tile contains `64` complete `(gate, up)` pairs.
- In SM100 `tcgen05` `32x32b` TMEM-to-register copy (`tiled_copy_t2r`), each of the `128` epilogue threads holds one `M_mma` (= `N_weight`) column across multiple token rows: even thread `2k` holds `gate`, odd thread `2k + 1` holds `up`.
- A single `__shfl_xor_sync(0xFFFFFFFF, val, 1)` pairs `(gate, up)` in registers; after prefetching `gammas[out_row]` into SMEM alongside `smem_row_scales`, computing `capped_swiglu` -> `bf16` writes **`[rows, 2304]` BF16 (`4.6 KB/row`)** instead of **`[rows, 4608]` FP32 (`18.4 KB/row`)** — a **4x HBM traffic reduction**!
- Downstream `swiglu_quantize_routed` simplifies into a pure `bf16 -> nvfp4` quantization kernel over `[rows, 2304]`.
- **Complexity check:** Requires updating `epi_tile[0]` / SMEM layout from `128` columns to `64` output columns (only even threads write `tRS_rC`, or pack two columns per thread before `r2s`). Only pursue Part C after Parts A and B are landed and measured on `4x B200`.

---

## Verification & Benchmarking Plan

- **Unit tests to extend & run:**
  - `test/registered/unit/models/test_inkling2_moe_kernels.py`
  - `test/registered/unit/models/test_inkling2.py`
  - Add randomized parity tests across `tokens in {1, 2, 4, 8, 16, 32, 48, 56, 64, 128}`, `experts in {16, 96, 128}`, `ep_rank in {0..3}`, skewed routing (0-row experts, 1-row experts, 32-row experts, >128-row experts), zero inputs, subnormal/large `amax`, and non-zero `gate_cap`/`up_cap`.
  - Verify **exact bitwise identity** (`uint8` `values`, `uint8` `x_scales`, `float32` `amax`, and `bfloat16` GEMM outputs) against `main`.
- **CUDA graph capture/replay test:** Capture at `tokens = 8, 32, 56`; replay with completely different active expert sets and row counts; verify zero stale tail scales in `x_scales`.
- **B200 microbenchmark:** Compare `quantize_routed`, `swiglu_quantize_routed`, and full `_nvfp4_routed` (`w13 + swiglu_quant + w2`) latency inside CUDA graph replays at `tokens = 1, 8, 16, 32, 48, 56, 64` (EP4, `96` local experts, `K = 4608`, `N = 2304`).
- **E2E check:** Same-host alternating `4x B200` `Inkling-2-Small` step latency at `c = 1, 2, 4, 6` (`ctx = 128` and `ctx = 8192`).
