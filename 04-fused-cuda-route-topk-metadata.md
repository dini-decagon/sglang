# 04 — Fused CUDA `route_topk` + `route_metadata` for Small Batches (`SM100`)

[Back to Index](./README.md)

- **Measured GPU share:** `~3%–5%` of total verify GPU time on `4x B200` / `4x B300` across `48` MoE layers.
- **Base commit audited:** `0103c5ed1a` (`sgl-project/sglang` `main`).
- **Key files:**
  - `python/sglang/kernels/ops/moe/inkling2_route.py` (`_route_topk`, `_route_metadata`, `ROUTE_CUDA_MIN_IDS = 512`, lines `13–345`)
  - `python/sglang/kernels/jit/csrc/inkling2/route.cuh` (existing CUDA `route_metadata` for `n > 512`)
  - `python/sglang/kernels/jit/csrc/inkling2/moe_route_lowm_sm120.cuh` (existing SM120 fused `route_topk_meta_lowm_kernel` reference)
  - `python/sglang/srt/models/inkling_common/inkling2_moe.py` (`Inkling2Gate` + `Inkling2MoE._forward_routed`)

---

## Current Bottlenecks on `main` (`0103c5ed1a`)

For verify batches `bs = 1..7` (`tokens = 8..56`, `ids = tokens * 8 = 64..448`), `n <= ROUTE_CUDA_MIN_IDS` (`512`), so every MoE layer launches **two separate Triton kernels**:

1. **Kernel 1 — Triton `_route_topk` (`inkling2_route.py:20-155`):**
   - Sums split-K router partials `[groups, m, 384]` -> `logits [m, 384]`.
   - **Writes the full `[m, 384]` FP32 `logits` tensor to HBM (`line 72`), issues `tl.debug_barrier()` (`line 88`), and reads back `Logits + row * N + ids` (`line 89`)** just to retrieve the `8` selected top-k logits for `_logsigmoid_renorm8`!
   - `logits` is never used again after `_route_topk` in serving (verify callers of `route_topk` to confirm `logits` is unused on the hot MoE path).
   - Launches `grid = (m,)` with `BLOCK_N = 512` (`next_power_of_2(384)`), doing full Triton `tl.topk` + `tl.sort` over 512 keys per token.

2. **Kernel 2 — Triton `_route_metadata` (`inkling2_route.py:158-345`):**
   - Launches a **single CTA (`grid = (1,)`)** that reads `ids` and `weights` back from HBM (`n = 64..448`).
   - Runs a Triton bitonic sort (`tl.sort((ids << 12) | offs)`), writes `SortedIds`, `Src2Dst`, `Dst2Src`, `Gammas` to HBM, issues **`tl.debug_barrier()` (`line 224`)**, binary-searches `SortedIds` in global memory (`line 231`), writes `Offsets`, issues **another `tl.debug_barrier()` (`line 236`)**, reads `Offsets` back, computes `Counts` and `BlockOffsets`, issues **a third `tl.debug_barrier()` (`line 247`)**, and binary-searches `BlockOffsets` in global memory (`line 254`) to write `Schedule`!
   - Across `48` layers, this adds `48` extra kernel launches, `48` HBM round-trips for `logits`/`ids`/`weights`, and `144` global-memory barrier/reload sequences.

3. **Existing SM120 precedent:**
   - `moe_route_lowm_sm120.cuh` ALREADY proved this fusion on SM120 (`route_topk_meta_lowm_kernel`), fusing split-K partial reduction + sigmoid + bias + stable top-8 selection + exact logsigmoid renorm + stable counting sort + `src2dst`/`dst2src`/`gammas`/`offsets` into **one single-CTA CUDA kernel**!
   - However, `moe_route_lowm_sm120.cuh` is currently specialized for SM120 (`kNumExperts = 128`, EP1 only, no `counts`/`block_offsets`/`schedule`/`sorted_ids`).

---

## Proposed Design — General SM100 Fused `route_topk_meta` CUDA Kernel

Create a CUDA JIT kernel (in `python/sglang/kernels/jit/csrc/inkling2/route.cuh` or a new `route_fused.cuh`) covering `tokens <= 64` (`n <= 512`) and `num_experts <= 512` (specifically `384` for `Inkling-2-Small`, templated on `E_GLOBAL` or `kExpertsPow2 = 512`):

### Single-CTA Architecture (`kBlockThreads = 512` or `1024`, `16..32` Warps)

1. **Phase 1 — Parallel Top-K + Logsigmoid Renorm (in registers & SMEM, zero HBM write of `logits`):**
   - Assign `1` warp per token (looping over `t = warp; t < T; t += kWarps`; for `T <= 32` with `1024` threads = `32` warps, every token runs simultaneously in `1` wave; for `T = 33..64`, `2` iterations per warp).
   - Each lane handles `E_GLOBAL / 32` experts (`384 / 32 = 12` experts per lane — fits easily in registers, vectorized `float4` loads when `E_GLOBAL % 128 == 0`!).
   - Reduce `groups` split-K partials in exact group order (`0, 1, ..., groups - 1`, matching `inkling2_route.py:70-71` with `-fmad=false` / `__fadd_rn` so FP32 accumulation is bitwise identical!).
   - Compute `selection = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-logit))) + bias` and 64-bit stable tie-break key `(ord_f32(selection) << 16) | (kBlockN - e)`.
   - Extract top-8 via 8 warp-wide max reductions (just like `moe_route_lowm_sm120.cuh:120-145`), keeping the exact selected `logit` in registers — **completely eliminating the `[m, 384]` `logits` HBM write and reload!**
   - Compute `_logsigmoid_renorm8` in exact reduction order `((0+2)+(1+3))+((4+6)+(5+7))` (`inkling2_route.py:101-116`) * `route_scale` * `*global_scale`, storing `(ids[t*8+k], weights[t*8+k])` directly in shared memory (`s_ids[512]`, `s_w[512]`) AND writing `ids`/`weights` out if needed by callers (e.g., `RoutedExchange` or diagnostics).

2. **Phase 2 — Single-CTA In-SMEM Counting Sort + EP Slice + Schedule Generation (`__syncthreads()`, zero global reloads):**
   - All `n = T * 8 <= 512` `(id, weight)` pairs are already in SMEM (`s_ids`, `s_w`)!
   - Histogram `s_counts[E_GLOBAL]` using warp-level chunk counts (no global atomics, exact stability via chunk prefix sums as in `moe_route_lowm_sm120.cuh:71` or 16-bit prefix over `chunks <= 16` × `E_GLOBAL = 384` -> `16 * 384 * 2 = 12 KB` SMEM — fits effortlessly inside B200's 228 KB SMEM!).
   - Exclusive prefix sum over `E_GLOBAL = 384` -> `s_global_offsets[0..384]` in SMEM (`1` warp + block scan).
   - Scatter `src2dst`, `dst2src`, `sorted_ids`, and `gammas` in a single coalesced pass using `(s_global_offsets[e] + stable_rank_in_expert)`.
   - Slice local EP range `[start, start + num_local)`:
     - Write `offsets[0..num_local]` = `s_global_offsets[start..start + num_local]` and `counts[0..num_local-1]` directly from SMEM.
     - Compute `blocks[e] = (counts[e] + block_size_m - 1) / block_size_m`, scan in SMEM -> `s_block_offsets[0..num_local]`, write `block_offsets`.
     - Generate `schedule[0..max_blocks-1]` via binary search over `s_block_offsets` in **SMEM** (zero global memory reads!) and write `schedule` directly.

3. **PDL integration:**
   - Issue `griddepcontrol.wait;` right before loading `partials` (after zeroing SMEM chunk counts and loading `bias` and `global_scale`!).
   - Issue `griddepcontrol.launch_dependents;` as soon as `offsets`, `dst2src`, and `src2dst` are stored so `quantize_routed` can overlap its prologue setup.

### Caller Integration

- Inspect `Inkling2Gate` (`python/sglang/srt/models/inkling_common/inkling2_moe.py`) to confirm when `route_topk` is called immediately before `_forward_routed`:
  - Today `Inkling2Gate` returns `(weights, ids)` (and discards `logits`) and passes them straight into `Inkling2MoE._forward_routed` -> `route_metadata(...)`.
  - When `tokens <= 64` (and not MegaMoE / not SM120 / not HIP / `top_k == 8`), pass the router partials (or call a fused `route_topk_metadata` helper directly in `Inkling2MoE` / `Inkling2Gate`) to execute both stages in **one kernel**.
- Also check `ROUTE_CUDA_MIN_IDS = 512` for standalone `route_metadata` (used when `route_topk` isn't fused, e.g. when `logits` are explicitly needed or `tokens > 64`): benchmark `route.cuh` vs Triton `_route_metadata` at `n = 64..512` too, since `route.cuh` may already beat Triton at smaller `n` once SMEM histogramming replaces bitonic sort.

---

## Edge Cases & Bitwise Parity Checklist

- **Floating-point order:**
  - Partial sum order must match `for group in range(1, GROUPS): logits = logits + ...` without FMA contraction (`__fadd_rn`).
  - Sigmoid must match `tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))` (`__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-logit)))`).
  - Tie-breaking: lower expert index wins on equal selection score (`(ord_f32(sel) << 16) | (BLOCK_N - e)`).
  - Logsigmoid reduction: exact tree `((0+2)+(1+3))+((4+6)+(5+7))` (`inkling2_route.py:109-115`).
- **Stability of `src2dst` / `dst2src`:** Equal expert IDs must stay in strictly increasing source-index order (`0..n-1`).
- **EP boundaries:** `start > 0`, `num_local < num_experts`, `offsets[0]` nonzero when earlier ranks own experts, `counts[e] == 0` for most experts at small `T`.
- **`bias is None`:** Handle optional router bias cleanly.
- **CUDA graph compatibility:** `T` is fixed at capture time (`bs * (gamma + 1)`), all allocations have deterministic shapes (`max_blocks = cdiv(n, block_size_m) + num_local - 1`), and zero host-device syncs occur.

---

## Verification & Benchmarking Plan

- **Unit tests:**
  - Extend `test/registered/unit/models/test_inkling2_moe_kernels.py` (and reference `test/registered/kernels/ops/moe/test_inkling2_route_lowm_sm120.py`).
  - Fuzz `T in {1, 2, 4, 8, 16, 24, 32, 48, 56, 64}`, `E_GLOBAL in {128, 384}`, `groups in {1, 2, 5}`, `bias in {None, tensor}`, `ep_size in {1, 4, 8}`, ties in router logits (explicitly test identical logits!), and verify **100% bitwise equality** on `ids`, `weights`, `sorted_ids`, `src2dst`, `dst2src`, `gammas`, `counts`, `offsets`, `block_offsets`, and `schedule`.
- **B200 microbenchmark:** Alternating CUDA-graph replay comparing `route_topk + route_metadata` (two Triton kernels) vs fused CUDA `route_topk_meta` at `T = 1, 8, 16, 24, 32, 48, 56, 64`, `E = 384`, `EP4` (`num_local = 96`), `groups = 5`.
- **E2E check:** Same-host `4x B200` `Inkling-2-Small` step latency at `c = 1, 2, 4, 6`.
