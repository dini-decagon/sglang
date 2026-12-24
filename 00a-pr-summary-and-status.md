# Inkling-2 PR Summary & Current Status

High-level TL;DR and live status for all **14 Inkling-2 / Inkling-2-adjacent PRs** opened on `sgl-project/sglang` (snapshot verified `2026-12-24`).

- **Totals:** `14` PRs — **1 merged** (https://github.com/sgl-project/sglang/pull/57623), **13 open** (all `13/13` `MERGEABLE`, zero merge conflicts).
- **Review & CI state:**
  - **Full CI green (`0` failures):** https://github.com/sgl-project/sglang/pull/57623 (merged) and https://github.com/sgl-project/sglang/pull/57622 (`122` passed, `0` failed, awaiting maintainer approval).
  - **Awaiting maintainer `/tag-and-rerun-ci` + review (`12` PRs):** All non-gated checks (including `Check PR title` and lint) pass. Their only red check (`pr-test-finish`) occurs because base GPU CI is skipped until a maintainer triggers `/tag-and-rerun-ci`.

---

## At-a-Glance Table

### 1. Routed MoE Kernels & EP Communication (B200 / B300 Verify Hot Path)

| PR | Area | TL;DR | Verified Impact (`B200` / `4x B200`) | Status |
|---|---|---|---|---|
| https://github.com/sgl-project/sglang/pull/61018 | MXFP8 Grouped GEMM | SM100 CuTeDSL persistent grouped MXFP8 GEMM (`1-CTA`/`2-CTA` + swizzled activation scales) replacing Triton `_routed_swap_ab_matmul` | `1.02x–2.03x` cold-L2 4-kernel chain; up to `+3.67%` avg (`+4.26%` best) E2E tok/s on `4x B200` (`4/4` exact greedy) | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/60995 | NVFP4 Grouped GEMM | `2-CTA` cluster, `64`-row token tile, TMA L2 hints, and fused scale+BF16 epilogue + `swiglu_quantize_bf16` | `1.10x–1.15x` cold-L2 5-kernel chain (`0.27–0.51 ms` saved / 48L); `100%` bitwise parity | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/60981 | Routed Quantization | Warp-broadcast scale encoding, vectorized 16-val/lane `quantize_routed`, skip idle-CTA `zero_tails`, faster capped SwiGLU (`routed_quant.cuh`) | `1.06x–2.39x` on `quantize`, `1.06x–1.58x` on `swiglu_quantize`, `1.21x–1.57x` on MXFP8 prefill (`up to 3.9 ms`/48L); `100%` bitwise parity | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/60974 | EP MoE Combine | PDL-enabled CUDA JIT kernel fusing local `routed_partial` reduction with Lamport 1-shot/2-shot push all-reduce -> BF16 | `1.25x–1.75x` standalone EP4 combine; `1.15%–6.90%` full 6-kernel MoE layer reduction (`0.15–0.64 ms`/48L); `100%` bitwise parity | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/59242 | MegaMoE Dispatch | Separate MegaMoE token threshold for MXFP8 (`default=1`) vs NVFP4 (`default=64`) so MXFP8 avoids slow Triton fallback when MegaMoE is active | `-4.1%` to `-6.3%` E2E verify step latency (`-0.45` to `-0.80 ms`) at `c=2..6` on `4x B200` | **OPEN** · `MERGEABLE` · Needs review + CI tag |

### 2. Attention, Short-Conv, and Speculative Decoding (`DSPARK` / `MTP`)

| PR | Area | TL;DR | Verified Impact (`B200` / `4x B200`) | Status |
|---|---|---|---|---|
| https://github.com/sgl-project/sglang/pull/60793 | Short-Conv Scatter | Per-block host-cached descriptor table + `uint64` (`4x BF16`) packing in multi-type conv state scatter after speculative verify | `1.50x–2.28x` faster scatter kernel across `B=1..192` on `B200`; `100%` bitwise parity | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/59243 | Attention QKVR Prefill | Enable 3-slice QKVR prefill (`_project_qkvr_3src_sliced`) on NVIDIA CUDA (`AUTO` and `TORCH` BF16 backends, `M >= 1024`) to avoid wasted stacked-matmul FLOPs | `-2.0%` to `-3.1%` (`-1.44` to `-6.69 ms`) prefill latency at `M=4k..16k`; `0.0000` max diff | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/57577 | MegaMoE Batch Gate | Add `SGLANG_OPT_INKLING2_MEGA_MOE_MIN_BATCH_SIZE` (`default=2`) to keep `bs=1` decode/verify on routed MoE while allowing `bs >= 2` to use MegaMoE | Protects `c=1` (`+6.6%` vs ungated) while gaining `+3.4%` QPS / `-4.2%` E2E p50 at `c=4` long-context | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/57575 | FA4 + DSPARK Glue | Wire `FlashAttentionBackend.glue_draft_metadata()` for `DSPARK` draft steps inside CUDA graphs to cut host launch/sync overhead | `-30.5%` `cudaMemsetAsync`, `-12.0%` `cudaMemcpyAsync`, `-12.9%` `cuLaunchKernelEx`, `-23.1%` `cudaEventSynchronize` wait | **OPEN** · `MERGEABLE` · Needs review + CI tag |

### 3. Serving Features, Prefix Caching & Disaggregated P/D

| PR | Area | TL;DR | Verified Impact | Status |
|---|---|---|---|---|
| https://github.com/sgl-project/sglang/pull/60986 | Hybrid Prefix Cache | Opt-in per-request prefix checkpoint hints (`prefix_checkpoint_len`, `cache_checkpoint_message_index`) for hybrid Mamba/conv/GDN caches under level-2 retention | `11.4x–12.0x` lower Turn-2 TTFT (`465 ms -> 38.7 ms`), `0% -> 99.51%` prompt cache hit rate on `H100` (`Qwen3.5-9B`), exact greedy match | **OPEN** · `MERGEABLE` · Needs review + CI tag |
| https://github.com/sgl-project/sglang/pull/57576 | Disaggregated P/D | Carry per-request `f_rnn` features from prefill to decode workers and preserve `dflare_norm` on pruned prefill workers to enable Inkling-2 MTP disaggregated P/D serving | Lifts hard `ValueError` blocker; `40/40` disaggregated requests exact match with colocated acceptance length on `B200` | **OPEN** · `MERGEABLE` · Needs review + CI tag |

### 4. Startup / Compile Latency, Loader & Compatibility Fixes

| PR | Area | TL;DR | Verified Impact | Status |
|---|---|---|---|---|
| https://github.com/sgl-project/sglang/pull/57623 | Draft Model Loader | Filter format-specific `extra_config` keys (`enable_gds`, `max_inflight_bytes`) when draft model overrides `--load-format` (e.g., `fastsafetensors` target + `auto` draft) | Fixes startup crash (`ValueError: Unexpected extra config keys`) on fastsafetensors + Inkling-2 MTP | **MERGED** (`2026-12-23`) |
| https://github.com/sgl-project/sglang/pull/57622 | Startup Compile Time | Persist all 5 Inkling-2 CuTeDSL modules (`attn_res`, `grouped_nvfp4`, `qk_l2_clip`, `rms_norm`, `flash_fwd_sm100_bias_decode`) in `SGLANG_CUTE_AOT_CACHE_DIR` | Eliminates `38` per-rank `cute.compile` calls on restart (`15.34 s -> 0.00 s`, `-100%`) | **OPEN** · `MERGEABLE` · **CI green (`122/122`)**, needs approval |
| https://github.com/sgl-project/sglang/pull/60978 | Multi-GPU Compatibility | Replace hardcoded `is_sm120` gates with cached capability probes (`supports_multicast`, `supports_symm_mem`) and clean collective fallbacks on non-NVSwitch / PCIe topologies | Fixes non-multicast / non-symm-mem crashes (remaining scope of `#51896`); verified on `4x B200` with `TORCH_SYMM_MEM_DISABLE_MULTICAST=1` | **OPEN** · `MERGEABLE` · Needs review + CI tag |

---

## Detailed TL;DR by PR

### Routed MoE & EP Communication

- **https://github.com/sgl-project/sglang/pull/61018 — SM100 CuTeDSL persistent grouped MXFP8 GEMM** *(Note 06 #1)*
  - **Problem:** Even after NVFP4 optimization, the `8` MXFP8 MoE layers in `Inkling-2-Small` ran Triton `_routed_swap_ab_matmul` and took `8.3%–13.1%` of steady-state exposed GPU time in `4x B200` verify traces.
  - **Change:** Added `mxfp8_quantize_routed` and `mxfp8_swiglu_quantize_swizzled` in `routed_quant.cuh` (CUTLASS 128x4 swizzled UE8M0 scales) + `_RoutedSwapMxfp8Gemm` in `inkling2_cute_grouped_nvfp4.py` (`1-CTA (128, 32)` for `token_tile=32`, `2-CTA (256, 64/128)` with multicast for larger tiles, TMA L2 hints, CUDA-graph-safe weight scale reload).
  - **Status:** Open (`2026-12-24`), `MERGEABLE`, `55/55` B200 unit tests passed, `4x B200` E2E greedy parity + throughput verified.

- **https://github.com/sgl-project/sglang/pull/60995 — 2CTA cluster, 64-row tile, L2 hints, and fused scale+BF16 epilogue for grouped NVFP4 GEMM** *(Note 01 Part B)*
  - **Problem:** Routed NVFP4 grouped GEMMs ran 1-CTA without TMA L2 eviction hints, jumped directly from `32` to `128` rows, and wrote unscaled FP32 `[rows, 4608]` intermediates to HBM.
  - **Change:** Added SM100 `2-CTA` cluster MMA (`256 x token_tile`), a `64`-row tile tier, `evict_first`/`evict_last` TMA L2 hints, fused scale+BF16 epilogue in `routed_swap_matmul`, and `swiglu_quantize_bf16`.
  - **Status:** Open (`2026-12-23`), `MERGEABLE`, `100%` bitwise parity vs `main`, `46/46` MoE kernel tests + `50/50` model tests passed on B200.

- **https://github.com/sgl-project/sglang/pull/60981 — Optimize routed NVFP4 and MXFP8 quantize kernels** *(Note 01 Part A)*
  - **Problem:** `quantize_routed`, `swiglu_quantize_routed`, and `mxfp8_swiglu_quantize_routed` recomputed scales per thread, issued narrow 2-byte/1-byte stores, ran `zero_tails` on idle EP CTAs, and ran `__fdiv_rn` per element in capped SwiGLU.
  - **Change:** Warp-broadcast scale encoding, 16-value/lane `uint2` + warp-packed `uint32_t` stores, skip idle-CTA tail zeroing, and fast capped SwiGLU math — preserving `100%` bitwise equality.
  - **Status:** Open (`2026-12-23`), `MERGEABLE`, B200 microbenchmarks + unit tests passed.

- **https://github.com/sgl-project/sglang/pull/60974 — Fuse EP `routed_partial` with Lamport push all-reduce** *(Note 02)*
  - **Problem:** Combining EP MoE outputs took 2–3 separate kernels (`routed_partial` -> FP32 all-reduce -> BF16 cast) with an intermediate FP32 `[tokens, hidden]` HBM round-trip across all 48 layers.
  - **Change:** Added `routed_partial_all_reduce.cuh` (PDL-enabled CUDA JIT kernel) reusing `CustomAllReduceV2`'s existing `PushPlane`/`PushEpoch` with zero extra symmetric memory, selecting 1-shot or 2-shot push and outputting canonical BF16 directly.
  - **Status:** Open (`2026-12-23`), `MERGEABLE`, `54/54` 2-GPU and `54/54` 4-GPU B200 tests passed bit-exact.

- **https://github.com/sgl-project/sglang/pull/59242 — Per-precision MegaMoE token threshold (`MXFP8` vs `NVFP4`)**
  - **Problem:** One shared `SGLANG_OPT_INKLING2_MEGA_MOE_MIN_TOKENS=64` forced the `8` MXFP8 layers onto slow Triton routed matmul at `tokens < 64`, even though DeepGEMM MegaMoE beat Triton there.
  - **Change:** Added `SGLANG_OPT_INKLING2_MEGA_MOE_MXFP8_MIN_TOKENS` (default `1`) while keeping NVFP4 at `64`.
  - **Status:** Open (`2026-12-18`), `MERGEABLE`, `103` B200 unit tests + `4x B200` E2E benchmarks passed.

### Attention, Short-Conv, and Speculative Decoding

- **https://github.com/sgl-project/sglang/pull/60793 — Direct per-block lookup and `uint64` packing in multi-type conv scatter**
  - **Problem:** After speculative verify, `_fused_conv_window_scatter_multi_kernel` looped over all `6` conv pools inside every Triton block and copied 2-byte `BF16` elements.
  - **Change:** Expanded the cached host pointer table to one descriptor per block and packed contiguous aligned BF16 copies into `tl.uint64` (`4x` wider loads/stores).
  - **Status:** Open (`2026-12-23`), `MERGEABLE`, `1.50x–2.28x` kernel speedup on B200, bitwise parity across 192 fuzz cases + CUDA graphs.

- **https://github.com/sgl-project/sglang/pull/59243 — Enable 3-slice QKVR prefill on CUDA and torch BF16 backend**
  - **Problem:** `_project_qkvr_3src_sliced` avoided wasted FLOPs from stacking `(q, k, v)` into `3M x H` on global attention layers, but was restricted to SM120 `AUTO` backend.
  - **Change:** Enabled it on all NVIDIA CUDA GPUs (`AUTO` and `TORCH` BF16 backends) for `M >= 1024` (keeping `M >= 256` on SM120).
  - **Status:** Open (`2026-12-18`), `MERGEABLE`, `-2.0%` to `-3.1%` prefill latency on B200.

- **https://github.com/sgl-project/sglang/pull/57577 — Gate MegaMoE decode and verify dispatch on batch size**
  - **Problem:** Lowering `MEGA_MOE_MIN_TOKENS` below `64` helped `bs >= 2` long-context verify but regressed `bs = 1` decode/verify latency (`-5.8%`).
  - **Change:** Added `SGLANG_OPT_INKLING2_MEGA_MOE_MIN_BATCH_SIZE=2` so `bs == 1` stays on the faster routed MoE path while `bs >= 2` uses MegaMoE.
  - **Status:** Open (`2026-12-13`), `MERGEABLE`, `69/69` unit tests + `4x B200` E2E benchmarks passed.

- **https://github.com/sgl-project/sglang/pull/57575 — Wire FA4 draft metadata glue graph for DSpark**
  - **Problem:** `DSPARK` draft steps on FA4 fell back to eager host-driven metadata updates per draft step.
  - **Change:** Implemented host-free `FlashAttentionBackend.glue_draft_metadata()` and forwarded it through `HybridLinearAttnBackend`.
  - **Status:** Open (`2026-12-13`), `MERGEABLE`, `7` unit tests + `4x B200` nsys trace verified (`-23.1%` `cudaEventSynchronize` wait).

### Serving Features, Prefix Caching & Disaggregated P/D

- **https://github.com/sgl-project/sglang/pull/60986 — Per-request targeted prefix checkpoint hints for hybrid cache** *(Note 05 Part A)*
  - **Problem:** Under default `--hybrid-cache-checkpoints-level 2`, multi-turn agentic prompts sharing a long prefix with a volatile final user turn miss the recurrent-state prefix cache (`0%` hit rate) unless global level-3 chunk checkpoints are turned on for every request.
  - **Change:** Added opt-in `prefix_checkpoint_len` (all endpoints) and `cache_checkpoint_message_index` (`/v1/chat/completions`) to publish and retain one targeted branch checkpoint at the caller-specified prefix boundary.
  - **Status:** Open (`2026-12-23`), `MERGEABLE` (rebased/merged `upstream/main` on `2026-12-24`), verified on `H100` (`12.0x` Turn-2 TTFT reduction).

- **https://github.com/sgl-project/sglang/pull/57576 — Enable disaggregated P/D serving for Inkling2 MTP**
  - **Problem:** `Inkling2MTPWorker` raised `ValueError` under disaggregated P/D because prefill-side `f_rnn` state was not transferred to decode workers.
  - **Change:** Carried per-request `f_rnn` via `hidden_states_tensor` only in P/D prefill mode, preserved `dflare_norm` on pruned prefill workers, and imported `f_rnn` on decode workers.
  - **Status:** Open (`2026-12-13`), `MERGEABLE`, `24/24` unit tests + live `40/40` disaggregated `B200` serving verified.

### Startup, Loader & Compatibility Fixes

- **https://github.com/sgl-project/sglang/pull/57623 — Filter format-specific `extra_config` keys on draft `load_format` override**
  - **Problem:** `--load-format fastsafetensors --model-loader-extra-config '{"enable_gds":false}'` crashed when loading speculative draft models with a different `load_format`.
  - **Change:** Added `filter_extra_config_for_load_format()` when an explicit draft `load_format` override differs from the target model's loader.
  - **Status:** **MERGED** (`2026-12-23`).

- **https://github.com/sgl-project/sglang/pull/57622 — Persist CuTeDSL kernels in `SGLANG_CUTE_AOT_CACHE_DIR`**
  - **Problem:** Restarting Inkling-2 on `4x B200` recompiled `38` CuTeDSL kernels per rank (`~15.3 s` wasted per startup) despite `SGLANG_CUTE_AOT_CACHE_DIR` being enabled.
  - **Change:** Wired all 5 Inkling-2 CuTeDSL modules into `cute_aot_cache.get_jit_cache(..., enable_tvm_ffi=True)` with process-local L1 caches.
  - **Status:** Open (`2026-12-13`), `MERGEABLE`, **full CI green (`122/122`, `0` failures)** — ready for maintainer approval/merge.

- **https://github.com/sgl-project/sglang/pull/60978 — Capability-based non-multicast and non-symm-mem collective fallbacks**
  - **Problem:** Inkling-2 collectives hardcoded `is_sm120` gates instead of probing NVLink multicast and P2P symmetric-memory support, failing on non-NVSwitch / PCIe topologies (`#51896`).
  - **Change:** Added cached, CUDA-graph-safe `supports_multicast()` and `supports_symm_mem()` probes with clean `group.all_reduce` fallbacks across attention and MoE.
  - **Status:** Open (`2026-12-23`), `MERGEABLE`, `Check PR title` green, `4x B200` multicast-disabled E2E verified.

---

## Interactions & Merge Order Notes

1. **Ready to merge immediately (no overlap, CI green):**
   - https://github.com/sgl-project/sglang/pull/57622 (full CI already passed `122/122`).
2. **Independent PRs (zero file overlap with each other):**
   - https://github.com/sgl-project/sglang/pull/60793, https://github.com/sgl-project/sglang/pull/59243, https://github.com/sgl-project/sglang/pull/57575, https://github.com/sgl-project/sglang/pull/57576, https://github.com/sgl-project/sglang/pull/60986.
3. **Routed MoE kernel stack (small shared-file merge when landing sequentially):**
   - https://github.com/sgl-project/sglang/pull/60981 (`routed_quant.cuh`), https://github.com/sgl-project/sglang/pull/60995 (`inkling2_cute_grouped_nvfp4.py` + `routed_quant.cuh` + `inkling2_moe.py`), https://github.com/sgl-project/sglang/pull/60974 (`inkling2_comm.py` + `inkling2_moe.py`), https://github.com/sgl-project/sglang/pull/61018 (`inkling2_cute_grouped_nvfp4.py` + `routed_quant.cuh` + `inkling2_moe.py`), and https://github.com/sgl-project/sglang/pull/60978 (`inkling2_comm.py` + `inkling2_moe.py`).
   - All five are currently `MERGEABLE` independently against `upstream/main`; whichever merges first only requires a trivial rebase on the others.
4. **MXFP8 threshold vs. MXFP8 CuTeDSL GEMM (complementary):**
   - https://github.com/sgl-project/sglang/pull/59242 routes MXFP8 layers to DeepGEMM MegaMoE when MegaMoE is enabled (`tokens < 64`).
   - https://github.com/sgl-project/sglang/pull/61018 speeds up the routed MXFP8 path itself whenever routed MXFP8 runs (MegaMoE off, `EP=1`, `bs=1` under https://github.com/sgl-project/sglang/pull/57577, or default threshold `64`).
   - If https://github.com/sgl-project/sglang/pull/61018 lands before https://github.com/sgl-project/sglang/pull/59242, re-benchmark the MXFP8 MegaMoE crossover (`SGLANG_OPT_INKLING2_MEGA_MOE_MXFP8_MIN_TOKENS`) against CuTeDSL rather than Triton.
