# 06 — Post-Stack 4x B200 Profile (`Inkling-2-Small`) & Next Optimization Targets

Follow-up profile taken on `4x NVIDIA B200` (`TP4/EP4`, `DSPARK`, `fa4`, `megamoe`, real `thinkingmachines/Inkling-2-Small` weights) with https://github.com/sgl-project/sglang/pull/60981, https://github.com/sgl-project/sglang/pull/60995, and https://github.com/sgl-project/sglang/pull/60974 stacked.

The #1 exposed MoE bottleneck from this profile (Triton `_routed_swap_ab_matmul` on MXFP8 MoE layers: `8.3%` steady-state in `verify_c1_ctx256`, `13.1%` in `verify_c4_ctx4k`) has since been implemented in https://github.com/sgl-project/sglang/pull/61018.

---

## Steady-State Exposed GPU Time Breakdown (`4x B200`)

Measured from `/tmp/inkling2_stacked_traces/` after skipping initial warmup skew (top exposed GPU kernels per stage):

### Decode / Verify (`DSPARK`)
| Kernel | `c=1, ctx=256` (`51.6 ms`) | `c=4, ctx=4k` (`79.7 ms`) | `c=8, ctx=4k` (`94.0 ms`) | Status |
|---|---:|---:|---:|---|
| Routed NVFP4 CuTeDSL GEMM | `17.6%` | `25.4%` | *(MegaMoE `52.7%`)* | Covered by https://github.com/sgl-project/sglang/pull/60995 |
| FlashAttention-4 (`fa4`) | `9.9%` | `12.7%` | `11.3%` | Upstream FA4 |
| `inkling2_routed_partial_ar::one_shot_kernel` | `9.2%` | `9.8%` | — | Covered by https://github.com/sgl-project/sglang/pull/60974 |
| Triton `_routed_swap_ab_matmul` (MXFP8) | `8.3%` | `13.1%` | — | Covered by https://github.com/sgl-project/sglang/pull/61018 |
| **`AttnResFwdKernel` (`inkling2_attn_res`)** | **`6.4%`** | **`4.3%`** | **`5.3%`** | **Open target (check overlap with https://github.com/sgl-project/sglang/pull/58372)** |
| `all_reduce_1shot_push_kernel` (attention AR) | `3.5%` | `3.0%` | `3.2%` | Flag A/B in Note 03 (`ATTN_PUSH_ALL_REDUCE`) |
| `inkling2_prologue::prologue_kernel` | `3.5%` | `2.3%` | `2.7%` | Small BF16 prologue |
| `RMSNormFwd` + `QKL2ClipFwd` | `3.0%` | `<2%` | `1.7%` | **Open target (check https://github.com/sgl-project/sglang/pull/58372 fusion)** |
| `sconv_kernel` (`W=4`) | `<2%` | `<2%` | `2.6%` | Small verify kernel |
| **Triton `_linear_k_group_partials` (router)** | `<2%` | **`2.1%`** | **`2.4%`** | **Open target (Note 04)** |

### Prefill (`prefill_8k`, `340.5 ms` steady-state exposed)
| Kernel | Share | Time | Status |
|---|---:|---:|---|
| `deep_gemm::sm100_fp8_fp4_mega_moe_impl` | `31.0%` | `105.4 ms` | DeepGEMM |
| cuBLASLt `nvjet_sm100` dense GEMMs | `14.4%` | `48.8 ms` | Dense QKVR / O-proj |
| **`AttnResFwdKernel` (`inkling2_attn_res`)** | **`10.1%`** | **`34.3 ms`** | **Open target (check https://github.com/sgl-project/sglang/pull/58372)** |
| FlashAttention-4 (`fa4`) | `9.5%` | `32.2 ms` | Upstream FA4 |
| `inkling_multimem_one_shot_fused_kernel` | `8.8%` | `30.0 ms` | Attention all-reduce |
| **`_sconv_prefill_kernel` (Triton)** | **`6.4%`** | **`21.7 ms`** | **Open upstream PR https://github.com/sgl-project/sglang/pull/58371** |
| **`RMSNormFwd` + `QKL2ClipFwd`** | **`5.0%`** | **`16.9 ms`** | **Open target (check https://github.com/sgl-project/sglang/pull/58372)** |
| **Triton `_linear_k_group_partials` + `_route_topk`** | **`7.3%`** | **`24.9 ms`** | **Open target (`4.9%` partials + `2.4%` top-k)** |

---

## Future Optimization Backlog (Ranked by Remaining Uncovered Impact)

1. **Inkling-2 Router (`_linear_k_group_partials` + `_route_topk` + `route_metadata`)**
   - **Impact:** `7.3%` (`24.9 ms`) of exposed `prefill_8k` GPU time and `2.1%–2.4%` of `c=4`/`c=8` verify time (runs `48x` per forward pass).
   - **Direction:**
     - Decode/verify (`tokens <= 64`): implement Note 04 (fused SM100 CUDA `route_topk` + `route_metadata` removing intermediate `[m, 384]` logits HBM round-trip and three Triton global barriers).
     - Prefill (`tokens >= 512`): fuse or optimize `_linear_k_group_partials` reduction + `_route_topk` so `prefill_8k` does not spend `16.7 ms` in Triton partials and `8.2 ms` in `_route_topk`.
   - **No competing upstream PR found.**

2. **`AttnResFwdKernel` + `RMSNormFwd` (`inkling2_attn_res`, `inkling2_rms_norm`)**
   - **Impact:** `6.4%` (`c=1`), `4.3%` (`c=4`), `5.3%` (`c=8`), and `10.1%` (`34.3 ms`) in `prefill_8k` (runs `96x` per forward pass: before attention and before MLP), plus `3.0%–5.0%` in `RMSNormFwd` / `QKL2ClipFwd`.
   - **Direction:** Check status of https://github.com/sgl-project/sglang/pull/58372 (fuses RMSNorm epilogue into `AttnResFwdKernel` on CUDA) first; if merged or stale, optimize `AttnResFwdKernel` memory-access vectorization / block reduction and `QKL2ClipFwd`.

3. **Short-Convolution Prefill (`_sconv_prefill_kernel`)**
   - **Impact:** `6.4%` (`21.7 ms`) in `prefill_8k` (`2.6%` in `c=8` verify for `sconv_kernel`).
   - **Direction:** Monitor https://github.com/sgl-project/sglang/pull/58371 (register-shift `W=4` CUDA prefill `sconv` kernel) to avoid duplicating work.

4. **Small-Batch CUDA `gate_sink.cuh` & Flag A/Bs (Note 03)**
   - **Impact:** Vectorize `gate_sink.cuh`, lower `GATE_SINK_CUDA_MIN_ROWS` below `64`, and run `4x B200` A/Bs for `SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1` and `SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE=0`.
