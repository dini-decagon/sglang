# Inkling-2 Optimization Roadmap (NVIDIA SM100 / B200 & B300)

Engineering design notes capturing high-impact optimization opportunities for `Inkling-2` serving in SGLang on NVIDIA Blackwell (`SM100`, `4x B200` / `4x B300`, `TP4` / `EP4`), audited against `sgl-project/sglang` `main` at commit `0103c5ed1a` (`0103c5ed1ac25c24fd8507c853c458c278a78306`).

> **Looking for the high-level PR overview & live status?** See [00a — Inkling-2 PR Summary & Current Status](./00a-pr-summary-and-status.md) (`14` PRs: `1` merged, `13` open and `MERGEABLE`).

---

## Serving Regime & Profile Baseline

In Blackwell `TP4` / `EP4` serving with speculative decoding (`DSPARK`):

- **Model shape (`Inkling-2-Small` reference):** `48` layers, `hidden = 4608`, `intermediate = 2304` (`w13` output `4608`, `w2` output `4608`), `384` global experts (`96` local experts per rank on `EP4`), `top_k = 8`, `6` short-convolution (`ShortConvolution`) state pools.
- **Hot regime:** Speculative verification steps (`bs = 1..7`, `tokens = 8..56` at `gamma = 7`) account for `57%` to `89%` of total GPU kernel time at typical serving load.
- **Dispatch boundary:** `SGLANG_OPT_INKLING2_MEGA_MOE_MIN_TOKENS` defaults to `64` (`python/sglang/srt/environ.py:2695`). Every verify batch with `tokens < 64` runs the **routed NVFP4 MoE path** (`Inkling2MoE._forward_routed` -> `_nvfp4_routed` -> `_routed_output`), not DeepGEMM MegaMoE.
- **Why these targets matter:** For comparison, the multi-type conv-window verify scatter optimization (https://github.com/sgl-project/sglang/pull/60793) saves `< 0.2%` of a verify step at `bs = 4` (`~10–15 us` on a `~10 ms` step). Each target below sits on `3%` to `30%` of total GPU kernel time or directly improves serving capacity.

### Observed Verify-Phase GPU Time Breakdown (B200 / B300, `TP4` / `EP4`)

| Component | Share of GPU Time | Primary Code Path on `0103c5ed1a` |
|---|---:|---|
| Routed NVFP4 grouped GEMMs (`w13` + `w2`) | `15%–19%` | `python/sglang/kernels/ops/gemm/inkling2_cute_grouped_nvfp4.py` |
| `swiglu_quantize_routed` (+ `quantize_routed`) | `9.7%–10.9%` | `python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh` |
| BF16 attention all-reduce | `~8.3%` | `python/sglang/srt/models/inkling_common/inkling2_attn.py`, `inkling2_comm.py` |
| Triton `_routed_partial` | `~5.9%` | `python/sglang/kernels/ops/moe/inkling2_moe.py` |
| FP32 MoE partial-combine all-reduce + BF16 cast | `~5.6%` | `python/sglang/srt/models/inkling_common/inkling2_moe.py`, `inkling2_comm.py` |
| Triton `_gate_sink_kernel` | `~5.2%` | `python/sglang/kernels/ops/attention/inkling2_attn.py`, `gate_sink.cuh` |
| Triton `_route_topk` + `_route_metadata` | `~3%–5%` | `python/sglang/kernels/ops/moe/inkling2_route.py`, `route.cuh` |

---

## Ranked Optimization Notes

| Rank | Design Note | Target GPU Share | Scope & PR Split | Risk |
|---:|---|---:|---|---|
| 1 | [01 — Routed NVFP4 Quantization & CuTe GEMM Epilogue](./01-routed-nvfp4-quant-and-gemm-epilogue.md) | `25%–30%` | 2–3 stacked PRs (`routed_quant.cuh`, `routed_swap_matmul` scale+BF16 epilogue, optional `w13` SwiGLU epilogue) | Low (Part A) / Medium (Part B–C) |
| 2 | [02 — CUDA `routed_partial` & One-Shot Multimem All-Reduce](./02-cuda-routed-partial-and-oneshot-allreduce.md) | `~11.5%` | 1–2 PRs (`routed_partial.cuh`, FP32 one-shot `tokens <= 64` + direct BF16 output, optional `sconv` fusion) | Low-Medium |
| 3 | [03 — Small-Batch CUDA `gate_sink` & Verify Attention Flags](./03-small-batch-cuda-gate-sink-and-verify-attn.md) | `5.2%` (+ `8.3%` AR check) | 1 PR (multi-CTA vectorized `gate_sink.cuh` + `GATE_SINK_CUDA_MIN_ROWS = 1`) + 2 zero-code flag A/Bs | Low |
| 4 | [04 — Fused CUDA `route_topk` + `route_metadata`](./04-fused-cuda-route-topk-metadata.md) | `~3%–5%` | 1 PR (SM100 fused routing kernel for `tokens <= 64` with EP slicing and 128-row schedule) | Low-Medium |
| 5 | [05 — Hybrid Prefix-Cache Checkpoints & Host-Idle Triage](./05-serving-prefix-checkpoints-and-host-idle.md) | Serving capacity / host wall time | Serving investigation + prefix-cache checkpoint wiring for `ShortConvolution` pools | Medium |
| 6 | [06 — Post-Stack 4x B200 Profile & Next Optimization Targets](./06-post-stack-b200-profile-and-next-targets.md) | `7.3%–15%` remaining exposed GPU time | Post-stack trace breakdown + future targets (router, `AttnResFwdKernel`, `sconv`, `gate_sink`) | Low-Medium |

---

## Suggested Execution Order

1. **Start with `#1 Part A` (`routed_quant.cuh`) or `#3` (`gate_sink.cuh`):** Both are self-contained CUDA JIT kernel improvements, bitwise identical to `main`, and can be microbenchmarked on a single `B200` before `4x B200` E2E validation.
2. **Next: `#2` (`routed_partial.cuh` + FP32 one-shot all-reduce to BF16):** High E2E payoff (`~11.5%` GPU share across `48` layers), clean parity contract, no CuTeDSL compiler complexity.
3. **Next: `#1 Part B` (`routed_swap_matmul` fused scale + BF16 epilogue):** Halves SMEM, TMA store, and HBM traffic on both `w13` and `w2`, and simplifies `#1 Part A` and `#2` further.
4. **In parallel: Zero-code B200 flag A/Bs from `#3` and `#5`:** Test `SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1`, `SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE=0`, `--hybrid-cache-checkpoints-level`, and clean `nsys` host-idle capture.
5. **Follow-up: `#4` (fused CUDA routing) and `#1 Part C` (SwiGLU inside `w13` epilogue).**

---

## Related Upstream PRs (Avoid Duplicating)

### Existing Foundations Already Merged on `main`

- https://github.com/sgl-project/sglang/pull/50525 — Inkling2 routed MoE, NVFP4 quantization, and CuTe grouped GEMM foundation.
- https://github.com/sgl-project/sglang/pull/51888 — Small routed NVFP4 GEMM tile (`token_tile = 32` for `max_expert_rows <= 32`).
- https://github.com/sgl-project/sglang/pull/52630 — Replaced `__fdiv_rn` with `rcp_nr_ftz` in `routed_quant.cuh`.

### Merged PRs From This Fork

- https://github.com/sgl-project/sglang/pull/57623 — Filter format-specific `extra_config` keys on draft `load_format` override (`merged 2026-12-23`).

### Open PRs From This Fork

- https://github.com/sgl-project/sglang/pull/57575 — Wire FA4 draft metadata glue graph for DSpark.
- https://github.com/sgl-project/sglang/pull/57576 — Enable disaggregated P/D serving for Inkling2 MTP.
- https://github.com/sgl-project/sglang/pull/57577 — Gate MegaMoE decode and verify dispatch on batch size.
- https://github.com/sgl-project/sglang/pull/57622 — Persist CuTeDSL kernels in `SGLANG_CUTE_AOT_CACHE_DIR` (`CI green 122/122`).
- https://github.com/sgl-project/sglang/pull/59242 — Per-precision MegaMoE token threshold (`MXFP8` vs `NVFP4`).
- https://github.com/sgl-project/sglang/pull/59243 — Enable 3-slice `qkvr` prefill on CUDA and torch BF16 backend.
- https://github.com/sgl-project/sglang/pull/60793 — Direct per-block lookup and `uint64` packing in multi-type conv scatter.
- https://github.com/sgl-project/sglang/pull/60974 — Fuse EP `routed_partial` with Lamport push all-reduce (Note 02).
- https://github.com/sgl-project/sglang/pull/60978 — Capability-based non-multicast and non-symm-mem collective fallbacks.
- https://github.com/sgl-project/sglang/pull/60981 — Optimize routed NVFP4 and MXFP8 quantize kernels (Note 01 Part A).
- https://github.com/sgl-project/sglang/pull/60986 — Per-request targeted prefix checkpoint hints for hybrid cache (Note 05 Part A).
- https://github.com/sgl-project/sglang/pull/60995 — 2CTA cluster, 64-row tile, L2 hints, and fused scale+BF16 epilogue for grouped NVFP4 GEMM (Note 01 Part B).
- https://github.com/sgl-project/sglang/pull/61018 — SM100 CuTeDSL persistent grouped MXFP8 GEMM (Note 06 #1).

### Other Open Upstream PRs (Do Not Duplicate)

- https://github.com/sgl-project/sglang/pull/58371 — Register-shift `W=4` CUDA prefill `sconv` kernel and fused finalize epilogue.
- https://github.com/sgl-project/sglang/pull/58372 — Fuse RMSNorm epilogue into `AttnResFwdKernel` on CUDA.
- https://github.com/sgl-project/sglang/pull/58409 — Draft PR for `SGLANG_OPT_INKLING2_MEGA_MOE_MIN_BATCH_SIZE` and sub-threshold routed decode graph.

---

## Shared Validation Standards

Every optimization PR from these notes should pass four gates before opening upstream:

1. **Numerics / parity:** Bitwise equality against `main` (or explicit KL-consistency verification via SGLang's KL test harness when reduction order intentionally changes).
2. **CUDA graph replay safety:** Capture at fixed shape, mutate runtime inputs (`offsets`, `src2dst`, `dst2src`, `counts`, active expert distribution) between replays, and verify both active and untouched slots.
3. **Alternating B200 microbenchmark:** Cold-L2 or CUDA-graph replay latency across `tokens = 1, 2, 4, 8, 16, 24, 32, 48, 56, 64, 128`, interleaved `base -> patched -> patched -> base` rounds.
4. **End-to-end `4x B200` serving verification:** Clean, unprofiled alternating A/B step-latency and serving replay (never mix profiler capture with scored latency measurements).
