# 05 — Hybrid Prefix-Cache Checkpoints & B200 Host-Idle Triage

[Back to Index](./README.md)

Unlike Notes `01–04` (GPU kernel speedups), this note targets **system-level serving bottlenecks** that limit throughput and latency on long-prompt / multi-turn workloads with `Inkling-2`:

1. **Prefix-cache hit rate** for `Inkling-2`'s `6` short-convolution (`ShortConvolution` / Mamba extra-buffer) state pools.
2. **Host / CPU scheduling idle gaps** between CUDA graph replays on `4x B200`.
3. **Disaggregated Prefill / Decode (P/D) serving** rollout tracking.

- **Base commit audited:** `0103c5ed1a` (`sgl-project/sglang` `main`).

---

## Opportunity A — Chunk-Boundary Prefix Checkpoints for `ShortConvolution` Pools

### Problem Statement

`Inkling-2` is a hybrid attention + short-convolution model (`6` dense BF16 `ShortConvolution` state pools across `48` layers, managed via SGLang's Mamba/linear-attention state pool and `mamba_track_mask` / `mamba_track_indices`).

- With default checkpoint placement, recurrent/convolution state checkpoints are saved only at **prior request completion boundaries** (aligned to page/radix boundaries), not at intermediate chunked-prefill chunk boundaries.
- Consequently, when a new request shares a long common prefix (e.g., system prompt + tool definitions) whose length does **not** match a previous request's exact prompt end, the KV prefix exists in the radix tree, but the nearest valid `ShortConvolution` state checkpoint is at `0` (or much earlier) — forcing full prefill recomputation of the shared prefix!
- Unlike heavy GDN/Mamba2 SSM states (`[H, D, D]` per layer), `Inkling-2`'s short-convolution state is **tiny** (`km1 = 3` BF16 elements per channel across `6` pools: `[256, 256, 256, 256, 4608, 4608]`, i.e., `3 * 10240 * 2 = 61 KB` per layer, `~2.9 MB` across all `48` layers — orders of magnitude smaller than KV cache!).

### Code Audit Starting Points on `0103c5ed1a`

1. `python/sglang/srt/mem_cache/unified_cache/components/mamba.py:105`:
   - Inspect how `self.checkpoints_level = get_exec().mamba.hybrid_cache_checkpoints_level` (`--hybrid-cache-checkpoints-level`) controls checkpoint insertion during chunked prefill and radix tree insertion.
2. `python/sglang/srt/models/inkling_common/inkling2_sconv.py` (`lines 114, 144`) and `python/sglang/srt/models/inkling_common/inkling2_attn.py` (`line 497`):
   - Verify whether `forward_batch.mamba_track_mask` and `mamba_track_indices` are populated and honored during **chunked prefill** (not just final prefill chunk / decode / verify!) for all `6` conv pools (`q/k/v` attention convs + `mlp` / `attn` `sconv`).
3. `python/sglang/srt/layers/attention/linear/inkling_sconv_backend.py` and `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`:
   - Check whether intermediate chunk-end `mamba_track_mask` entries trigger state copies cleanly without breaking prefill CUDA graphs (`prefill_cuda_graph_runner.py:1982, 2424`) or `DSPARK` verify tracking (`fused_conv_window_scatter_multi`).
4. **Even stronger Inkling-2-specific opportunity (stateless conv reconstruction!):**
   - Wait — unlike an infinite-horizon recurrent SSM (Mamba2 / GDN / KDA), a `ShortConvolution` with kernel width `W = 4` (`km1 = 3`) **depends ONLY on the immediately preceding `3` tokens**!
   - That means checkpoint memory cost per extra checkpoint is tiny (`~2.9 MB` per checkpoint slot across all `48` layers on `TP4`), AND storing checkpoints at chunked-prefill boundaries (or periodic stride boundaries like every `2048` / `4096` tokens) has negligible GPU memory overhead while dramatically increasing effective prefix-cache hit rate on multi-turn and shared-system-prompt traffic.

### Validation Plan

1. Verify `--hybrid-cache-checkpoints-level` behavior on `Inkling-2-Small` (`4x B200`) with a deterministic multi-prefix test:
   - Request 1: `[Shared Prefix (8192 tok)] + [Suffix A (2048 tok)]`
   - Request 2: `[Shared Prefix (8192 tok)] + [Suffix B (1024 tok)]`
   - Confirm whether Request 2 gets a `~8192`-token cache hit (and exact greedy/logprob match vs uncached prefill!) under each `--hybrid-cache-checkpoints-level` setting.
2. Check memory-pool sizing (`--mamba-full-memory-ratio` / `--max-mamba-cache-size`) so extra checkpoints never clamp max concurrency.
3. If `Inkling-2` does not yet wire chunk-boundary `mamba_track_mask` copies cleanly, implement and unit-test the wiring, then validate cache-hit rate and TTFT on a realistic shared-prefix replay workload.

---

## Opportunity B — Profile & Eliminate Host / CPU Idle Gaps on `4x B200`

### Problem Statement

In multi-GPU `B200` serving traces with `DSPARK` speculative decoding, GPU execution can still show substantial **host-side idle gaps** (`~25%–35%` of step wall time) between CUDA graph launches when request arrival rate increases.

### Key Investigation Rules

- **Never mix profiling with scored throughput/latency runs:** Torch profiler / synchronous trace dumps can stall the overlap scheduler and distort step timing. Always run a dedicated profiling pass and a separate clean benchmark pass.
- **Capture `nsys` (`cuda,nvtx,osrt`) over steady-state verify + chunked-prefill steps** (warm up fully, then capture `20–50` steps without restarting or flushing Torch profiler mid-capture).

### Likely Host-Overhead Suspects to Audit in `nsys`

1. **Per-step `DSPARK` / verify metadata prep on CPU** (`python/sglang/srt/speculative/` + `inkling_sconv_backend.py` + FA4 metadata prep — note PR https://github.com/sgl-project/sglang/pull/57575 already moves FA4 draft metadata glue into CUDA graph; check what remains on CPU!).
2. **Hidden `.item()` / `.nonzero()` / `.tolist()` D2H syncs** in hybrid linear attention or `Inkling-2` forward batch preparation (for example, check `hybrid_linear_attn_backend.py:364` `forward_batch.mamba_track_mask.any()` and `mamba_track_mask.nonzero()`!).
   - **Notable find already visible in code audit:** `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:363-364` calls `bool(forward_batch.mamba_track_mask is not None and forward_batch.mamba_track_mask.any())` — if `mamba_track_mask` is on CUDA, `.any()` followed by `bool(...)` forces a **synchronous D2H stall** on every single step! Audit whether `inkling_sconv_backend` hits that branch during decode/verify!
3. **Overlap scheduler gaps:** Check whether `forward_batch` prep for step `t + 1` overlaps fully with GPU execution of step `t`, especially on mixed chunked-prefill + verify transitions.
4. **Python overhead per layer inside eager prefill** (chunked prefill at `chunk = 8192` when prefill CUDA graphs are inactive).

---

## Opportunity C — Disaggregated Prefill / Decode (P/D) Serving Rollout

- **Prerequisite PR:** https://github.com/sgl-project/sglang/pull/57576 (`[Feat] speculative: Enable disaggregated P/D serving for Inkling2 MTP`).
- **Why it is a major serving lever:**
  - Separating long-prompt prefill replicas (chunked-prefill / prefill-optimized) from decode/verify replicas eliminates prefill-induced ITL/TPOT spikes and allows decode replicas to sustain higher steady-state verify batch sizes (`bs = 4..8+`), where GPU utilization and MegaMoE/routed-MoE efficiency are much higher.
- **Follow-up items once https://github.com/sgl-project/sglang/pull/57576 merges:**
  - Verify `P4 / D4` (`8x B200` / `8x B300`) stability, KV + draft hidden-state transfer latency, and retraction behavior under memory pressure (`decode_retraction_strategy`).
  - Re-profile decode replicas in pure-decode P/D mode (higher steady-state `bs` may shift the verify knee closer to `64` tokens, changing the relative importance of routed NVFP4 vs MegaMoE optimizations).
