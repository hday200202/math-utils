# Performance: where the inference engine can still get faster

Planned speedups for `llm` (`include/ai/`, `src/gpu/`), in the order worth doing them.
Measured on the laptop: Ryzen AI (Zen 5) with a Radeon 890M (gfx1150) iGPU, sharing
64 GB of LPDDR5X with a 32 GB GPU carve-out.

## Where things stand

| | Measured | Ceiling |
|---|---|---|
| CPU matrix-vector | 66–71 GB/s | ~120 GB/s theoretical, shared |
| GPU matrix-vector (`gemv*Wave`) | 73–75 GB/s | the same memory |
| Qwen4-35B-A3B decode | ~9 tok/s (q2, partly on CPU) | ~35 tok/s at q4 if bandwidth-bound |
| Vision tower, 1 MP image | ~20 s, CPU | a few seconds with a GPU GEMM |

The kernels are already near usable bandwidth. **Memory bandwidth is the hard limit, and
the CPU and GPU share it.** Running both at once does not add bandwidth. A perfect kernel
gains at most ~1.3×.

The gap between ~9 and ~35 tok/s is overhead, not bandwidth. Each Qwen4 token reads about
2 GB of weights (3B active parameters plus attention), which at 70 GB/s is ~30 ms. Most of
the remaining time goes into driving the GPU one small matmul at a time.

The estimates below are not measured. Step 0 is to measure.

## 0. Profile first

Run once with `--profile` on the real model, GPU on, at q4, and record the per-stage
prompt and decode times. Every figure below should be checked against that table.

## 1. HIP resident decode (biggest decode win)

**Problem.** On HIP, every `apply()` copies its activations to the GPU, launches one
kernel, and copies the result back (`dispatch` in `src/gpu/Kernels.hip`). A MoE layer is
dozens of matmuls: the router, 8 experts × 3 matrices, the shared expert, attention. So
each token makes hundreds of round trips, and each one waits on the CPU.

**Fix.** Keep the activations on the GPU for the whole forward pass and bring back only
the logits. The Metal backend already does this for dense models (`residentDecode`,
`aigpu_dense_*`); HIP answers `aigpu_dense_supported() == 0`. For Qwen4 a resident path
also needs:
- the per-layer kernels: RMSNorm, RoPE including M-RoPE, attention over the KV cache, the
  Gated DeltaNet recurrence, gated residuals and SwiGLU
- the MoE router's top-k picked on the device, so expert choice doesn't need a trip to
  the host

**Expected.** About 2–3× on decode, if launch and copy overhead is the main cost.

**Then.** HIP graphs: record one token's launches once and replay them as a single graph,
which removes most of the per-launch cost that remains.

## 2. A real GPU matrix multiply (prompts and images)

**Problem.** The GPU matmul is a per-row GEMV. For a prompt of N tokens, or an image of N
patches, it re-reads every weight N times, which is why the vision tower runs on the CPU.

**Fix.** A tiled GEMM using gfx1150's WMMA matrix instructions (bf16/fp16 inputs, fp32
accumulate), used whenever there are more than a few rows. It needs versions that read
the q8/q4 block formats directly, without first expanding them in memory. Then move
`VisionTower::encode` onto it (`apply()` already routes by `Weight::onDevice()`), with
attention as two GEMMs per head, as the CPU path already does.

**Expected.** Prompt processing and the vision tower likely 10× or more faster than the
CPU path. A 1 MP image would encode in a few seconds instead of ~20 s.

## 3. Speculative decoding with Qwen4's MTP head

**What.** Qwen4 ships a multi-token-prediction (MTP) head of about 2B parameters (`mtp.*`
in the checkpoint), which `qwen4MoeSpec` currently skips. It drafts the next token or two
cheaply, and the main model verifies them in a single forward pass. Accepted drafts cost
almost nothing; a rejected draft costs one wasted draft.

**Expected.** Typically 1.5–2× tokens per second, with exactly the same output.

**Needs.**
- a multi-token verify pass, which the batched forward already mostly is
- rolling the KV cache, the linear-attention state and the n-gram window back when a
  draft is rejected

## 4. CPU-side improvements

- **AVX-512 BF16 (`vdpbf16ps`) on Zen 5.** BF16 weights are currently widened to float
  before the multiply (`kernels::matmulTiled` with a widening decode). Using the native
  BF16 dot product roughly doubles those matmuls, which helps the vision tower and
  unquantized models most.
- **Flash-style vision attention.** `VisionTower::attendAll` writes full score rows per
  chunk. A tiled online softmax keeps blocks in cache, which matters for large images.
- **Fold the duplicated temporal frame in the patch embedding.** A still image is two
  identical frames, so summing the two halves of the Conv3d weight once halves the patch
  embed. It's small, and it differs from the reference in the last bits.

## Not worth chasing

- **Faster GEMV kernels:** already at ~60% of theoretical bandwidth; ~1.3× at the very
  most.
- **Running CPU and GPU together on decode:** they read the same memory, so splitting
  work doesn't add bandwidth.
- **Bigger KV-cache tricks for Qwen4:** only 10 of its 40 layers keep a KV cache, about
  46 KB per token, so the cache isn't the bottleneck at normal context lengths.
