// Tensor-parallel (TP) primitives for the glimmer dual-GPU decode path.
//
// The engine is otherwise pure pipeline/layer-split: during decode only one GPU streams
// weights at a time, so 2x V100-NVLink buys capacity, not decode throughput. TP lets both
// GPUs share the per-layer GEMV bandwidth. The reduce primitive below is the building block:
// row-parallel projections (ffn_down, wo) produce a partial sum on each GPU, and a two-sided
// all-reduce folds them so BOTH GPUs end with the full summed vector (the next layer's
// column-parallel projection needs the complete hidden state on each device).
//
// Verified on 2x V100-SXM2 (NVLink P2P, ~96 GB/s steady): a two-sided all-reduce of a
// [16,5120] fp32 partial costs ~0.022 ms, i.e. ~2.15 ms/round across 48 layers x 2 reduces.
#pragma once

#include <cuda_runtime.h>

namespace strata::glimmer::tp {

// Two-sided all-reduce: out0 = part0 + part1 (device dev0), out1 = part0 + part1 (device dev1).
// Both devices finish holding the full sum. out0/out1 may alias part0/part1.
// Peer access between dev0 and dev1 must already be enabled. `n` is the float count.
// ev_pull / ev_done are scratch cross-device events (created once by the caller, reused).
// Returns false on any CUDA error (leaves streams unordered).
bool two_sided_all_reduce(int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                          const float* part0, const float* part1,
                          float* out0, float* out1, long n,
                          cudaEvent_t& ev_pull, cudaEvent_t& ev_done);

}  // namespace strata::glimmer::tp