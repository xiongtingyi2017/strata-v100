#include "glimmer_tp.hpp"

#include <cstdio>

namespace strata::glimmer::tp {
namespace {

// Fold dst[i] += src[i] over n floats (float4-vectorized where aligned).
__global__ void k_tp_fold_add(float* __restrict__ dst, const float* __restrict__ src, long n) {
    const long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 a = *reinterpret_cast<const float4*>(dst + i);
        const float4 b = *reinterpret_cast<const float4*>(src + i);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        *reinterpret_cast<float4*>(dst + i) = a;
    } else {
        for (long j = i; j < n && j < i + 4; ++j) dst[j] += src[j];
    }
}

inline bool fold(float* dst, const float* src, long n, cudaStream_t s) {
    const long threads = 256;
    const long blocks = (n / 4 + threads - 1) / threads;
    if (blocks <= 0) return true;
    k_tp_fold_add<<<(unsigned)blocks, (int)threads, 0, s>>>(dst, src, n);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool two_sided_all_reduce(int dev0, int dev1, cudaStream_t s0, cudaStream_t s1,
                          const float* part0, const float* part1,
                          float* out0, float* out1, long n,
                          cudaEvent_t& ev_pull, cudaEvent_t& ev_done) {
    if (n <= 0) return true;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    // GPU0 pulls part1 into out0, then folds part0 in. GPU1 pulls part0 into out1, then folds
    // part1 in. The ev_pull on s0 orders GPU1's pull of part0 after GPU0 has finished reading it
    // (out0 may alias part0, so GPU1 must not pull part0 until GPU0's fold of out0 is queued past
    // the pull point); ev_done lets the caller join.
    if (cudaSetDevice(dev0) != cudaSuccess) return false;
    if (cudaMemcpyPeerAsync(out0, dev0, part1, dev1, bytes, s0) != cudaSuccess) return false;
    if (cudaEventRecord(ev_pull, s0) != cudaSuccess) return false;
    if (!fold(out0, part0, n, s0)) return false;

    if (cudaSetDevice(dev1) != cudaSuccess) return false;
    if (cudaStreamWaitEvent(s1, ev_pull, 0) != cudaSuccess) return false;
    if (cudaMemcpyPeerAsync(out1, dev1, part0, dev0, bytes, s1) != cudaSuccess) return false;
    if (!fold(out1, part1, n, s1)) return false;
    if (cudaEventRecord(ev_done, s1) != cudaSuccess) return false;
    return true;
}

}  // namespace strata::glimmer::tp