#pragma once
// engine/src/glimmer/glimmer_tiles70.hpp - low-bit GGUF weights in 16-row tiles for Volta (sm_70)
//
// Ported from merbanan/project-maya (feat/glimmer-volta, MIT License)
// via cobra91/Strata-DualGPU#100.
// Credit: @merbanan (Benjamin Larsson), @cobra91.
//
// The formats of mixed low-bit files (IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, IQ3_XXS, IQ3_S, Q3_K, IQ4_XS, Q8_0, Q2_0;
// Q2_0 expands ~3.78x into kQ8 tiles but is packed by default, disable with GLIMMER_TILES70_Q20=0), repacked at load
// without loss. A tile holds one 256-element superblock of 16 consecutive rows as 256-byte lines, 16 bytes
// a row: one or two header lines (scales, high index bits), then the payload of elements 0..127 and of 128..255.
// Signs, bit planes and pairs are ordered so that a shift and a mask give two weights as f16 subnormals.
// (Q4_K: glimmer_v70.hpp.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::tiles70 {

constexpr int kDefaultTargetBlocks = 160;
constexpr int kDefaultWarps = 8;

enum Kind : int { kNone = 0, kIQ3S, kIQ3XXS, kIQ2S, kIQ2XS, kIQ2XXS, kQ3K, kQ2K, kIQ4XS, kIQ1, kQ8, kKindCount };

// True only when device `dev` is sm_70 AND the loaded CUDA module contains compiled sm_70 device code.
bool has_sm70_device_code(int dev);

// Pre-initialize and ref-count lookup tables on device `dev` before CUDA graph capture.
// Safe no-op on non-Volta devices or builds without compiled sm_70 device code.
void init_device_tables(int dev);

// Decrement ref-count and free lookup tables on device `dev` once no engine uses them.
void release_device_tables(int dev);

// The tile format of a GGUF type, kNone when it has none, the shape does not fit (n_in % 256, n_out % 16),
// the expansion exceeds the safety cap, or the GPU is not sm_70 with compiled sm_70 device code.
Kind kind_of(int dev, int ggml_type, int n_in, int n_out, bool enabled = true);
size_t packed_bytes(Kind k, int n_in, int n_out);

// Number of 256-byte lines per row of one 16x256 tile (format-dependent). A row-tile spans
// (n_in / 256) * line_count(k) * 256 contiguous bytes, so row shards of a packed matrix are
// contiguous byte ranges starting at (row0 / 16) * (n_in / 256) * line_count(k) * 256.
int line_count(Kind k);

// Host-side repack of the superblock column range [sb0, sb0 + n_sb) of a packed matrix
// (n_in columns, n_out rows) into a new contiguous packed buffer with n_sb * 256 columns.
// Pure data movement, bit-exact. Required for row-parallel (input-dim) FFN shards, which are
// not contiguous in the tile-major packed layout.
bool shrink_cols(Kind k, const void* src, void* dst, int n_in, int n_out, int sb0, int n_sb);

// Host-side repack. False (dst undefined) when a scale is outside the f16 range of the kernels.
bool pack(Kind k, int ggml_type, const uint8_t* src, uint8_t* dst, int n_in, int n_out);

// y_i[c * n_i + row] = W_i x_c for 1..4 matrices of one kind that share x (v70::to_f16_perm order, [T][n_in]), T = 1..16.
void block(Kind k, int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
           cudaStream_t s, int target_blocks = kDefaultTargetBlocks, int warps = kDefaultWarps, int dev = -1);

// Fused single-launch GEMM for two matrices of (possibly different) tiles70 kinds sharing x:
// blockIdx.x < b_split computes matrix a's 16-row tiles, the rest compute matrix b's. Inside a block
// all warps run one Kind's body (zero warp divergence); merging tiles doubles the CTA count so target
// splits usually drops to 1 (no memset / atomicAdd, same full-K accumulation order -> bit-exact).
void block_hetero2(Kind ka, const void* wa, float* ya, int na,
                   Kind kb, const void* wb, float* yb, int nb,
                   const __half* x, int n_in, int T, cudaStream_t s,
                   int target_blocks = kDefaultTargetBlocks, int warps = kDefaultWarps, int dev = -1);

// Row-major f16 [n_rows][n_in] of W[row0..row0+n_rows] * kDequantScale (prompt chunks, before cuBLAS GEMM).
// row0 and n_rows must be multiples of 16; n_rows <= 0 dequantizes all n_out rows.
constexpr float kDequantScale = 1.0f / 64.0f;
void dequant_f16(Kind k, const void* w, __half* dst, int n_in, int n_out, cudaStream_t s,
                 int row0 = 0, int n_rows = 0, int dev = -1);

}  // namespace strata::glimmer::tiles70
