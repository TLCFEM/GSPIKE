/*******************************************************************************
 * Copyright (C) 2026 Theodore Chang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 ******************************************************************************/

// Tensor-core blocked triangular-solve updates.
//
// These replace the register micro-tile in band_solve_{fwd,bwd}_update when
// the device supports the relevant MMA.  The panel solves (fwd/bwd_panel) stay
// scalar: they are the sequential, accuracy-critical part, and the update is
// the dense R x B * B x C product that tensor cores fit.
//
// B must be a multiple of 8 (TF32) or 16 (FP16); C and R are multiples of 16.
#pragma once

#include "kernels.cuh"

#include <cuda_fp16.h>
#include <mma.h>

namespace gspike::dk {

    namespace wm = nvcuda::wmma;

    // Forward: Y(i0:i0+R, :) -= L(i0:i0+R, j0:j0+B) * Y(j0:j0+B, :).
    // Eight warps cover the 64x64 tile; each owns a 16x32 strip (two 16x16
    // accumulators).  The shared input tile is aliased with the output tile,
    // so the store is coalesced after a barrier.
    template<int B, int C, int R>
    __global__ void band_solve_fwd_update_tc32(const pdesc<float>* __restrict__ pd, int lda, int kl, int ku, int j0, float* __restrict__ rhs, int ldr, int ncols, int ncC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const pdesc<float> d = pd[blockIdx.z];
        const int n = d.size;
        if(j0 >= n) return;
        const int activeC = j0 + B > n - max(kl, ku);
        const int off = kl + ku;
        const int c0 = blockIdx.x * C;
        const int i0 = j0 + B + blockIdx.y * R;
        const int imax = min(n - 1, j0 + B - 1 + kl);
        if(i0 > imax) return;

        union Shared {
            struct {
                float sl[R][B];
                float sy[C][B];
            } in;
            float out[C][R]; // transposed for a coalesced, conflict-free store
        };
        __shared__ __align__(32) Shared sh;

        for(int e = threadIdx.x; e < R * B; e += blockDim.x) {
            const int rr = e / B, b = e % B, i = i0 + rr, j = j0 + b;
            sh.in.sl[rr][b] = (i <= imax && i - j > 0 && i - j <= kl) ? d.ab[(long long)j * lda + off + i - j] : 0.0f;
        }
        for(int e = threadIdx.x; e < C * B; e += blockDim.x) {
            const int lc = e / B, b = e % B, col = c0 + lc;
            const bool inactive = (col < ncC && !activeC);
            sh.in.sy[lc][b] = (col < ncols && j0 + b < n && !inactive) ? rhs[d.row0 + j0 + b + (long long)col * ldr] : 0.0f;
        }
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int wr = warp >> 1, wc = warp & 1; // 4 row groups x 2 column groups
        const int row0 = 16 * wr, col0 = 32 * wc;
        const bool warp_inactive = !activeC && (c0 + col0 + 31 < ncC);

        wm::fragment<wm::accumulator, 16, 16, 8, float> acc0, acc1;
        if(!warp_inactive) {
            wm::fragment<wm::matrix_a, 16, 16, 8, wm::precision::tf32, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 8, wm::precision::tf32, wm::col_major> b;
            wm::fill_fragment(acc0, 0.0f);
            wm::fill_fragment(acc1, 0.0f);
            for(int kk = 0; kk < B; kk += 8) {
                wm::load_matrix_sync(a, &sh.in.sl[row0][kk], B);
                for(int i = 0; i < a.num_elements; ++i) a.x[i] = wm::__float_to_tf32(a.x[i]);
                wm::load_matrix_sync(b, &sh.in.sy[col0][kk], B);
                for(int i = 0; i < b.num_elements; ++i) b.x[i] = wm::__float_to_tf32(b.x[i]);
                wm::mma_sync(acc0, a, b, acc0);
                wm::load_matrix_sync(b, &sh.in.sy[col0 + 16][kk], B);
                for(int i = 0; i < b.num_elements; ++i) b.x[i] = wm::__float_to_tf32(b.x[i]);
                wm::mma_sync(acc1, a, b, acc1);
            }
        }
        __syncthreads(); // input reads complete before aliasing with out

        if(!warp_inactive) {
            wm::store_matrix_sync(&sh.out[col0][row0], acc0, R, wm::mem_col_major);
            wm::store_matrix_sync(&sh.out[col0 + 16][row0], acc1, R, wm::mem_col_major);
        }
        __syncthreads();

        for(int e = threadIdx.x; e < C * R; e += blockDim.x) {
            const int col = e / R, row = e % R;
            const int i = i0 + row, cc = c0 + col;
            if(i <= imax && cc < ncols && !(cc < ncC && !activeC))
                rhs[d.row0 + i + (long long)cc * ldr] -= sh.out[col][row];
        }
#endif
    }

    // Backward: X(k0:k0+R, :) -= U(k0:k0+R, i0:i0+B) * X(i0:i0+B, :).
    template<int B, int C, int R>
    __global__ void band_solve_bwd_update_tc32(const pdesc<float>* __restrict__ pd, int lda, int kl, int ku, int i0, float* __restrict__ rhs, int ldr, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const pdesc<float> d = pd[blockIdx.z];
        if(i0 <= 0) return;
        const int off = kl + ku;
        const int c0 = blockIdx.x * C;
        const int k1 = i0 - 1 - blockIdx.y * R;
        if(k1 < 0) return;
        const int k0 = k1 - R + 1;

        union Shared {
            struct {
                float su[R][B];
                float sx[C][B];
            } in;
            float out[C][R];
        };
        __shared__ __align__(32) Shared sh;

        for(int e = threadIdx.x; e < R * B; e += blockDim.x) {
            const int rr = e / B, b = e % B, k = k0 + rr, j = i0 + b;
            sh.in.su[rr][b] = (k >= 0 && j < d.size && j - k <= kl + ku) ? d.ab[(long long)j * lda + off + k - j] : 0.0f;
        }
        for(int e = threadIdx.x; e < C * B; e += blockDim.x) {
            const int lc = e / B, b = e % B, col = c0 + lc;
            sh.in.sx[lc][b] = (col < ncols && i0 + b < d.size) ? rhs[d.row0 + i0 + b + (long long)col * ldr] : 0.0f;
        }
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int wr = warp >> 1, wc = warp & 1;
        const int row0 = 16 * wr, col0 = 32 * wc;

        wm::fragment<wm::accumulator, 16, 16, 8, float> acc0, acc1;
        {
            wm::fragment<wm::matrix_a, 16, 16, 8, wm::precision::tf32, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 8, wm::precision::tf32, wm::col_major> b;
            wm::fill_fragment(acc0, 0.0f);
            wm::fill_fragment(acc1, 0.0f);
            for(int kk = 0; kk < B; kk += 8) {
                wm::load_matrix_sync(a, &sh.in.su[row0][kk], B);
                for(int i = 0; i < a.num_elements; ++i) a.x[i] = wm::__float_to_tf32(a.x[i]);
                wm::load_matrix_sync(b, &sh.in.sx[col0][kk], B);
                for(int i = 0; i < b.num_elements; ++i) b.x[i] = wm::__float_to_tf32(b.x[i]);
                wm::mma_sync(acc0, a, b, acc0);
                wm::load_matrix_sync(b, &sh.in.sx[col0 + 16][kk], B);
                for(int i = 0; i < b.num_elements; ++i) b.x[i] = wm::__float_to_tf32(b.x[i]);
                wm::mma_sync(acc1, a, b, acc1);
            }
        }
        __syncthreads();

        wm::store_matrix_sync(&sh.out[col0][row0], acc0, R, wm::mem_col_major);
        wm::store_matrix_sync(&sh.out[col0 + 16][row0], acc1, R, wm::mem_col_major);
        __syncthreads();

        for(int e = threadIdx.x; e < C * R; e += blockDim.x) {
            const int col = e / R, row = e % R;
            const int k = k0 + row, cc = c0 + col;
            if(k >= 0 && k < d.size && cc < ncols)
                rhs[d.row0 + k + (long long)cc * ldr] -= sh.out[col][row];
        }
#endif
    }

    // FP16 variants for __half: 16x16x16 tiles with FP32 accumulation.
    template<int B, int C, int R>
    __global__ void band_solve_fwd_update_tc16(const pdesc<__half>* __restrict__ pd, int lda, int kl, int ku, int j0, __half* __restrict__ rhs, int ldr, int ncols, int ncC) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const pdesc<__half> d = pd[blockIdx.z];
        const int n = d.size;
        if(j0 >= n) return;
        const int activeC = j0 + B > n - max(kl, ku);
        const int off = kl + ku;
        const int c0 = blockIdx.x * C;
        const int i0 = j0 + B + blockIdx.y * R;
        const int imax = min(n - 1, j0 + B - 1 + kl);
        if(i0 > imax) return;

        union Shared {
            struct {
                __half sl[R][B];
                __half sy[C][B];
            } in;
            float out[C][R];
        };
        __shared__ __align__(32) Shared sh;

        for(int e = threadIdx.x; e < R * B; e += blockDim.x) {
            const int rr = e / B, b = e % B, i = i0 + rr, j = j0 + b;
            sh.in.sl[rr][b] = (i <= imax && i - j > 0 && i - j <= kl) ? d.ab[(long long)j * lda + off + i - j] : __float2half(0.0f);
        }
        for(int e = threadIdx.x; e < C * B; e += blockDim.x) {
            const int lc = e / B, b = e % B, col = c0 + lc;
            const bool inactive = (col < ncC && !activeC);
            sh.in.sy[lc][b] = (col < ncols && j0 + b < n && !inactive) ? rhs[d.row0 + j0 + b + (long long)col * ldr] : __float2half(0.0f);
        }
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int wr = warp >> 1, wc = warp & 1;
        const int row0 = 16 * wr, col0 = 32 * wc;
        const bool warp_inactive = !activeC && (c0 + col0 + 31 < ncC);

        wm::fragment<wm::accumulator, 16, 16, 16, float> acc0, acc1;
        if(!warp_inactive) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
            wm::fill_fragment(acc0, 0.0f);
            wm::fill_fragment(acc1, 0.0f);
            for(int kk = 0; kk < B; kk += 16) {
                wm::load_matrix_sync(a, &sh.in.sl[row0][kk], B);
                wm::load_matrix_sync(b, &sh.in.sy[col0][kk], B);
                wm::mma_sync(acc0, a, b, acc0);
                wm::load_matrix_sync(b, &sh.in.sy[col0 + 16][kk], B);
                wm::mma_sync(acc1, a, b, acc1);
            }
        }
        __syncthreads();

        if(!warp_inactive) {
            wm::store_matrix_sync(&sh.out[col0][row0], acc0, R, wm::mem_col_major);
            wm::store_matrix_sync(&sh.out[col0 + 16][row0], acc1, R, wm::mem_col_major);
        }
        __syncthreads();

        for(int e = threadIdx.x; e < C * R; e += blockDim.x) {
            const int col = e / R, row = e % R;
            const int i = i0 + row, cc = c0 + col;
            if(i <= imax && cc < ncols && !(cc < ncC && !activeC)) {
                const long long at = d.row0 + i + (long long)cc * ldr;
                rhs[at] = __float2half(__half2float(rhs[at]) - sh.out[col][row]);
            }
        }
#endif
    }

    template<int B, int C, int R>
    __global__ void band_solve_bwd_update_tc16(const pdesc<__half>* __restrict__ pd, int lda, int kl, int ku, int i0, __half* __restrict__ rhs, int ldr, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const pdesc<__half> d = pd[blockIdx.z];
        if(i0 <= 0) return;
        const int off = kl + ku;
        const int c0 = blockIdx.x * C;
        const int k1 = i0 - 1 - blockIdx.y * R;
        if(k1 < 0) return;
        const int k0 = k1 - R + 1;

        union Shared {
            struct {
                __half su[R][B];
                __half sx[C][B];
            } in;
            float out[C][R];
        };
        __shared__ __align__(32) Shared sh;

        for(int e = threadIdx.x; e < R * B; e += blockDim.x) {
            const int rr = e / B, b = e % B, k = k0 + rr, j = i0 + b;
            sh.in.su[rr][b] = (k >= 0 && j < d.size && j - k <= kl + ku) ? d.ab[(long long)j * lda + off + k - j] : __float2half(0.0f);
        }
        for(int e = threadIdx.x; e < C * B; e += blockDim.x) {
            const int lc = e / B, b = e % B, col = c0 + lc;
            sh.in.sx[lc][b] = (col < ncols && i0 + b < d.size) ? rhs[d.row0 + i0 + b + (long long)col * ldr] : __float2half(0.0f);
        }
        __syncthreads();

        const int warp = threadIdx.x >> 5;
        const int wr = warp >> 1, wc = warp & 1;
        const int row0 = 16 * wr, col0 = 32 * wc;

        wm::fragment<wm::accumulator, 16, 16, 16, float> acc0, acc1;
        {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
            wm::fill_fragment(acc0, 0.0f);
            wm::fill_fragment(acc1, 0.0f);
            for(int kk = 0; kk < B; kk += 16) {
                wm::load_matrix_sync(a, &sh.in.su[row0][kk], B);
                wm::load_matrix_sync(b, &sh.in.sx[col0][kk], B);
                wm::mma_sync(acc0, a, b, acc0);
                wm::load_matrix_sync(b, &sh.in.sx[col0 + 16][kk], B);
                wm::mma_sync(acc1, a, b, acc1);
            }
        }
        __syncthreads();

        wm::store_matrix_sync(&sh.out[col0][row0], acc0, R, wm::mem_col_major);
        wm::store_matrix_sync(&sh.out[col0 + 16][row0], acc1, R, wm::mem_col_major);
        __syncthreads();

        for(int e = threadIdx.x; e < C * R; e += blockDim.x) {
            const int col = e / R, row = e % R;
            const int k = k0 + row, cc = c0 + col;
            if(k >= 0 && k < d.size && cc < ncols) {
                const long long at = d.row0 + k + (long long)cc * ldr;
                rhs[at] = __float2half(__half2float(rhs[at]) - sh.out[col][row]);
            }
        }
#endif
    }

} // namespace gspike::dk
