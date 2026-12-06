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

// gspike -- mixed-precision SPIKE solver using CUDA's native half type.
//
// Parallel public interface to the half-precision implementation in
// spike_half.cu / mixed_half.cu.  The float/double API in spike.h is unchanged.
#pragma once

#include "gspike/spike.h"

#include <cuda_fp16.h>
#include <memory>

namespace gspike {

#if GSPIKE_HAS_CUDA_HALF
    // Convenience name for the explicit solver<__half> specialization
    // implemented in spike_half.cu.
    using half_solver = solver<__half>;

    // Explicit one-shot specialization, mirroring spike_gbsv<float/double>.
    template<>
    int spike_gbsv<__half>(int n, int kl, int ku, int nrhs, const __half* A, int lda, __half* B, int ldb, const opts& o, stats* st);
#endif

    // ---------------------------------------------------------------------------
    // Double matrix factorized in CUDA __half.  Each solve starts with a half
    // solve and then performs four double-residual refinement iterations;
    // that is enough to bring a half-precision factorization back to roughly
    // double accuracy on well-conditioned diagonal-dominant bands.
    //
    // A is read only here as well, and must outlive the solver because the
    // double residual is formed against the original matrix on every solve.
    // ---------------------------------------------------------------------------
    class mixed_half_solver {
    public:
        mixed_half_solver(int n, int kl, int ku, const double* A, int lda, const opts& o = opts());
        ~mixed_half_solver();
        mixed_half_solver(const mixed_half_solver&) = delete;
        mixed_half_solver& operator=(const mixed_half_solver&) = delete;

        // B is (ldb x nrhs); overwritten with the solution.  Return value as
        // for solver<T>::solve().
        int solve(int nrhs, double* B, int ldb, stats* st = nullptr) const;

        [[nodiscard]] int n() const;
        [[nodiscard]] int kl() const;
        [[nodiscard]] int ku() const;
        [[nodiscard]] int parts() const;

        // Determinant and sign from the half factorization, returned as double.
        [[nodiscard]] double det() const;
        [[nodiscard]] int det_sign() const;

    private:
        struct impl;
        std::unique_ptr<impl> p_;
    };

} // namespace gspike
