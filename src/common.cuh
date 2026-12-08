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

// Shared host-side helpers for the CUDA implementation.

#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace gspike::detail {

    constexpr int kBlock = 256;

    inline void check(const cudaError_t e) {
        if(e != cudaSuccess) throw std::runtime_error(std::string("gspike: ") + cudaGetErrorString(e));
    }

    // Tensor cores for the blocked spike solve need TF32/FP16 MMA, i.e. Ampere
    // (cc 8.0) or newer.  fp64 deliberately stays on the scalar register tile,
    // so this is the single runtime gate for the tensor path.
    inline bool tensor_cores_available() {
        int dev = 0, major = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 8;
    }

    // Owning device allocation with a predictable lifetime.  Kernels still
    // take plain pointers through get().
    template<class T>
    class device_buffer {
    public:
        device_buffer() = default;
        ~device_buffer() { reset(); }
        device_buffer(const device_buffer&) = delete;
        device_buffer& operator=(const device_buffer&) = delete;
        device_buffer(device_buffer&&) = delete;
        device_buffer& operator=(device_buffer&&) = delete;

        void alloc(const size_t count) {
            reset();
            if(count == 0) return;
            check(cudaMalloc(&p_, count * sizeof(T)));
            count_ = count;
        }

        void reset() noexcept {
            if(p_) cudaFree(p_);
            p_ = nullptr;
            count_ = 0;
        }

        [[nodiscard]] T* get() const noexcept { return p_; }
        [[nodiscard]] size_t size() const noexcept { return count_; }
        explicit operator bool() const noexcept { return p_ != nullptr; }

    private:
        T* p_ = nullptr;
        size_t count_ = 0;
    };

} // namespace gspike::detail
