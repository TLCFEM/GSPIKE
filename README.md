<!--
Copyright (C) 2026 Theodore Chang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
-->

<div align="center">

# ⚡ GSPIKE

**GPU direct solver for banded linear systems.**

`A X = B` · banded `A` · LAPACK band storage · CUDA C++20

[![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white&style=for-the-badge)](https://developer.nvidia.com/cuda-zone)
[![C++](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white&style=for-the-badge)](https://isocpp.org/)
[![License](https://img.shields.io/badge/License-GPL--3.0-blue?style=for-the-badge)](LICENSE)
[![Dependencies](https://img.shields.io/badge/link%20deps-cudart%20only-success?style=for-the-badge)](#build)

</div>

---

> **Factor once · solve many · float factorization · double residual · near-double accuracy.**

## At a Glance

| | |
|---|---|
| **Problem** | $A X = B$, with $A$ an $n \times n$ banded matrix |
| **Bandwidths** | Lower `kl`, upper `ku`, `klu = max(kl, ku)` |
| **Storage** | LAPACK band layout, `lda >= kl + ku + 1`; `A` is read-only |
| **Right-hand sides** | `nrhs` columns, column-major; `B` is overwritten with `X` |
| **Scalars** | `float`, `double`, CUDA `__half` |
| **Mixed paths** | `float` factorization + `double` residual; `__half` factorization + four `double` refinements |
| **Parallelism** | One CUDA block per band panel; `p` independent diagonal partitions |
| **Tensor cores** | TF32 for `float`, FP16 for `__half`, compute capability ≥ 8.0 |
| **Build** | CMake ≥ 3.24, C++20, CUDA |
| **Link dependency** | CUDA runtime (`cudart`) |
| **License** | GPL-3.0 |

## Quick Start

```cpp
#include <gspike/spike.h>

// dA, dB are device pointers.
// A is read-only. B is overwritten with X.
gspike::opts  o;
gspike::stats st;

int info = gspike::spike_gbsv<double>(
    n, kl, ku, nrhs,
    dA, lda,
    dB, ldb,
    o, &st
);

// info == 0: success
```

Reuse one factorization across multiple right-hand sides:

```cpp
gspike::solver<double> s(n, kl, ku, dA, lda);
s.solve(nrhs, dB, ldb, &st); // repeat as needed
```

Double matrix, float factorization, double residual:

```cpp
gspike::mixed_solver s(n, kl, ku, dA, lda);
s.solve(nrhs, dB, ldb, &st);
```

Half-precision paths:

```cpp
#include <gspike/spike_half.h>

gspike::half_solver       h(n, kl, ku, dHalfA, lda); // __half factors
gspike::mixed_half_solver m(n, kl, ku, dA, lda);     // __half factors, double matrix
```

## Solver Catalog

| API | Factorization | Correction | Repeated solves |
|---|---|---|---|
| `spike_gbsv<T>` | Internal, once | — | — |
| `solver<T>` | Explicit, once | Optional full-spike matvec | Yes |
| `mixed_solver` | `float` | `double` residual + `float` solve | Yes |
| `solver<__half>` / `half_solver` | `__half` | Optional full-spike matvec | Yes |
| `mixed_half_solver` | `__half` | Four `double`-residual refinements | Yes |

Aliases: `float_solver` = `solver<float>`, `double_solver` = `solver<double>`, `half_solver` = `solver<__half>`.

## Precision Map

Measured relative residuals over the default benchmark sweep:

| Path | Factorization | Correction | Relative residual | Factor storage |
|---|---|---|---|---|
| `double` | `double` | — | `7.8e-16 … 2.1e-15` | `double` |
| `float` | `float` | — | `3.5e-07 … 9.6e-07` | `float` |
| `mixed` | `float` | One `double` residual + `float` solve | `1.4e-13 … 1.0e-12` | `float` |
| `float16` | `__half` | — | `2.7e-03 … 5.8e-03` | `__half` |
| `mixed16` | `__half` | Four `double` residuals | `9.0e-14 … 1.9e-12` | `__half` |

## Algorithm

```mermaid
flowchart LR
    A["Banded A<br/>+ RHS"] --> B["p diagonal partitions"]
    B --> C["Blocked band LU<br/>4-column panels<br/>partial pivoting"]
    C --> D["Block spikes<br/>2·klu columns"]
    D --> E["Interface system<br/>2·klu·(p−1) unknowns<br/>half-bandwidth 3·klu"]
    E --> F["Interface factorization<br/>+ interface solve"]
    F --> G["Back-substitute blocks<br/>+ full-spike correction"]
    G --> H["X"]
```

1. Split $A$ into `p` contiguous diagonal partitions.
2. Factor each partition with blocked band LU and partial pivoting. Factors use a private `2*kl + ku + 1` band buffer.
3. Solve each partition against its coupling columns: `Vp_i = A_ii⁻¹ C_i`, `Vm_i = A_ii⁻¹ B_i`.
4. Assemble the block-tridiagonal interface system, factor it, and solve it.
5. Back-substitute the interface unknowns and solve each partition.

The automatic partitioner selects `p` from block parallelism, interface-system cost, and a 320 MB cap on interface factors. `p == 1` is plain parallel band LU.

## Performance

Snapshot: NVIDIA L40 (cc 8.9, 142 SMs, 96 MB L2), CUDA 12.6.85, driver 560.35.03, Release build, `CMAKE_CUDA_ARCHITECTURES=native`, gfortran 13.3, LAPACK, OpenMP on 8 threads, MKL `mkl_rt` with the GNU threading layer.
Matrices are diagonally dominant random bands with `klu ≈ n/100`. Total time is factorization + solve.

| n | klu | nrhs | GSPIKE mixed | GSPIKE double | MKL double band | Fortran SPIKE-SMP | mixed vs MKL | double vs MKL |
|--:|----:|-----:|-------------:|--------------:|----------------:|------------------:|-------------:|--------------:|
| 10000 | 100 | 1 | 14.22 ms | 25.43 ms | 27.84 ms | 8.47 ms | **1.96×** | **1.09×** |
| 25000 | 250 | 1 | 63.21 ms | 107.73 ms | 118.70 ms | 69.88 ms | **1.88×** | **1.10×** |
| 50000 | 500 | 2 | 209.11 ms | 432.93 ms | 551.20 ms | 399.15 ms | **2.64×** | **1.27×** |
| 80000 | 800 | 1 | 570.32 ms | 1438.16 ms | 1520.06 ms | 1353.80 ms | **2.67×** | **1.06×** |

Measured factorization throughput:

| Path | n | klu | nrhs | Factorization | Solve | GFLOP/s | Retained memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| `double` | 80000 | 800 | 1 | 1361.11 ms | 78.17 ms | 617.66 | 1852 MB |
| `float` | 80000 | 800 | 1 | 486.14 ms | 38.48 ms | 1729.33 | 1416 MB |
| `mixed` | 80000 | 800 | 1 | 487.32 ms | 81.86 ms | 1725.16 | 1908 MB |

Large tested cases:

| Case | Size | Result |
|---|---|---|
| `double`, `n = 200000`, `klu = 2000`, 1 RHS | 6.4 GB band matrix | 11.42 s total, `3.51e-15` residual |
| `mixed`, same case | 6.4 GB band matrix | 8.31 s total, `2.49e-12` residual |
| `float`, `n = 1100000`, `klu = 1000`, 1 RHS | 2,201,100,000 matrix elements | 17.21 s factor, 0.64 s solve |

Full sweeps, per-phase timings, and reproduction commands: [`bench/README.md`](bench/README.md).

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Standalone CMake targets:

| Target | Contents |
|---|---|
| `gspike` / `gspike::gspike` | Library |
| `spike_tests` | Test suite |
| `spike_bench` | Benchmark CLI |
| `spike_duel` | Four-solver head-to-head (Fortran, LAPACK, OpenMP, MKL required) |

When `GSPIKE_BENCH=OFF`, the benchmark targets are skipped. When `gspike` is added as a subdirectory, only the library is built.

Public headers:

```text
include/gspike/spike.h        float, double, mixed float/double
include/gspike/spike_half.h   __half, mixed half/double
```

## Benchmark CLI

```sh
./build/spike_bench                              # double sweep
./build/spike_bench --type float                 # float sweep
./build/spike_bench --type float16               # __half sweep
./build/spike_bench --type mixed                 # float factors, double residual
./build/spike_bench --type mixed16               # __half factors, 4 refinements
./build/spike_bench 200000 50 4 32               # n klu nrhs parts
./build/spike_bench --profile --type mixed       # per-phase GPU timings
./build/spike_bench --full-spikes --type mixed   # force full-spike correction
./build/spike_bench --no-full-spikes --type mixed
./build/spike_bench --no-tensor-cores --type mixed
./build/spike_bench --type cpu                   # Fortran SPIKE-SMP reference
./build/spike_bench --compare                    # CPU vs GPU sweep
./build/spike_duel 50000 500 2                   # four direct solvers
```

## Tests

`spike_tests` checks `float`, `double`, and `__half` against a dense host LU reference, white-box residuals, and output comparison against dense solves.

Covered shapes and modes:

- tridiagonal, diagonally dominant, asymmetric, one-sided, and wide bands
- forced and automatic partitions, including `p = 1`
- non-dominant matrices with partial pivoting and full spikes
- multiple right-hand sides, solver reuse, and an unmodified `A`
- `opts::profile`, argument validation, and randomized fuzz cases
- warp solves with partially filled terminal blocks
- determinant and determinant sign against dense LU
- mixed float/double and mixed half/double sweeps across bandwidths and partitions
- tensor-core and scalar solve paths

## Behavior

| Item | Behavior |
|---|---|
| `info == 0` | Success |
| `info < 0` | Illegal argument or invalid pointer/dimension |
| `info > 0` | First zero pivot; values `≤ n` are rows of `A`, larger values belong to the interface system |
| Perturbed pivot | `det()` and `det_sign()` return zero |
| `det()` / `det_sign()` | Read from existing factors; no extra factorization or solve |
| `full_spikes` | Stores `2*klu*n` scalars; auto-enabled at ≤ 512 MB and ≥ 3× free memory |
| `profile` | Prints phase timings to stderr; adds event synchronizations |
| `tensor_cores` | Runtime gate: compute capability ≥ 8.0; scalar path otherwise |
| Lifetime | Solvers keep the `A` pointer; `A` must outlive the solver |
| Thread safety | One `solve()` at a time per object; separate objects are independent |
| Errors | CUDA launch failures throw `std::runtime_error`; async errors surface at the next synchronization |
| Index width | `n` and `n*nrhs` fit in 32-bit `int`; `lda*n` may exceed it |
| Zero RHS | `nrhs == 0` returns success |

## Repository Layout

```text
include/gspike/       Public headers
src/                  CUDA implementation
tests/                Test suite
bench/                Benchmarks and measurements
ref/                  Fortran SPIKE-SMP / LAPACK reference
scripts/              Formatting
.github/workflows/    CI
```

## License

GPL-3.0. Copyright (C) 2026 Theodore Chang. See [`LICENSE`](LICENSE).
