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

# GSPIKE benchmark results

CUDA direct solver for banded systems: CPU float/double, GPU double/float/half/mixed, small to 10 GB matrices, few to sizable RHS counts, and SPIKE partition sweeps.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA L40, cc 8.9, 142 SMs, 96 MB L2, 46 GB |
| CPU | AMD EPYC 9334, 24 vCPU |
| Memory | 251 GB |
| CUDA | toolkit 12.6.85, driver 580.126.09 (reports CUDA 13.0) |
| Build | Release, `CMAKE_CUDA_ARCHITECTURES=89` |
| MKL | 2026.2, `mkl_rt`, GNU threading layer |
| CPU SPIKE | Fortran SPIKE-SMP reference, linked with MKL BLAS, OpenMP |
| OpenMP | `OMP_WAIT_POLICY=active`, `DUEL_CPU_THREADS=8` unless noted |
| GPU paths | `double`, `float`, `half` (`__half`), `mixed` (float factor + 1 double refinement), `mixed half` (half factor + 4 double refinements) |
| Tensor cores | TF32/FP16 blocked band-solve updates enabled |
| Matrix | random diagonally dominant band, `kl = ku = klu`, LAPACK band storage |
| Timing | factorization once, solve mean of 5, wall clock; `B` reset before each solve |
| Residual | relative `||B - A X|| / ||B||` in double against the original matrix |

## Matrix sizes

`lda = 2*klu + 1`. Mixed solvers take the double input and allocate a native-precision copy.

| case | n | klu | lda | elements | double A | float A | half A |
|---|---|---:|---:|---:|---:|---:|---:|
| small | 50,000 | 500 | 1,001 | 50,050,000 | 400.4 MB | 200.2 MB | 100.1 MB |
| medium | 112,000 | 1,120 | 2,241 | 250,992,000 | 2.008 GB | 1.004 GB | 502.0 MB |
| large | 250,000 | 2,500 | 5,001 | 1,250,250,000 | 10.002 GB | 5.001 GB | 2.501 GB |

## Headline comparison

Total time in ms, 2 RHS. Every ratio is the baseline time divided by the GPU time.

| case | GPU mixed | GPU double | CPU MKL double | CPU SPIKE double | mixed/MKL | mixed/SPIKE | GPU double/MKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 180.87 | 408.36 | 527.90 | 350.98 | 2.92× | 1.94× | 1.29× |
| medium | 1103.49 | 3771.17 | 3538.45 | 3183.96 | 3.21× | 2.89× | 0.94× |
| large | 7758.76 | 17852.87 | 19814.74 | 34144.01 | 2.55× | 4.40× | 1.11× |

## CPU float/double

MKL `sgbtrf`/`dgbtrf` and Fortran SPIKE-SMP, 2 RHS, 8 threads.
`SPIKE speedup` is MKL total divided by SPIKE total; values above 1 mean SPIKE is faster.

| case | precision | MKL factor | MKL solve | MKL total | SPIKE parts | SPIKE factor | SPIKE solve | SPIKE total | SPIKE speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | float | 227.78 | 38.37 | 266.15 | 8 | 204.43 | 14.88 | 219.31 | 1.21× |
| small | double | 470.43 | 57.47 | 527.90 | 8 | 328.42 | 22.56 | 350.98 | 1.50× |
| medium | float | 1307.27 | 140.97 | 1448.24 | 8 | 1705.41 | 70.30 | 1775.71 | 0.82× |
| medium | double | 3303.56 | 234.89 | 3538.45 | 8 | 3060.34 | 123.62 | 3183.96 | 1.11× |
| large | float | 7479.79 | 585.42 | 8065.20 | 8 | 27947.40 | 498.83 | 28446.23 | 0.28× |
| large | double | 18788.16 | 1026.58 | 19814.74 | 8 | 33275.20 | 868.82 | 34144.01 | 0.58× |

Relative residuals:

| case | MKL float | SPIKE float | MKL double | SPIKE double |
|---|---:|---:|---:|---:|
| small | 6.41e-07 | 2.92e-07 | 1.72e-15 | 1.34e-15 |
| medium | 9.47e-07 | 4.26e-07 | 2.59e-15 | 2.02e-15 |
| large | 1.41e-06 | 6.40e-07 | 4.43e-15 | 3.70e-15 |

## GPU double/float/half/mixed

2 RHS. `mem MB` is retained device memory excluding the input matrix.

| case | precision | parts | factor ms | solve ms | total ms | factor GFLOP/s | solve GFLOP/s | mem MB | relres |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small | double | 4 | 384.62 | 23.74 | 408.36 | 533.70 | 26.02 | 1110 | 1.70e-15 |
| small | float | 4 | 141.13 | 17.84 | 158.97 | 1454.51 | 34.63 | 556 | 7.63e-07 |
| small | half | 4 | 140.35 | 17.42 | 157.77 | 1462.58 | 35.46 | 278 | 5.22e-03 |
| small | mixed | 4 | 143.23 | 37.64 | 180.87 | 1433.22 | 38.12 | 750 | 6.43e-13 |
| small | mixed half | 4 | 141.60 | 95.16 | 236.76 | 1449.65 | 40.84 | 376 | 1.16e-12 |
| medium | double | 2 | 3512.91 | 258.26 | 3771.17 | 630.66 | 11.58 | 3168 | 2.55e-15 |
| medium | float | 4 | 845.17 | 122.99 | 968.17 | 2729.33 | 25.19 | 1816 | 1.12e-06 |
| medium | half | 4 | 798.27 | 71.60 | 869.88 | 2889.68 | 43.28 | 1388 | 5.94e-03 |
| medium | mixed | 4 | 847.88 | 255.61 | 1103.49 | 2720.60 | 28.16 | 2780 | 1.39e-12 |
| medium | mixed half | 4 | 801.28 | 396.71 | 1197.99 | 2878.83 | 49.14 | 1874 | 2.50e-12 |
| large | double | 1 | 17014.26 | 838.61 | 17852.87 | 363.40 | 8.87 | 14604 | 3.95e-15 |
| large | float | 1 | 6250.43 | 722.77 | 6973.19 | 989.20 | 10.29 | 7302 | 1.67e-06 |
| large | half | 2 | 6902.44 | 712.76 | 7615.20 | 3569.34 | 20.91 | 3940 | 6.10e-03 |
| large | mixed | 1 | 6269.00 | 1489.75 | 7758.76 | 986.27 | 13.33 | 12082 | 3.07e-12 |
| large | mixed half | 2 | 6933.03 | 3753.56 | 10686.59 | 3553.59 | 25.15 | 6336 | 3.65e-12 |

Large-case parts follow the 320 MB interface cap: `p = 1` for double/float/mixed, `p = 2` for half/mixed half (`p = 1` is a plain band LU with no interface system).

## RHS count

Medium case with 2, 8, and 64 RHS. GPU rows use `spike_bench`; CPU rows use `spike_duel`.
Factorization times stay within 1% for the GPU and SPIKE paths and within 7% for MKL.

Total time in ms:

| solver | 2 RHS | 8 RHS | 64 RHS | 64/2 |
|---|---:|---:|---:|---:|
| GPU double | 3771.17 | 3768.35 | 3781.80 | 1.003× |
| GPU float | 968.17 | 968.60 | 1081.62 | 1.117× |
| GPU half | 869.88 | 868.80 | 936.81 | 1.077× |
| GPU mixed | 1103.49 | 1105.33 | 1436.70 | 1.302× |
| GPU mixed half | 1197.99 | 1210.46 | 1952.48 | 1.630× |
| MKL float | 1448.24 | 1479.29 | 1546.06 | 1.068× |
| MKL double | 3538.45 | 3818.22 | 3904.39 | 1.103× |
| SPIKE float | 1775.71 | 1809.17 | 1947.35 | 1.097× |
| SPIKE double | 3183.96 | 3251.27 | 3509.96 | 1.102× |

Solve time in ms:

| solver | 2 RHS | 8 RHS | 64 RHS | 64/2 |
|---|---:|---:|---:|---:|
| GPU double | 258.26 | 253.28 | 265.70 | 1.03× |
| GPU float | 122.99 | 120.63 | 235.99 | 1.92× |
| GPU half | 71.60 | 69.72 | 136.65 | 1.91× |
| GPU mixed | 255.61 | 256.08 | 589.36 | 2.31× |
| GPU mixed half | 396.71 | 408.11 | 1150.71 | 2.90× |
| MKL float | 140.97 | 178.72 | 287.84 | 2.04× |
| MKL double | 234.89 | 294.40 | 534.57 | 2.28× |
| SPIKE float | 70.30 | 94.86 | 245.20 | 3.49× |
| SPIKE double | 123.62 | 203.16 | 455.06 | 3.68× |

- Solve accounts for 6.8% (GPU double) to 33.1% (GPU mixed half) of the 2-RHS total.
- At 64 RHS, solve accounts for 7.0% of GPU double and 41.0% of GPU mixed.
- GPU solve throughput from 2 to 64 RHS: double 11.58 → 360.21 GFLOP/s, float 25.19 → 420.19, half 43.28 → 725.64, mixed 28.16 → 390.77, mixed half 49.14 → 542.06.
- At 64 RHS, GPU mixed total is 2.63× lower than GPU double and 2.72× lower than MKL double.

## SPIKE partitions

Small case, 2 RHS, forced partition counts. Total time in ms.

| precision | p=1 | p=2 | p=4 | p=8 | p=16 |
|---|---:|---:|---:|---:|---:|
| double | 542.38 | 537.70 | 407.68 | 455.87 | 511.42 (p=10) |
| float | 321.94 | 227.75 | 159.96 | 184.70 | 296.33 |
| half | 317.51 | 218.12 | 157.72 | 188.92 | 300.76 |
| mixed | 377.01 | 257.65 | 180.67 | 207.53 | 332.33 |
| mixed half | 524.50 | 332.39 | 236.70 | 268.90 | 433.79 |

Mixed detail:

| parts | factor ms | solve ms | total ms | mem MB | relres |
|---:|---:|---:|---:|---:|---:|
| 1 | 274.85 | 102.17 | 377.01 | 488 | 6.45e-13 |
| 2 | 202.13 | 55.52 | 257.65 | 704 | 6.43e-13 |
| 4 | 143.05 | 37.62 | 180.67 | 750 | 6.43e-13 |
| 8 | 167.21 | 40.31 | 207.53 | 846 | 6.32e-13 |
| 16 | 266.78 | 65.55 | 332.33 | 1028 | 6.07e-13 |

Trade-offs for this shape:

- `p = 4` gives the minimum total time for all five precisions.
- `p = 1` gives the minimum retained memory: mixed 488 MB, double 588 MB.
- Mixed at `p = 4` is 2.09× faster than `p = 1`, at 1.54× the retained memory.
- `p = 8` adds 15% total time and 13% memory for mixed; `p = 16` adds 84% total time and 37% memory.
- Requested `p = 16` for double is clamped to `p = 10` by the 320 MB interface cap.
- Residuals change from `6.45e-13` at `p = 1` to `6.07e-13` at `p = 16` for mixed.

CPU SPIKE-SMP double, passive waiting:

| threads | parts | factor ms | solve ms | total ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 653.83 | 34.65 | 688.48 |
| 2 | 2 | 352.22 | 24.22 | 376.44 |
| 4 | 4 | 367.92 | 23.65 | 391.57 |
| 8 | 8 | 330.71 | 23.59 | 354.30 |
| 16 | 16 | 369.08 | 25.55 | 394.62 |
| 24 | 16 | 373.15 | 25.57 | 398.72 |

8 threads/8 parts gives the minimum CPU total. 1 thread is 1.94× slower; 16 parts is 1.11× slower.

## OpenMP settings

Separate 50,000 × 500 runs, 2 RHS, factorization time in ms. `spike_duel` with MKL and the Fortran reference.

| wait policy | threads | MKL float | MKL double | SPIKE float | SPIKE double |
|---|---:|---:|---:|---:|---:|
| active | 4 | 345.81 | 716.93 | 243.03 | 362.46 |
| active | 8 | 241.57 | 440.66 | 204.73 | 328.21 |
| active | 16 | 266773.23 | 268266.24 | 215.56 | 364.51 |
| passive | 4 | 496.87 | 863.40 | 241.62 | 362.13 |
| passive | 8 | 490.62 | 713.87 | 205.71 | 327.37 |
| passive | 16 | 700.37 | 940.29 | 209.72 | 364.26 |
| passive | 24 | 896.94 | 1107.75 | 211.11 | 369.13 |

- Active waiting at 8 threads gives the lowest MKL and SPIKE times.
- Active waiting at 16 threads pushes MKL's band LU to 266.8 s (float) and 268.3 s (double), versus 0.24 s and 0.44 s at 8 threads; SPIKE stays at 0.22 s (float) and 0.36 s (double).
- Passive waiting at 16 threads completes in 0.70 s (MKL float), 0.94 s (MKL double), 0.21 s (SPIKE float), 0.36 s (SPIKE double).
- Passive waiting at 24 threads is slower than passive at 16; SPIKE stays at 16 parts.
- Outside the OpenMP and CPU-partition tables, CPU runs use active waiting and 8 threads.

## Reproduction

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGSPIKE_BENCH=ON \
  -DBLA_VENDOR=Intel10_64lp
cmake --build build -j
```

```sh
# CPU float/double and GPU mixed/double
OMP_WAIT_POLICY=active DUEL_CPU_THREADS=8 ./build/spike_duel 50000 500 2
OMP_WAIT_POLICY=active DUEL_CPU_THREADS=8 ./build/spike_duel 112000 1120 2
OMP_WAIT_POLICY=active DUEL_CPU_THREADS=8 ./build/spike_duel 250000 2500 2

# GPU precision sweep (any n klu nrhs)
./build/spike_bench --type double   50000 500 2
./build/spike_bench --type float    50000 500 2
./build/spike_bench --type float16  50000 500 2
./build/spike_bench --type mixed    50000 500 2
./build/spike_bench --type mixed16  50000 500 2

# RHS count
./build/spike_bench --type mixed  112000 1120 2
./build/spike_bench --type mixed  112000 1120 8
./build/spike_bench --type mixed  112000 1120 64
OMP_WAIT_POLICY=active DUEL_CPU_THREADS=8 ./build/spike_duel 112000 1120 8
OMP_WAIT_POLICY=active DUEL_CPU_THREADS=8 ./build/spike_duel 112000 1120 64

# Forced SPIKE parts
./build/spike_bench --type mixed 50000 500 2 4
./build/spike_bench --type cpu --cpu-threads 8 50000 500 2

# OpenMP policy sweep
OMP_WAIT_POLICY=passive DUEL_CPU_THREADS=16 ./build/spike_duel --skip-gpu-double 50000 500 2
```

`DUEL_CPU_THREADS` sets MKL and Fortran threads. `--cpu-threads` sets the `spike_bench` Fortran reference only. `--skip-gpu-double` omits the GPU double solver.
