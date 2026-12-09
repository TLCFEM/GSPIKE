// C interface to the single-precision Fortran SPIKE-SMP solver
// (ref/spike_ref_s.f90).  Used only by the benchmark.
#pragma once

extern "C" {

int spike_ref_create_s(int n, int kl, int ku, const float* A, int lda, int nthreads, int* parts, double* factor_ms, int* info);
int spike_ref_solve_s(int id, int nrhs, float* B, int ldb, double* solve_ms);
void spike_ref_destroy_s(int id);

} // extern "C"
