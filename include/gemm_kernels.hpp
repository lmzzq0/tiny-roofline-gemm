#pragma once

void gemm_v0_naive_ijk(const float* A, const float* B, float* C, int M, int K, int N);

void gemm_v1_reorder_ikj(const float* A, const float* B, float* C, int M, int K, int N);
