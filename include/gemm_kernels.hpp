#pragma once

void gemm_v0_naive_ijk(const float* A, const float* B, float* C, int M, int K, int N);

void gemm_v1_reorder_ikj(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N);

void gemm_v2_tiling(const float* __restrict A, const float* __restrict B, float* __restrict C, int M, int K, int N, int TILE_K);

void gemm_v3_openmp(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N);

void gemm_v4_avx2_openmp(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N);