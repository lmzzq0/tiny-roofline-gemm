#include "gemm_kernels.hpp"	
#include <algorithm>
#include<cstring>

void gemm_v0_naive_ijk(const float* A, const float* B, float* C, int M, int K, int N) {
	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++) {
			float sum = 0.0f;
			for (int k = 0; k < K; k++) {
				sum += A[i * K + k] * B[k * N + j];
				
			}
			C[i * N + j] = sum;
		}
	}
}

/*
    当 MSVC 单独编译 gemm_kernels.cpp 时，它看不到 main.cpp，于是它心里犯嘀咕：
    1.指针可能重叠（Aliasing）：万一外面传进来的 C 和 B 指向同一块内存呢？
如果我用 AVX2 一次并行算 8 个 C[j] += a_ik * B[j]，结果就可能和串行算不一样！
为了绝对安全，编译器干脆放弃了 AVX2 向量化，退化成 1 次算 1 个的标量指令（正好慢了 4 倍：191 ms / 4 ≈ 47 ms！）。
    2.N 是运行时变量：编译器不知道 N 刚好是 32（8 的整数倍），也会增加向量化顾虑。
    所以加上__restrict保证ABC三块内存绝对互不重叠，让编译器放心向量化
*/

void gemm_v1_reorder_ikj(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N) 
{
    std::memset(C, 0, sizeof(float) * M * N);
    for (int i = 0; i < M; ++i) {
        float* __restrict c_row = C + i * N;
        for (int k = 0; k < K; ++k) {
            float a_ik = A[i * K + k];
            const float* __restrict b_row = B + k * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}


void gemm_v2_tiling(const float* __restrict A,const float* __restrict B,float* __restrict C,  int M, int K, int N, int TILE_K) {
    std::memset(C, 0, sizeof(float) * M * N);
    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        int k_end = std::min(k0 + TILE_K, K);
        for (int i = 0; i < M; ++i) {
            float* __restrict c_row = C + i * N;
            for (int k = k0; k < k_end; ++k) {
                float a_ik = A[i * K + k];
                const float* __restrict b_row = B + k * N;
                for (int j = 0; j < N; ++j) {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
    }
}

void gemm_v3_openmp(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N)
{
    std::memset(C, 0, sizeof(float) * M * N);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        float* __restrict c_row = C + i * N;
        for (int k = 0; k < K; ++k) {
            float a_ik = A[i * K + k];
            const float* __restrict b_row = B + k * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}