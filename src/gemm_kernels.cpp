#include "gemm_kernels.hpp"	
#include <algorithm>
#include<cstring>
#include <immintrin.h>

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

void gemm_v4_avx2_openmp(const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int M, int K, int N) {
    // 专门针对 N == 32（4 个 AVX2 寄存器刚好装满整行）做寄存器级展开
    if (N != 32) {
        gemm_v3_openmp(A, B, C, M, K, N);
        return;
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* __restrict a_row = A + i * K;
        float* __restrict c_row = C + i * N;

        // 4 个 256-bit 硬件寄存器，锁住整行 C[i, 0..31]，k 循环期间零写回内存
        __m256 c0 = _mm256_setzero_ps();
        __m256 c1 = _mm256_setzero_ps();
        __m256 c2 = _mm256_setzero_ps();
        __m256 c3 = _mm256_setzero_ps();

        for (int k = 0; k < K; ++k) {
            __m256 va = _mm256_set1_ps(a_row[k]);
            const float* __restrict b_row = B + k * 32;

            c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b_row + 0), c0);
            c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b_row + 8), c1);
            c2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b_row + 16), c2);
            c3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b_row + 24), c3);
        }

        // 整行 k=0..11120 算完后，一次性写回内存（连 memset 都省了）
        _mm256_storeu_ps(c_row + 0, c0);
        _mm256_storeu_ps(c_row + 8, c1);
        _mm256_storeu_ps(c_row + 16, c2);
        _mm256_storeu_ps(c_row + 24, c3);
    }
}
/*
_mm256_setzero_ps()：把 8 个 float 全清零
_mm256_set1_ps(a_ik)：把 1 个标量 a_ik 复制广播成 8 份 [a, a, a, a, a, a, a, a]
_mm256_loadu_ps(ptr)：从 ptr 连续加载 8 个 float 进寄存器
_mm256_fmadd_ps(va, vb, vc)：一条指令算 va * vb + vc（8 路乘加融合）
_mm256_storeu_ps(ptr, vc)：把寄存器里的 8 个 float 写回内存 ptr
*/