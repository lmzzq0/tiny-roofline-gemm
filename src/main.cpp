#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include "gemm_kernels.hpp"

#include <omp.h>


template <typename Func>
void run_bench(const char* name, Func fn, std::vector<float>& C,
	const std::vector<float>& ref, double flops, int runs) {
	// 1. 预热 1 次
	fn();

	// 2. 误差校验（ref 为空时跳过，用于 V0 基准）
	float max_err = 0.0f;
	if (!ref.empty()) {
		for (size_t idx = 0; idx < C.size(); ++idx) {
			float err = std::fabs(C[idx] - ref[idx]);
			if (err > max_err) max_err = err;
		}
	}

	// 3. 正式计时取平均
	auto t0 = std::chrono::high_resolution_clock::now();
	for (int r = 0; r < runs; ++r) {
		fn();
	}
	auto t1 = std::chrono::high_resolution_clock::now();

	double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;
	double gflops = (flops / 1e9) / (ms / 1e3);

	std::cout << std::left << std::setw(18) << name
		<< " | Time: " << std::right << std::setw(8) << std::fixed << std::setprecision(2) << ms << " ms"
		<< " | Perf: " << std::setw(6) << std::setprecision(2) << gflops << " GFLOP/s"
		<< " | MaxErr: " << std::scientific << std::setprecision(2) << max_err
		<< std::defaultfloat << "\n";
}



int main() {
#pragma omp parallel
	{
#pragma omp single
		std::cout << "OpenMP threads = " << omp_get_num_threads() << "\n";
	}
	//定义尺寸并开内存
	const int M = 1280, K = 11121, N = 32;
	const double flops = 2.0 * M * N * K;
	std::vector<float> A(M * K), B(K * N), C(M * N, 0.0f);
	
	std::mt19937 rng(42);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

	//填充随机数据
	for (float& x : A) {
		x = dist(rng);
	}
	for (float& x : B) {
		x = dist(rng);
	}

	std::vector<float> empty_ref;
	run_bench("V0_naive_ijk", [&]() {
		gemm_v0_naive_ijk(A.data(), B.data(), C.data(), M, K, N);
		}, C, empty_ref, flops, 3);

	std::vector<float> ref = C;  // 保存 V0 结果为校验基准

	run_bench("V1_reorder_ikj", [&]() {
		gemm_v1_reorder_ikj(A.data(), B.data(), C.data(), M, K, N);
		}, C, ref, flops, 5);

	for (int tile_k : {64, 128, 256, 512, 1024}) {
		std::string tag = "V2_tiling_K" + std::to_string(tile_k);
		run_bench(tag.c_str(), [&]() {
			gemm_v2_tiling(A.data(), B.data(), C.data(), M, K, N, tile_k);
			}, C, ref, flops, 5);
	}//v2反而变慢了，因为每切一个TILE_K块，就要读一次160kb的C，所以64最慢，1024最快（读的最少），但都比v1慢

	run_bench("V3_openmp", [&]() {
		gemm_v3_openmp(A.data(), B.data(), C.data(), M, K, N);
		}, C, ref, flops, 5);//v4为32ms左右，比v1只快了10+ms，因为v1没开avx2时为191，六核，那么v4没开avx2为191/6差不多30+ms。v1开了avx2为40+刚好比v4慢10+ms
	//MSVC 经典的 /openmp 实现会把 #pragma omp parallel for 里面的代码单独抽成一个线程函数，抽完之后 MSVC 编译器直接丢掉了自动 AVX2 向量化，导致你 6 个核全在用标量模式干活

	run_bench("V4_avx2_openmp", [&]() {
		gemm_v4_avx2_openmp(A.data(), B.data(), C.data(), M, K, N);
		}, C, ref, flops, 10);
/*
1.拆多文件后，不加 __restrict 导致 Pointer Aliasing，MSVC 放弃自动向量化（191 ms → 45 ms）。
2.B 仅 1.42 MB 已装进 8MB L3，盲目做 K 维 Tiling 反而因反复读写 C 略微变慢。
3.MSVC /openmp 抽取线程函数时会丢失自动向量化，导致 12 线程标量（~32 ms）只比单核 AVX2 快一点；
手写 AVX2 FMA + 4 寄存器累加器锁死 C 后直接打穿天花板，降到 5 ms！
*/
	return 0;
}