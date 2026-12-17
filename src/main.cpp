#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include "gemm_kernels.hpp"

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

	return 0;
}