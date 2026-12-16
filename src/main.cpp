#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include "gemm_kernels.hpp"

int main() {
	//定义尺寸并开内存
	const int M = 1280, K = 11121, N = 32;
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

	//预热1次，为了让 CPU 睿频起来、冷缓存热身，避免第一次测不准
	gemm_v0_naive_ijk(A.data(), B.data(), C.data(), M, K, N);

	//正式计时（跑runs=3次取平均）
	int runs = 3;
	auto t0 = std::chrono::high_resolution_clock::now();
	for (int i = 0; i < runs; i++) {
		gemm_v0_naive_ijk(A.data(), B.data(), C.data(), M, K, N);
	}
	auto t1 = std::chrono::high_resolution_clock::now();
	double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / runs;

	//计算GFLOP/s并打印
	double flops = 2.0 * M * K * N;
	double gflops = (flops / 1e9) / (ms / 1e3);
	std::cout << "Time: " << ms << " ms | Perf: " << gflops << " GFLOP/s" << std::endl;

	std::vector<float> ref = C;

	// 1. 预热 1 次
	gemm_v1_reorder_ikj(A.data(), B.data(), C.data(), M, K, N);

	// 2. 算最大误差（此时 C 里刚好是 V1 跑完 1 次的结果）
	float max_err = 0.0f;
	for (int idx = 0; idx < M * N - 1; idx++) {
		float err = std::fabs(C[idx] - ref[idx]);
		if (err > max_err) max_err = err;
	}

	// 3. 正式计时（跑 5 次取平均）
	int runs_v1 = 5;
	auto t2 = std::chrono::high_resolution_clock::now();
	for (int r = 0; r < runs_v1; ++r) {
		gemm_v1_reorder_ikj(A.data(), B.data(), C.data(), M, K, N);
	}
	auto t3 = std::chrono::high_resolution_clock::now();

	double ms_v1 = std::chrono::duration<double, std::milli>(t3 - t2).count() / runs_v1;
	double gflops_v1 = (flops / 1e9) / (ms_v1 / 1e3);

	// 4. 一起打印出来
	std::cout << "V1_reorder_ikj | Time: " << ms_v1 << " ms"
		<< " | Perf: " << gflops_v1 << " GFLOP/s"
		<< " | MaxErr: " << max_err << std::endl;
}