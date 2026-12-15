#include <iostream>
#include <vector>
#include <random>
#include <chrono>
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
}