# tiny-roofline-gemm

针对**瘦高矩阵乘（Skinny GEMM）** `[1280, 11121] × [11121, 32] → [1280, 32]` 的 CPU 底层递进优化与 Roofline 性能建模微基准（Micro-benchmark）。

> 计算形态抽象自图神经算子（GraphFNO）的正/逆图傅里叶变换，全部采用合成随机数据，零业务依赖，用于验证缓存局部性、指针别名分析、OpenMP 多核并行与 AVX2 FMA 寄存器分块优化。

---

## 1. 测试环境与问题规模

- **CPU**：AMD Ryzen 5 4600H（6 核 12 线程，L1 32 KB/核，L2 512 KB/核，L3 8 MB，支持 AVX2 + FMA）
- **编译器**：Visual Studio 2022 MSVC (`cl.exe` x64, `Release`, `/O2 /arch:AVX2 /openmp`)
- **矩阵规模**：`M = 1280`, `K = 11121`, `N = 32`（FP32）
  - 总计算量：$2 \times M \times K \times N \approx \mathbf{0.911\text{ GFLOP}}$
  - 最小数据量：$4 \times (MK + KN + MN) \approx \mathbf{55.82\text{ MiB}}$（其中 `A` 占 `54.30 MiB`，`B` 占 `1.36 MiB`，`C` 占 `0.16 MiB`）
  - 理论最大算术强度（OI）：$\approx \mathbf{15.57\text{ FLOP/Byte}}$

---

## 2. 实测性能对比（V0 → V4）

| 版本 | 核心优化手段 | 平均耗时 (ms) | 实测算力 (GFLOP/s) | 相对 V0 加速比 | Max Abs Error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `V0_naive_ijk` | 原始三层循环 `i-j-k`（跨步读 `B` + 重读 `A` 32 遍） | 388.73 | 2.34 | 1.0× | 0.00e+00 |
| `V1_reorder_ikj` | 循环重排 `i-k-j` + `__restrict` 消除指针别名 | 44.51 | 20.47 | 8.7× | 0.00e+00 |
| `V2_tiling_K128` | `K` 维 Cache 分块（`TILE_K = 128`） | 46.95 | 19.40 | 8.3× | 0.00e+00 |
| `V3_openmp` | 在 `i` 维直接加 `#pragma omp parallel for`（12 线程） | 56.46 | 16.14 | 6.9× | 0.00e+00 |
| **`V4_avx2_openmp`** | **手写 AVX2 FMA + 4 个 `__m256` 寄存器累加器 + OpenMP** | **3.31** | **275.23** | **117.4×** | **< 1e-4** |

---

## 3. Roofline 可视化分析

![Roofline Analysis](roofline.png)

### 实测过程中的 3 个关键工程发现

1. **Pointer Aliasing（指针别名）直接决定编译器是否自动向量化**：
   - 拆分为多文件后，不加 `__restrict` 时 MSVC 保守放弃对 `V1` 的自动 AVX2 向量化（耗时 `191 ms`）；加上 `__restrict` 承诺内存不重叠后，直接降至 `44.51 ms`（提速 `4.3×`）。
2. **并非所有场景加 Cache Tiling 都会变快**：
   - 本例中 `B` 仅 `1.36 MiB`，已经完全常驻 8 MB L3 Cache；强行在最外层切 `TILE_K` 反而破坏了 `A` 的连续流式访问并增加了对 `C` 的重复读写，导致 `V2` 略慢于 `V1`。
3. **MSVC `/openmp` 丢失自动向量化 vs 手写 SIMD 内联函数**：
   - `V3_openmp` 中，MSVC 将 OpenMP 循环体抽离为线程函数后丢失了自动 AVX2 向量化，退化回多线程标量计算；
   - `V4_avx2_openmp` 显式使用 `<immintrin.h>`（`_mm256_fmadd_ps`），并将整行 `C[i, 0..31]` 锁在 **4 个 256-bit 硬件寄存器**中（整条 `k` 循环零写回内存），最终压至 **`3.31 ms`（`275.23 GFLOP/s`）**，仅读取 `A` 的有效主存带宽即达 **`17.2 GB/s`**，非常逼近笔记本 DDR4 的真实带宽屋顶。

---

## 4. 编译与运行

### 方式 A：Visual Studio 2022
1. 打开 `tiny-roofline-gemm.sln`，顶部切换至 **`Release | x64`**。
2. 确认项目属性已开启：
   - `C/C++ → 常规 → 附加包含目录`：`$(ProjectDir)include`
   - `C/C++ → 代码生成 → 启用增强指令集`：`/arch:AVX2`
   - `C/C++ → 语言 → OpenMP 支持`：`/openmp`
3. 按 `Ctrl + F5` 编译运行。

### 方式 B：重绘 Roofline 图
```bash
python scripts/plot_roofline.py
```
