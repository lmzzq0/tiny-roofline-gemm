import numpy as np
import matplotlib.pyplot as plt

# 1. 硬件 Roofline 参数（AMD Ryzen 5 4600H 估算：6核 x ~3.6GHz x 32 FLOPs/cycle ≈ 691 GFLOP/s）
#    内存带宽可按笔记本 DDR4 实测估算（单通道约 18 GB/s，双通道约 32 GB/s，可按实测微调）
PEAK_GFLOPS = 691.0
PEAK_BW_GBS = 25.0

# 2. 填入你本机黑框的真实耗时 (ms)
M, K, N = 1280, 11121, 32
FLOPS = 2.0 * M * K * N
MIN_BYTES = 4.0 * (M * K + K * N + M * N)
THEO_OI = FLOPS / MIN_BYTES  # ≈ 15.57 FLOP/Byte

# (名称, 实测耗时 ms, 估计有效 OI)
# V0 对 A 重读 32 遍且 B 跨步，有效 OI 极低；V1~V4 对 A 只读 1 遍，接近理论 OI
results = [
    ("V0_naive_ijk",   388.73, THEO_OI / 32.0),
    ("V1_reorder_ikj",  44.51, THEO_OI),
    ("V2_tiling_K128",  46.95, THEO_OI * 0.95),
    ("V3_openmp",       56.46, THEO_OI),
    ("V4_avx2_openmp",   3.31, THEO_OI),
]

oi_axis = np.logspace(-1, 2.5, 400)
roofline = np.minimum(PEAK_GFLOPS, PEAK_BW_GBS * oi_axis)

plt.figure(figsize=(8, 5), dpi=150)
plt.loglog(oi_axis, roofline, "k-", linewidth=2.2, label=f"Roofline (Peak={PEAK_GFLOPS:.0f} GFLOP/s, BW={PEAK_BW_GBS:.0f} GB/s)")

ridge_oi = PEAK_GFLOPS / PEAK_BW_GBS
plt.axvline(ridge_oi, color="gray", linestyle="--", alpha=0.6, label=f"Ridge Point (OI={ridge_oi:.1f})")

colors = ["#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"]
offsets = [
    (10, -8),    # V0_naive_ijk
    (12, 16),    # V1_reorder_ikj
    (-125, 2),   # V2_tiling_K128
    (12, -22),   # V3_openmp
    (12, -8),    # V4_avx2_openmp
]
for (name, ms, oi), color, offset in zip(results, colors, offsets):
    gflops = (FLOPS / 1e9) / (ms / 1e3)
    plt.scatter([oi], [gflops], s=80, color=color, zorder=5)
    plt.annotate(f"{name}\n({gflops:.1f} GFLOP/s, {ms:.2f}ms)",
                 xy=(oi, gflops), xytext=offset, textcoords="offset points",
                 fontsize=8.5, color=color, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=color, alpha=0.5, lw=0.8))

plt.xlabel("Operational Intensity (FLOP / Byte)")
plt.ylabel("Attainable Performance (GFLOP / s)")
plt.title("Roofline Analysis: Skinny GEMM [1280, 11121] x [11121, 32] on Ryzen 5 4600H")
plt.grid(True, which="both", linestyle=":", alpha=0.5)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roofline.png")
print("Saved roofline.png!")