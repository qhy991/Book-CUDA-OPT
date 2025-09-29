# 第8章：Tensor Core Utilization（张量核心利用）

## 开篇段落

Tensor Core是现代GPU架构中专门为AI工作负载设计的专用计算单元，能够以极高的吞吐量执行混合精度矩阵运算。本章将深入探讨Tensor Core的硬件架构原理、编程接口使用方法，以及在实际LLM推理场景中的性能优化策略。

**学习目标：**
- 理解Tensor Core的硬件架构和计算原理
- 掌握WMMA API和CuTe库的使用方法
- 实现高性能混合精度矩阵乘法内核
- 对比分析RTX 4090和A100的Tensor Core性能特征
- 建立Tensor Core优化的系统性方法论

**性能预期：**
通过本章学习，您将能够实现比cuBLAS接近90%性能的自定义GEMM内核，在A100上达到200+ TFLOPS的混合精度计算性能。

---

## 8.1 Tensor Core架构原理

### 8.1.1 硬件架构概述

Tensor Core是NVIDIA从Volta架构开始引入的专用矩阵计算单元，针对深度学习workload进行了深度优化。其核心特征包括：

```
Tensor Core计算模型：
┌─────────────────────────────────────────────────┐
│  A (16x16, FP16) × B (16x16, FP16) + C (16x16, FP32) = D (16x16, FP32)  │
└─────────────────────────────────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────────────────────┐
│          单个Warp执行一次Tensor Core操作                    │
│    ┌─────┐   ┌─────┐   ┌─────┐       ┌─────┐            │
│    │T0-1 │   │T2-3 │   │T4-5 │  ...  │T30-31│            │
│    └─────┘   └─────┘   └─────┘       └─────┘            │
│      │         │         │             │                │
│      └─────────┼─────────┼─────────────┘                │
│                │         │                              │
│           ┌─────▼─────────▼─────┐                        │
│           │   Tensor Core Unit   │                        │
│           └─────────────────────┘                        │
└───────────────────────────────────────────────────────────┘
```

**关键架构特性：**

1. **Warp级并行**：单个Tensor Core操作需要整个warp（32个线程）协作完成
2. **数据分布**：输入矩阵在warp内按特定模式分布，每个线程持有部分数据
3. **累加精度**：支持FP16输入、FP32累加的混合精度计算
4. **高吞吐量**：单周期完成4×4×4的矩阵乘累加操作

### 8.1.2 支持的数据类型与计算模式

不同架构的Tensor Core支持的数据格式存在差异：

| GPU架构 | 输入精度 | 输出精度 | 矩阵形状 | 性能(TOPS) |
|---------|----------|----------|----------|------------|
| RTX 4090 (Ada) | FP16, BF16, INT8 | FP16, FP32 | 16×8×16, 16×8×8 | 165 (FP16) |
| A100 (Ampere) | FP16, BF16, TF32, INT8 | FP16, FP32 | 16×8×16, 16×8×8 | 312 (FP16) |

**精度格式说明：**
- **FP16**：半精度浮点，动态范围±65504，11位有效精度
- **BF16**：Google Brain Float，动态范围与FP32相同，8位有效精度
- **TF32**：Tensor Float 32，仅A100支持，FP32输入自动转换

### 8.1.3 计算吞吐量理论分析

Tensor Core的理论性能计算公式：

$$\text{Peak TOPS} = \frac{\text{Tensor Core数量} \times \text{时钟频率} \times \text{每周期操作数}}{\text{单位转换因子}}$$

以A100为例：
- Tensor Core数量：432个（108个SM × 4个TC/SM）
- 基础时钟：1410MHz
- 每周期操作：256个FP16乘累加（16×8×16/8）

$$\text{A100 理论性能} = \frac{432 \times 1410 \times 10^6 \times 256}{10^{12}} = 156 \text{ TOPS}$$

实际测得性能约为312 TOPS，这是因为考虑了Boost频率和架构优化。

---

## 8.2 WMMA API详解

### 8.2.1 WMMA基础概念

WMMA（Warp Matrix Multiply-Accumulate）是CUDA提供的Tensor Core编程接口，允许开发者在warp级别直接控制矩阵运算。

**核心组件：**
1. **fragment**：存储矩阵片段的数据结构
2. **load_matrix_sync**：从全局内存加载数据到fragment
3. **mma_sync**：执行矩阵乘累加运算
4. **store_matrix_sync**：将结果存储回全局内存

```cpp
#include <mma.h>
using namespace nvcuda;

// 基础WMMA数据类型定义
using wmma::fragment;
using wmma::matrix_a;
using wmma::matrix_b;
using wmma::accumulator;
using wmma::row_major;
using wmma::col_major;

// 支持的矩阵形状：16x16x16 (M x N x K)
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
```

### 8.2.2 Fragment管理与内存布局

Fragment是WMMA的核心数据结构，每个线程持有矩阵的一部分数据：

```cpp
// Fragment声明示例
__global__ void wmma_example() {
    // A矩阵fragment：每个线程持有8个half值
    wmma::fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;

    // B矩阵fragment：每个线程持有8个half值
    wmma::fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;

    // 累加器fragment：每个线程持有8个float值
    wmma::fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    // 初始化累加器为零
    wmma::fill_fragment(acc_frag, 0.0f);
}
```

**内存布局分析：**

对于16×16的矩阵，在32个线程的warp中的分布模式：

```
A矩阵(row_major)在warp中的分布：
Thread ID: 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
Row 0:    [a0 a1 a2 a3 a4 a5 a6 a7|              ]
Row 1:    [              |a8 a9 a10 a11 a12 a13 a14 a15]
...

每个线程存储：
- Thread 0-7: 负责偶数行的前8个元素
- Thread 8-15: 负责偶数行的后8个元素
- Thread 16-23: 负责奇数行的前8个元素
- Thread 24-31: 负责奇数行的后8个元素
```

### 8.2.3 完整的WMMA操作流程

```cpp
__global__ void wmma_gemm_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {

    // 计算线程块和warp的位置
    const int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

    // 检查边界
    if (warpM * WMMA_M >= M || warpN * WMMA_N >= N) return;

    // 声明fragments
    wmma::fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> a_frag;
    wmma::fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> b_frag;
    wmma::fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

    // 初始化累加器
    wmma::fill_fragment(acc_frag, 0.0f);

    // K维度循环
    for (int i = 0; i < K; i += WMMA_K) {
        const int aRow = warpM * WMMA_M;
        const int aCol = i;
        const int bRow = i;
        const int bCol = warpN * WMMA_N;

        // 加载A矩阵片段
        wmma::load_matrix_sync(a_frag, A + aRow * K + aCol, K);

        // 加载B矩阵片段
        wmma::load_matrix_sync(b_frag, B + bRow * N + bCol, N);

        // 执行矩阵乘累加
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    // 存储结果
    const int cRow = warpM * WMMA_M;
    const int cCol = warpN * WMMA_N;
    wmma::store_matrix_sync(C + cRow * N + cCol, acc_frag, N, wmma::mem_row_major);
}
```

### 8.2.4 性能优化技巧

**1. 内存访问优化**

```cpp
// 优化版本：使用shared memory提高数据重用
__global__ void wmma_gemm_optimized(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K) {

    // 共享内存声明
    __shared__ half shmemA[64 * 16]; // 4个warp共享
    __shared__ half shmemB[16 * 64];

    const int warpId = threadIdx.x / warpSize;
    const int laneId = threadIdx.x % warpSize;

    // 全局内存到共享内存的协作加载
    for (int k = 0; k < K; k += 16) {
        // 使用所有线程协作加载数据到shared memory
        cooperative_load_A_to_shared(A, shmemA, k, M, K);
        cooperative_load_B_to_shared(B, shmemB, k, N, K);
        __syncthreads();

        // 每个warp从shared memory加载并计算
        wmma_compute_from_shared(shmemA, shmemB, warpId);
        __syncthreads();
    }
}
```

**2. 双缓冲技术**

```cpp
// 计算与内存传输重叠
for (int k = 0; k < K; k += TILE_K) {
    if (k + TILE_K < K) {
        // 预加载下一轮数据
        async_load_next_tile(A, B, k + TILE_K);
    }

    // 计算当前数据
    wmma_compute_current_tile();

    // 等待异步加载完成
    __pipeline_commit();
    __pipeline_wait_prior(0);
}
```
