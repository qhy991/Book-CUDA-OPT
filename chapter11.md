# 第11章：矩阵乘法深度优化

## 章节概览

矩阵乘法（GEMM, General Matrix Multiply）是深度学习和科学计算中最核心的操作之一。本章将深入探讨如何从零开始实现高性能的CUDA矩阵乘法内核，从朴素的实现逐步优化到接近cuBLAS的性能水平。

### 学习目标
- 理解GEMM算法的数学基础和计算复杂度
- 掌握从朴素实现到高度优化的完整优化路径
- 实现多层次的性能优化：内存访问、计算效率、指令并行
- 对比RTX 4090和A100在矩阵乘法性能上的差异
- 理解现代GPU上GEMM性能瓶颈和优化策略

## 章节大纲

### 11.1 GEMM算法基础
- 数学定义与计算复杂度分析
- 内存访问模式与带宽需求
- GPU并行化策略

### 11.2 朴素CUDA实现
- 基础的thread-per-element实现
- 性能分析与瓶颈识别
- 初步优化思路

### 11.3 分块算法优化
- Shared Memory分块策略
- 分块大小的选择原则
- Cache局部性优化

### 11.4 寄存器分块优化
- 寄存器重用策略
- 计算与内存访问的重叠
- 展开循环与指令并行

### 11.5 高级优化技术
- 向量化内存访问
- 双缓冲与流水线
- Warp级别的协作优化

### 11.6 性能分析与对比
- RTX 4090 vs A100性能对比
- 与cuBLAS性能基准比较
- 不同矩阵规模下的性能特征

### 11.7 实际应用与调优
- LLM推理中的GEMM优化
- 混合精度实现
- 生产环境部署considerations

---

## 11.1 GEMM算法基础

### 数学定义与计算复杂度

矩阵乘法运算定义为：给定两个矩阵 $A \in \mathbb{R}^{M \times K}$ 和 $B \in \mathbb{R}^{K \times N}$，计算矩阵 $C \in \mathbb{R}^{M \times N}$：

$$C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} \cdot B_{k,j}$$

其中 $i \in [0, M-1]$，$j \in [0, N-1]$。

**计算复杂度分析**：
- 浮点运算次数：$2 \times M \times N \times K$ FLOPs
- 内存访问量：$(M \times K + K \times N + M \times N) \times sizeof(float)$ 字节
- 算术强度：$\frac{2MNK}{(MK + KN + MN) \times 4} = \frac{2K}{(K/N + K/M + 1) \times 4}$

对于方阵乘法（$M = N = K$），算术强度约为 $\frac{N}{6}$，这意味着矩阵规模越大，计算密度越高，更容易达到GPU的峰值性能。

### GPU并行化策略

GPU上的GEMM并行化需要考虑以下层次：

```
Grid级别：   将整个矩阵C分配给多个thread blocks
Block级别：  每个block负责C的一个子矩阵（通常32x32或64x64）
Warp级别：   32个thread协作计算子矩阵的不同部分
Thread级别： 每个thread计算C的一个或多个元素
```

**内存访问模式分析**：

对于计算 $C_{i,j}$，需要访问：
- 矩阵A的第i行：$A_{i,0}, A_{i,1}, ..., A_{i,K-1}$
- 矩阵B的第j列：$B_{0,j}, B_{1,j}, ..., B_{K-1,j}$

朴素实现中，每计算一个 $C_{i,j}$ 需要 $2K$ 次全局内存访问，而理想情况下应该重用已加载的数据。

### RTX 4090 vs A100架构特点

| 特性 | RTX 4090 | A100 |
|------|----------|------|
| CUDA Cores | 16384 | 6912 |
| 内存带宽 | 1008 GB/s | 1935 GB/s |
| 共享内存/SM | 100 KB | 164 KB |
| 寄存器文件/SM | 256 KB | 256 KB |
| Tensor Cores | 第4代 | 第3代 |
| 峰值FP32性能 | ~83 TFLOPs | ~19.5 TFLOPs |

**优化策略差异**：
- RTX 4090：计算单元多，更适合细粒度并行和寄存器优化
- A100：内存带宽大，更适合内存密集型优化和Tensor Core加速

## 11.2 朴素CUDA实现

### 基础的Thread-per-Element实现

最直接的GEMM并行化方法是让每个线程计算结果矩阵C的一个元素：

```cuda
__global__ void gemm_naive(
    float* A, float* B, float* C,
    int M, int N, int K
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 启动配置
dim3 blockSize(16, 16);  // 256 threads per block
dim3 gridSize((N + blockSize.x - 1) / blockSize.x,
              (M + blockSize.y - 1) / blockSize.y);
gemm_naive<<<gridSize, blockSize>>>(A, B, C, M, N, K);
```

### 性能分析

这个朴素实现存在严重的性能问题：

**内存访问效率低下**：
- 每个线程独立访问A和B，没有数据重用
- 对矩阵B的访问是列优先的，导致非连续内存访问
- 全局内存带宽利用率极低（通常<5%）

**性能测试代码**：

```cuda
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <chrono>

float benchmark_gemm_naive(int M, int N, int K, int iterations = 100) {
    // 分配内存
    float *d_A, *d_B, *d_C;
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_B, bytes_B);
    cudaMalloc(&d_C, bytes_C);

    // 初始化数据（省略）

    // 预热
    dim3 blockSize(16, 16);
    dim3 gridSize((N + 15) / 16, (M + 15) / 16);
    gemm_naive<<<gridSize, blockSize>>>(d_A, d_B, d_C, M, N, K);

    // 性能测试
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++) {
        gemm_naive<<<gridSize, blockSize>>>(d_A, d_B, d_C, M, N, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // 计算性能指标
    long long flops = 2LL * M * N * K * iterations;
    float gflops = (flops / 1e9) / (milliseconds / 1000.0f);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return gflops;
}
```

### 性能瓶颈识别

使用Nsight Compute分析朴素实现：

```bash
ncu --metrics gpu__time_duration.avg,\
               smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
               smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
    ./gemm_naive 1024 1024 1024
```

**典型性能结果**（1024x1024矩阵）：
- RTX 4090: ~50 GFLOPS (峰值性能的0.6%)
- A100: ~30 GFLOPS (峰值性能的1.5%)
- 内存合并效率: ~12%
- 计算利用率: ~5%

**瓶颈分析**：
1. **内存访问模式**: 对B矩阵的列访问导致缓存miss率高
2. **数据重用不足**: 每个A和B元素被多次从全局内存读取
3. **线程发散**: 边界检查导致warp内线程执行不一致

### 初步优化思路

基于瓶颈分析，我们需要：

1. **提高数据重用**: 使用共享内存缓存频繁访问的数据
2. **优化内存访问模式**: 确保连续内存访问以提高缓存效率
3. **增加每线程工作量**: 分摊内存访问开销
4. **减少线程发散**: 优化边界处理逻辑

下一节将介绍分块算法来解决这些问题。

*本章内容将通过完整的代码实现和详细的性能分析，展示GEMM优化的完整过程。*