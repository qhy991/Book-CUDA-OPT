# 第4章：Tiling/Blocking（分块算法）

分块算法是高性能计算中最重要的优化技术之一，通过将大问题分解为较小的子问题来充分利用GPU内存层次结构。本章将深入探讨分块算法的数学基础、实现策略以及在不同GPU架构上的性能优化技巧。

分块算法的核心思想是将计算任务划分为适合GPU内存层次的小块，使数据能够有效地驻留在高速缓存中，从而显著提升内存访问效率。对于matrix multiplication、convolution等计算密集型算子，合理的分块策略往往能带来3-10倍的性能提升。

### 学习目标

通过本章学习，您将掌握：

1. **理论基础**：深入理解分块算法的数学原理和Cache局部性优化机制
2. **实践技能**：能够设计和实现高效的分块矩阵乘法CUDA内核
3. **调优能力**：掌握针对RTX 4090和A100等不同架构的块大小优化策略
4. **性能分析**：学会使用Nsight工具分析分块算法的内存访问模式和计算效率

### 性能期望

在完成本章学习后，您将能够实现：
- 相比朴素实现3-5倍的矩阵乘法性能提升
- 90%以上的理论内存带宽利用率
- 在RTX 4090上达到15+ TFLOPS的单精度计算性能

## 章节大纲

### 4.1 引言与学习目标
- 分块算法的核心思想
- Cache层次结构与数据局部性
- 本章学习目标与性能期望

### 4.2 分块算法的数学基础
- 矩阵分块的数学原理
- 分块大小与内存层次的关系
- 计算复杂度分析

### 4.3 Cache局部性优化原理
- 时间局部性与空间局部性
- GPU内存层次结构
- 缓存命中率与性能关系

### 4.4 矩阵乘法分块实现
- 朴素矩阵乘法的内存访问问题
- 基础分块算法实现
- 二维分块优化
- Shared Memory优化版本

### 4.5 块大小调优策略
- 理论最优块大小计算
- 实验验证与性能测试
- 不同GPU架构的最优配置
- 自适应块大小选择

### 4.6 高级分块技术
- 三维分块算法
- 混合精度分块
- 流水线分块处理

### 4.7 性能分析与对比
- RTX 4090 vs A100性能测试
- 内存带宽利用率分析
- 计算效率评估

### 4.8 本章小结
- 关键概念总结
- 性能优化规律
- 实际应用指南

---

## 4.2 分块算法的数学基础

### 4.2.1 矩阵分块的数学原理

分块算法的数学基础源于矩阵分块运算的性质。对于矩阵乘法 $C = A \times B$，其中 $A \in \mathbb{R}^{M \times K}$，$B \in \mathbb{R}^{K \times N}$，$C \in \mathbb{R}^{M \times N}$，我们可以将矩阵分解为子块：

$$A = \begin{pmatrix}
A_{11} & A_{12} & \cdots & A_{1p} \\
A_{21} & A_{22} & \cdots & A_{2p} \\
\vdots & \vdots & \ddots & \vdots \\
A_{q1} & A_{q2} & \cdots & A_{qp}
\end{pmatrix}, \quad
B = \begin{pmatrix}
B_{11} & B_{12} & \cdots & B_{1r} \\
B_{21} & B_{22} & \cdots & B_{2r} \\
\vdots & \vdots & \ddots & \vdots \\
B_{p1} & B_{p2} & \cdots & B_{pr}
\end{pmatrix}$$

则分块矩阵乘法可以表示为：

$$C_{ij} = \sum_{k=1}^{p} A_{ik} \times B_{kj}$$

这种分块方式的关键优势在于：

1. **局部性增强**：每个子块的计算只涉及有限的数据，提高了缓存命中率
2. **并行性提升**：不同的块可以并行计算
3. **内存访问优化**：减少了对全局内存的随机访问

### 4.2.2 分块大小与内存层次的关系

GPU内存层次结构如下图所示：

```
寄存器文件 (Registers)     │  ~1 cycle   │ 256KB/SM
   ↓
共享内存 (Shared Memory)   │  ~5 cycles  │ 48-164KB/SM
   ↓
L1缓存 (L1 Cache)         │  ~25 cycles │ 128KB/SM
   ↓
L2缓存 (L2 Cache)         │  ~200 cycles│ 6-40MB
   ↓
全局内存 (Global Memory)   │  ~500 cycles│ 24-40GB
```

最优的块大小需要满足以下约束：

**共享内存约束**：
$$\text{BlockSize}^2 \times \text{sizeof(element)} \times 2 \leq \text{SharedMemorySize}$$

对于单精度浮点数：
- RTX 4090: $\text{BlockSize} \leq \sqrt{100KB / 8} = 112$
- A100: $\text{BlockSize} \leq \sqrt{164KB / 8} = 143$

**寄存器压力约束**：
每个线程的寄存器使用量不应超过：
$$\text{RegistersPerThread} \leq \frac{65536}{\text{ThreadsPerBlock}}$$

### 4.2.3 计算复杂度分析

对于 $M \times N \times K$ 的矩阵乘法，使用块大小 $B$ 的分块算法：

**算术强度 (Arithmetic Intensity)**：
$$AI = \frac{2MNK}{4(MK + KN + MN)} \text{ ops/byte}$$

**数据重用次数**：
- A矩阵的每个元素被重用 $N/B$ 次
- B矩阵的每个元素被重用 $M/B$ 次
- 总数据重用比例：$\frac{2MNK}{4(MK/\alpha + KN/\beta + MN)}$

其中 $\alpha = N/B$，$\beta = M/B$ 是重用因子。

**理论性能上界**：
$$\text{Peak Performance} = \min\left(\text{Compute Bound}, \text{Memory Bound}\right)$$

其中：
- Compute Bound: $\text{GPU Peak FLOPS}$
- Memory Bound: $\text{Memory Bandwidth} \times \text{Arithmetic Intensity}$

---

## 4.3 Cache局部性优化原理

### 4.3.1 时间局部性与空间局部性

**时间局部性 (Temporal Locality)**：
如果一个内存位置在某个时刻被访问，那么它很可能在不久的将来再次被访问。在矩阵乘法中，这体现为：

```cpp
// 时间局部性示例：C[i][j] 被多次访问
for (int k = 0; k < K; k++) {
    C[i][j] += A[i][k] * B[k][j];  // C[i][j] 被重复访问
}
```

**空间局部性 (Spatial Locality)**：
如果一个内存位置被访问，那么它附近的内存位置很可能也会被访问。这是因为GPU以缓存线为单位进行内存传输（通常为128字节）。

```
内存访问模式：
Sequential:  [0][1][2][3][4][5][6][7]  ← 良好的空间局部性
Strided:     [0]   [2]   [4]   [6]     ← 较差的空间局部性
Random:      [3][0][7][1][5][2][4][6]  ← 无空间局部性
```

### 4.3.2 GPU内存层次结构特性

**L1 Cache特性**：
- 容量：128KB/SM (RTX 4090), 128KB/SM (A100)
- 缓存线大小：128字节
- 关联度：4路组相关
- 替换策略：LRU (Least Recently Used)

**L2 Cache特性**：
- 容量：6MB (RTX 4090), 40MB (A100)
- 缓存线大小：128字节
- 关联度：16路组相关
- 共享范围：全芯片共享

**共享内存特性**：
- 容量：100KB (RTX 4090), 164KB (A100)
- 访问延迟：~5个时钟周期
- 带宽：~19TB/s (理论峰值)
- Bank数量：32个，每个Bank宽度32位

### 4.3.3 缓存命中率与性能关系

缓存命中率对性能的影响可以用以下模型描述：

$$T_{avg} = H \times T_{hit} + (1-H) \times T_{miss}$$

其中：
- $H$：缓存命中率
- $T_{hit}$：缓存命中时的访问时间
- $T_{miss}$：缓存未命中时的访问时间

对于不同内存层次：

| 内存层次 | 命中时间 | 未命中惩罚 | 带宽 |
|---------|----------|------------|------|
| L1 Cache | 25 cycles | 200 cycles | ~4TB/s |
| L2 Cache | 200 cycles | 500 cycles | ~2TB/s |
| Global Memory | 500 cycles | - | ~1TB/s |

**性能影响量化**：
假设L1缓存命中率从50%提升到90%：
- 原始平均访问时间：$0.5 \times 25 + 0.5 \times 200 = 112.5$ cycles
- 优化后平均访问时间：$0.9 \times 25 + 0.1 \times 200 = 42.5$ cycles
- 性能提升：$112.5 / 42.5 = 2.65\times$

### 4.3.4 分块算法的局部性优化机制

分块算法通过以下机制增强数据局部性：

**1. 数据重用最大化**：
```cpp
// 朴素算法：每个元素只使用一次
C[i][j] += A[i][k] * B[k][j];

// 分块算法：块内元素被重复使用
for (int kk = 0; kk < K; kk += BLOCK_SIZE) {
    // 加载 A_block 和 B_block 到共享内存
    // 块内的 BLOCK_SIZE × BLOCK_SIZE 次乘法重用这些数据
}
```

**2. 访问模式规律化**：
```
朴素访问模式：
A: [row-wise] → 良好的空间局部性
B: [column-wise] → 差的空间局部性（跨步访问）

分块访问模式：
A_block: [连续块] → 优秀的空间局部性
B_block: [连续块] → 优秀的空间局部性
```

**3. 工作集大小控制**：
分块算法将工作集大小限制在缓存容量范围内：
$$\text{Working Set Size} = 2 \times \text{BLOCK\_SIZE}^2 \times \text{sizeof(float)} \leq \text{Cache Size}$$