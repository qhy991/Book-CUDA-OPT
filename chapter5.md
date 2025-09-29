# 第5章：Register Blocking（寄存器分块）

寄存器分块是CUDA内核优化中最为精细和关键的技术之一。相比共享内存和全局内存，寄存器具有最高的访问速度和最低的延迟，但其容量极其有限。本章深入探讨如何通过寄存器分块技术最大化数据重用，减少内存访问，从而实现极致的计算性能。我们将从GPU寄存器架构的底层原理出发，结合高性能GEMM内核的实战案例，掌握寄存器优化的核心策略和分析方法。

## 学习目标

通过本章学习，您将能够：

- 深入理解GPU寄存器文件的架构特征和性能瓶颈
- 掌握寄存器重用的核心策略和循环阻塞技术
- 实现高效的寄存器分块GEMM算法，达到接近峰值性能
- 使用专业工具分析寄存器压力，平衡占用率与性能
- 针对不同GPU架构制定最优的寄存器优化策略

## 5.1 寄存器文件架构与优化原理

### 5.1.1 GPU寄存器文件架构

现代GPU采用分层的寄存器文件架构，每个SM（Streaming Multiprocessor）拥有独立的寄存器文件。理解这一架构对优化寄存器使用至关重要。

**RTX 4090（Ada Lovelace架构）规格：**
```
每个SM寄存器数量：65,536个32位寄存器
SM数量：128个
总寄存器容量：8,388,608个32位寄存器
每个线程最大寄存器：255个
每个线程块最大寄存器：65,536个
```

**A100（Ampere架构）规格：**
```
每个SM寄存器数量：65,536个32位寄存器
SM数量：108个
总寄存器容量：7,077,888个32位寄存器
每个线程最大寄存器：255个
每个线程块最大寄存器：65,536个
```

寄存器文件的物理结构可以抽象为：

```
SM寄存器文件结构:
┌─────────────────────────────────────┐
│        Register File Bank 0        │ ← 支持并发读写
├─────────────────────────────────────┤
│        Register File Bank 1        │ ← 32个独立Bank
├─────────────────────────────────────┤
│              ...                   │
├─────────────────────────────────────┤
│        Register File Bank 31       │
└─────────────────────────────────────┘
              ↕
      Warp Scheduler
              ↕
┌─────────────────────────────────────┐
│         CUDA Cores                 │
│    (执行单元，ALU/FPU)              │
└─────────────────────────────────────┘
```

### 5.1.2 寄存器分配与调度机制

GPU寄存器分配遵循以下原则：

**1. 静态分配**
编译时确定每个线程的寄存器需求量，运行时无法动态调整：

$$\text{Thread Registers} = \text{Compiler Analysis} + \text{Spill Handling}$$

**2. 占用率计算**
SM上的活跃warp数量受寄存器限制：

$$\text{Active Warps} = \min\left(\frac{\text{Total Registers}}{\text{Registers per Thread} \times 32}, \text{Max Warps per SM}\right)$$

对于RTX 4090：
$$\text{Active Warps} = \min\left(\frac{65536}{\text{regs\_per\_thread} \times 32}, 48\right)$$

**3. 寄存器压力阈值**

不同寄存器使用量对应的理论最大占用率：

| 每线程寄存器数 | RTX 4090最大占用率 | A100最大占用率 | 活跃Warp数 |
|----------------|-------------------|----------------|------------|
| 32             | 100%             | 100%           | 48/48      |
| 64             | 100%             | 100%           | 32/48      |
| 96             | 66.7%            | 66.7%          | 21/48      |
| 128            | 50%              | 50%            | 16/48      |
| 160            | 40%              | 40%            | 12/48      |
| 192            | 33.3%            | 33.3%          | 10/48      |
| 255            | 25%              | 25%            | 8/48       |

### 5.1.3 寄存器访问性能特征

寄存器访问的性能特征：

**延迟特性：**
- 寄存器读写延迟：1-2个时钟周期
- 无bank conflict（与共享内存不同）
- 支持广播读取（一个值同时读给多个执行单元）

**带宽特性：**
- 每个时钟周期每个warp可执行多条寄存器操作
- 限制因素：指令发射带宽，而非寄存器带宽

**Cache层级比较：**

```
访问延迟对比（以时钟周期计）:
寄存器    : 1-2   cycles  ████
L1 Cache  : 20-40 cycles  ████████████████████
共享内存   : 20-40 cycles  ████████████████████
L2 Cache  : 200   cycles  ████████████████████████████████████████████████████
全局内存   : 400+  cycles  ████████████████████████████████████████████████████████████████████████████████████████████████████████
```

### 5.1.4 寄存器Spilling机制

当线程需要的寄存器数量超过可用数量时，编译器会将部分数据"溢出"到本地内存：

**Spilling成本分析：**
```cuda
// 高寄存器压力代码示例
__global__ void high_register_pressure() {
    float reg[100];  // 可能触发spilling
    // 大量局部变量和复杂计算
    for (int i = 0; i < 100; ++i) {
        reg[i] = expensive_computation(i);
    }
}
```

Spilling的性能影响：
- 本地内存访问延迟：~400个时钟周期
- 与全局内存相同的延迟特征
- 严重影响整体性能

**Spilling检测方法：**
```bash
# 编译时显示寄存器使用情况
nvcc -Xptxas -v kernel.cu
# 输出示例：
# ptxas info : Used 48 registers, 376 bytes cmem[0]
# ptxas info : Function properties for _Z10my_kernelv
#     0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
```

## 5.2 寄存器重用策略

### 5.2.1 数据重用模式分析

寄存器分块的核心思想是通过精心设计的数据重用模式，最大化每个数据元素在寄存器中的使用次数。

**重用类型分类：**

**1. 时间重用（Temporal Reuse）**
同一数据在不同时间被多次访问：

```cuda
// 时间重用示例：累加器模式
__global__ void temporal_reuse_example(float* A, float* result) {
    float accumulator = 0.0f;  // 寄存器中高频重用
    for (int i = 0; i < N; ++i) {
        accumulator += A[i];   // accumulator被反复使用
    }
    result[threadIdx.x] = accumulator;
}
```

**2. 空间重用（Spatial Reuse）**
相邻数据元素在同一时间被不同计算使用：

```cuda
// 空间重用示例：滑动窗口
__global__ void spatial_reuse_example(float* input, float* output) {
    int idx = threadIdx.x;
    float reg[3];  // 寄存器缓存相邻元素

    reg[0] = input[idx-1];
    reg[1] = input[idx];
    reg[2] = input[idx+1];

    // 三个数据同时参与计算
    output[idx] = 0.25f * reg[0] + 0.5f * reg[1] + 0.25f * reg[2];
}
```

### 5.2.2 循环阻塞与寄存器复用

循环阻塞是实现寄存器重用的主要技术，通过将大循环分解为小的寄存器友好的块：

**一维循环阻塞：**

```cuda
// 原始代码：寄存器重用有限
__global__ void naive_saxpy(float* x, float* y, float a, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];  // 每个元素只使用一次
    }
}

// 优化代码：寄存器阻塞
__global__ void blocked_saxpy(float* x, float* y, float a, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int BLOCK_SIZE = 4;  // 寄存器块大小

    float reg_x[BLOCK_SIZE];   // 寄存器数组
    float reg_y[BLOCK_SIZE];

    // 一次加载多个元素到寄存器
    #pragma unroll
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        if (idx + i * blockDim.x < n) {
            reg_x[i] = x[idx + i * blockDim.x];
            reg_y[i] = y[idx + i * blockDim.x];
        }
    }

    // 寄存器中计算
    #pragma unroll
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        reg_y[i] = a * reg_x[i] + reg_y[i];
    }

    // 写回结果
    #pragma unroll
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        if (idx + i * blockDim.x < n) {
            y[idx + i * blockDim.x] = reg_y[i];
        }
    }
}
```

**性能提升分析：**

原始版本内存访问：
- 每个元素：2次读取 + 1次写入 = 3次内存访问
- 总内存访问：$3N$次

寄存器阻塞版本：
- 每4个元素：2次读取 + 1次写入 = 3次内存访问
- 内存访问效率提升：向量化加载
- 指令级并行提升：循环展开

### 5.2.3 多维循环阻塞策略

对于多维数据访问模式，需要更复杂的阻塞策略：

**二维阻塞示例：矩阵元素wise操作**

```cuda
// 2D寄存器阻塞：矩阵加法
template<int TILE_M, int TILE_N>
__global__ void register_blocked_matrix_add(
    float* A, float* B, float* C, int M, int N) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float reg_A[TILE_M][TILE_N];
    float reg_B[TILE_M][TILE_N];
    float reg_C[TILE_M][TILE_N];

    // 加载数据到寄存器块
    #pragma unroll
    for (int i = 0; i < TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < TILE_N; ++j) {
            int global_row = row + i * blockDim.y;
            int global_col = col + j * blockDim.x;

            if (global_row < M && global_col < N) {
                int idx = global_row * N + global_col;
                reg_A[i][j] = A[idx];
                reg_B[i][j] = B[idx];
            }
        }
    }

    // 寄存器中计算
    #pragma unroll
    for (int i = 0; i < TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < TILE_N; ++j) {
            reg_C[i][j] = reg_A[i][j] + reg_B[i][j];
        }
    }

    // 写回结果
    #pragma unroll
    for (int i = 0; i < TILE_M; ++i) {
        #pragma unroll
        for (int j = 0; j < TILE_N; ++j) {
            int global_row = row + i * blockDim.y;
            int global_col = col + j * blockDim.x;

            if (global_row < M && global_col < N) {
                C[global_row * N + global_col] = reg_C[i][j];
            }
        }
    }
}
```
