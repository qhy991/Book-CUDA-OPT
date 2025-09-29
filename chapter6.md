# 第6章：Warp-level Primitives（warp级原语）

## 本章大纲

### 6.1 开篇介绍
- Warp-level编程的重要性
- 本章学习目标

### 6.2 Warp通信原语基础
- 6.2.1 Warp架构回顾
- 6.2.2 Shuffle指令详解
- 6.2.3 Vote指令与条件执行
- 6.2.4 Ballot指令与位操作

### 6.3 Cooperative Groups编程模型
- 6.3.1 Cooperative Groups概念
- 6.3.2 不同类型的线程组
- 6.3.3 同步与通信接口

### 6.4 实战案例：高效Reduction算法
- 6.4.1 传统Reduction的性能瓶颈
- 6.4.2 基于Shuffle的Warp-level Reduction
- 6.4.3 多Warp协作的Block-level Reduction
- 6.4.4 性能对比与分析

### 6.5 Warp调度器优化
- 6.5.1 Warp调度机制
- 6.5.2 分支发散与性能影响
- 6.5.3 指令延迟隐藏策略

### 6.6 本章小结
- 关键概念总结
- 最佳实践指南

---

## 6.1 开篇介绍

在CUDA的执行模型中，32个线程组成一个warp，这是GPU硬件调度的最小执行单元。Warp-level primitives（warp级原语）是CUDA提供的一套高效通信和同步机制，允许同一个warp内的线程直接进行数据交换和协作计算，而无需通过shared memory或global memory。

这些原语的核心优势在于：
- **零延迟通信**：warp内线程可以直接交换寄存器数据
- **硬件加速**：由SM硬件直接支持，无需额外的内存访问
- **编程简化**：提供高级抽象，简化复杂的并行算法实现

### 学习目标

通过本章的学习，你将掌握：

1. **Warp通信原语**：深入理解shuffle、vote、ballot等指令的工作原理和使用场景
2. **Cooperative Groups**：掌握现代CUDA的线程组编程模型，实现更灵活的线程协作
3. **高效Reduction算法**：使用warp原语实现比传统方法快2-3倍的reduction操作
4. **调度器优化**：理解warp调度机制，避免分支发散带来的性能损失

### 硬件架构考量

在RTX 4090（Ada Lovelace）和A100（Ampere）架构中，warp原语的性能表现略有差异：

- **RTX 4090**：每个SM有128个CUDA核心，warp调度器优化了游戏和渲染工作负载
- **A100**：每个SM有64个FP32核心，warp原语针对HPC和AI工作负载进行了优化

这些差异将在具体的性能测试中体现出来。

## 6.2 Warp通信原语基础

### 6.2.1 Warp架构回顾

在深入讨论warp原语之前，我们需要回顾一下warp的基本架构。一个warp由32个连续的线程组成，这些线程以SIMT（Single Instruction, Multiple Thread）方式执行：

```
Warp内线程组织：
┌─────────────────────────────────────────────────────────────┐
│ Thread ID:  0   1   2   3   ...  28  29  30  31           │
│ Lane ID:    0   1   2   3   ...  28  29  30  31           │
│                                                             │
│ 所有线程执行相同指令，但操作不同数据                          │
└─────────────────────────────────────────────────────────────┘
```

在warp内部，每个线程被称为一个"lane"，lane ID从0到31。Warp原语允许这些lanes之间直接通信，而无需通过shared memory。

### 6.2.2 Shuffle指令详解

Shuffle指令是最重要的warp原语，允许线程从同一warp中的其他线程读取数据。CUDA提供了四种shuffle变体：

#### __shfl_sync(): 直接交换

```cuda
__device__ int __shfl_sync(unsigned mask, int var, int srcLane, int width = warpSize);
```

允许当前线程从指定的源lane读取数据：

```cuda
__global__ void shuffle_demo() {
    int tid = threadIdx.x;
    int value = tid;  // 每个线程初始化为自己的ID

    // 所有线程从lane 0读取数据
    int result = __shfl_sync(0xffffffff, value, 0);
    // 结果：所有线程的result都为0

    printf("Thread %d: original=%d, after_shuffle=%d\n", tid, value, result);
}
```

#### __shfl_up_sync(): 向上传递

```cuda
__device__ int __shfl_up_sync(unsigned mask, int var, unsigned delta, int width = warpSize);
```

从lane ID较小的线程读取数据：

```cuda
__global__ void shuffle_up_demo() {
    int tid = threadIdx.x;
    int value = tid + 100;  // 线程0->100, 线程1->101, ...

    // 每个线程从前2个位置的线程读取数据
    int result = __shfl_up_sync(0xffffffff, value, 2);

    // 线程0,1: result = value (边界情况)
    // 线程2: result = 100 (从线程0读取)
    // 线程3: result = 101 (从线程1读取)
    // ...

    printf("Thread %d: value=%d, up_result=%d\n", tid, value, result);
}
```

#### __shfl_down_sync(): 向下传递

```cuda
__device__ int __shfl_down_sync(unsigned mask, int var, unsigned delta, int width = warpSize);
```

从lane ID较大的线程读取数据：

```cuda
__global__ void shuffle_down_demo() {
    int tid = threadIdx.x;
    int value = tid + 100;

    // 每个线程从后2个位置的线程读取数据
    int result = __shfl_down_sync(0xffffffff, value, 2);

    // 线程0: result = 102 (从线程2读取)
    // 线程1: result = 103 (从线程3读取)
    // ...
    // 线程30,31: result = value (边界情况)

    printf("Thread %d: value=%d, down_result=%d\n", tid, value, result);
}
```

#### __shfl_xor_sync(): 异或模式

```cuda
__device__ int __shfl_xor_sync(unsigned mask, int var, int laneMask, int width = warpSize);
```

基于异或操作进行数据交换，常用于reduction算法：

```cuda
__global__ void shuffle_xor_demo() {
    int tid = threadIdx.x;
    int value = tid + 1;  // 线程0->1, 线程1->2, ...

    // 相邻线程配对交换数据
    int result = __shfl_xor_sync(0xffffffff, value, 1);

    // 线程0: result = 2 (从线程1读取)
    // 线程1: result = 1 (从线程0读取)
    // 线程2: result = 4 (从线程3读取)
    // 线程3: result = 3 (从线程2读取)
    // ...

    printf("Thread %d: value=%d, xor_result=%d\n", tid, value, result);
}
```

### 6.2.3 Vote指令与条件执行

Vote指令用于在warp内进行条件汇总和同步：

#### __all_sync(): 全体条件检查

```cuda
__device__ int __all_sync(unsigned mask, int predicate);
```

检查warp内所有活跃线程是否都满足条件：

```cuda
__global__ void vote_all_demo(int *data, int threshold) {
    int tid = threadIdx.x;

    // 检查所有线程的数据是否都大于阈值
    bool condition = (data[tid] > threshold);
    bool all_pass = __all_sync(0xffffffff, condition);

    if (all_pass) {
        // 只有当所有线程都满足条件时才执行
        printf("Thread %d: All threads satisfy condition\n", tid);
    }
}
```

#### __any_sync(): 任意条件检查

```cuda
__device__ int __any_sync(unsigned mask, int predicate);
```

检查warp内是否有任何线程满足条件：

```cuda
__global__ void vote_any_demo(int *data, int target) {
    int tid = threadIdx.x;

    // 检查是否有线程找到目标值
    bool found = (data[tid] == target);
    bool any_found = __any_sync(0xffffffff, found);

    if (any_found && found) {
        printf("Thread %d: Found target value at position %d\n", tid, tid);
    }
}
```

### 6.2.4 Ballot指令与位操作

Ballot指令将warp内所有线程的条件结果收集到一个32位整数中：

```cuda
__device__ unsigned __ballot_sync(unsigned mask, int predicate);
```

每个位对应一个lane的条件结果：

```cuda
__global__ void ballot_demo(int *data, int threshold) {
    int tid = threadIdx.x;

    // 检查数据是否大于阈值
    bool condition = (data[tid] > threshold);
    unsigned ballot_result = __ballot_sync(0xffffffff, condition);

    if (tid == 0) {
        // 只有线程0打印结果
        printf("Ballot result: 0x%08x\n", ballot_result);

        // 分析结果
        int count = __popc(ballot_result);  // 计算设置的位数
        printf("Number of threads satisfying condition: %d\n", count);

        // 找到第一个满足条件的线程
        int first_set = __ffs(ballot_result) - 1;  // ffs返回1-based索引
        if (first_set >= 0) {
            printf("First thread satisfying condition: %d\n", first_set);
        }
    }
}
```

### 同步掩码的重要性

所有现代warp原语都需要一个同步掩码参数（mask），用于指定参与操作的线程：

```cuda
// 常用的掩码模式
0xffffffff  // 所有32个线程
0x0000ffff  // 前16个线程（lanes 0-15）
0xffff0000  // 后16个线程（lanes 16-31）
0x55555555  // 偶数线程（0,2,4,...）
0xaaaaaaaa  // 奇数线程（1,3,5,...）
```

这个掩码机制支持子warp操作，提供了更大的灵活性。

## 6.3 Cooperative Groups编程模型

CUDA 9.0引入了Cooperative Groups，这是一个更现代化的线程组编程模型，提供了比传统warp原语更灵活和类型安全的接口。

### 6.3.1 Cooperative Groups概念

Cooperative Groups将线程组织成层次化的协作单元：

```
线程组层次结构：
┌─────────────────────────────────────────┐
│ Grid Level    (所有blocks)               │
│  ├─ Block Level (单个block内的线程)      │
│     ├─ Warp Level (32个线程的warp)       │
│        ├─ Tile Level (子warp组)          │
│           └─ Thread Level (单个线程)     │
└─────────────────────────────────────────┘
```

基本使用示例：

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void cooperative_groups_demo() {
    // 获取不同级别的线程组
    cg::grid_group grid = cg::this_grid();              // 整个grid
    cg::block_group block = cg::this_thread_block();    // 当前block
    cg::coalesced_group warp = cg::coalesced_threads(); // 活跃的线程组

    printf("Thread %d: grid_size=%d, block_size=%d, active_threads=%d\n",
           threadIdx.x, grid.size(), block.size(), warp.size());
}
```
