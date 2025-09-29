# 第1章：CUDA基础回顾与性能分析工具

## 开篇简介

本章将为后续的高级优化技术打下坚实基础。我们将回顾CUDA编程模型的核心概念，深入了解现代GPU架构特征，并掌握专业级性能分析工具的使用方法。通过对比RTX 4090和A100两种不同定位的GPU，建立针对性的优化策略思维。

### 学习目标
- 巩固CUDA编程模型的理论基础，为后续优化做准备
- 熟练使用nvprof、Nsight Systems、Nsight Compute等专业分析工具
- 理解Ada Lovelace与Ampere架构的差异及其对优化策略的影响
- 建立系统化的性能度量方法论

## 1.1 CUDA编程模型回顾

### 1.1.1 线程层次结构

CUDA采用层次化的线程组织模型，从细粒度到粗粒度依次为：

```
Grid
├── Block 0
│   ├── Warp 0 (threads 0-31)
│   ├── Warp 1 (threads 32-63)
│   └── ...
├── Block 1
└── ...
```

每个层次都有其特定的硬件映射和优化考量：

- **Thread**：最小执行单元，映射到CUDA Core
- **Warp**：32个连续线程的组合，是GPU调度的基本单位
- **Block**：共享相同Shared Memory的线程组合，映射到SM
- **Grid**：整个kernel的线程组织

### 1.1.2 内存层次结构

CUDA的内存层次直接影响程序性能，理解各层次的特征至关重要：

| 内存类型 | 访问延迟 | 带宽 | 容量 | 作用域 |
|---------|---------|------|------|--------|
| Register | 1 cycle | 最高 | ~64KB/SM | Thread |
| Shared Memory | ~20 cycles | 很高 | 48-164KB/SM | Block |
| L1 Cache | ~25 cycles | 高 | 128KB/SM | SM |
| L2 Cache | ~200 cycles | 中等 | 6-40MB | Device |
| Global Memory | ~400 cycles | 低 | 24-80GB | Device |

### 1.1.3 执行模型与SIMT

GPU采用SIMT (Single Instruction, Multiple Thread)执行模型：

```
Warp Scheduler
├── Instruction Fetch
├── Operand Collection
├── Execution (32 threads)
└── Result Writeback
```

关键概念：
- **分支分歧**：当warp内线程执行不同分支时，性能下降
- **内存合并**：warp内线程访问连续内存时，带宽利用率最高
- **占用率**：活跃warp数与最大warp数的比值

## 1.2 性能分析工具链

### 1.2.1 工具选择策略

不同阶段的优化需要使用相应的分析工具：

```
性能问题诊断流程:
问题发现 → 系统级分析 → 内核级分析 → 代码级优化

工具对应:
nvprof → Nsight Systems → Nsight Compute → 源码分析
```

### 1.2.2 Nsight Systems - 系统级性能分析

Nsight Systems用于系统级性能分析，重点关注：

**时间线分析**
```bash
# 基本profiling命令
nsys profile --trace=cuda,osrt,nvtx --duration=10 --output=profile ./your_app

# 高级配置
nsys profile \
  --trace=cuda,osrt,nvtx,cublas,cudnn \
  --sample=cpu \
  --cpuctxsw=all \
  --duration=30 \
  ./your_app
```

**关键指标**：
- **Kernel占用率**：GPU计算单元的利用率
- **内存传输效率**：Host-Device传输的overlap程度
- **API调用开销**：CUDA Runtime/Driver API的时间消耗

### 1.2.3 Nsight Compute - 内核级性能分析

Nsight Compute专注于单个kernel的深度分析：

```bash
# 基本内核分析
ncu --set=full --force-overwrite --target-processes=all ./your_app

# 针对特定内核
ncu --kernel-name="matmul_kernel" --launch-skip=100 --launch-count=1 ./your_app

# 内存分析专项
ncu --set=detailed --section=MemoryWorkloadAnalysis ./your_app
```

**核心分析维度**：

1. **计算利用率 (Compute Utilization)**
   - SM利用率：活跃SM数/总SM数
   - Warp利用率：活跃warp数/最大warp数
   - 指令吞吐量：IPC (Instructions Per Cycle)

2. **内存利用率 (Memory Utilization)**
   - 全局内存带宽利用率
   - 共享内存bank冲突率
   - L1/L2缓存命中率

3. **延迟分析 (Latency Analysis)**
   - Warp调度效率
   - 内存延迟隐藏能力
   - 指令流水线停滞原因

## 1.3 GPU架构对比：Ada Lovelace vs Ampere

### 1.3.1 架构规格对比

| 特性 | RTX 4090 (Ada Lovelace) | A100 (Ampere) |
|------|-------------------------|----------------|
| 制程工艺 | TSMC 4nm | TSMC 7nm |
| SM数量 | 128 | 108 |
| CUDA Cores | 16,384 | 6,912 |
| Tensor Cores | 第4代 | 第3代 |
| 显存容量 | 24GB GDDR6X | 40GB HBM2e |
| 显存带宽 | 1008 GB/s | 1555 GB/s |
| 理论算力 (FP32) | 83 TFLOPS | 19.5 TFLOPS |
| Tensor算力 (BF16) | 165 TFLOPS | 312 TFLOPS |

### 1.3.2 架构特征分析

**RTX 4090优势**：
- 更多的CUDA Cores，适合传统并行计算
- 更高的单精度浮点性能
- 更大的L2缓存 (72MB)
- 更先进的制程工艺，能效比更高

**A100优势**：
- 更高的内存带宽，适合内存密集型计算
- 专业级Tensor Core，支持更多数据类型
- 更大的显存容量，支持更大模型
- 支持Multi-Instance GPU (MIG)

### 1.3.3 优化策略差异

基于架构特点，两种GPU需要不同的优化策略：

**4090优化重点**：
```cpp
// 充分利用大量CUDA Core
__global__ void optimized_for_4090() {
    // 1. 增加thread block size
    // 2. 重点优化寄存器使用
    // 3. 利用大L2缓存减少全局内存访问
}
```

**A100优化重点**：
```cpp
// 充分利用Tensor Core和高带宽内存
__global__ void optimized_for_a100() {
    // 1. 使用混合精度计算
    // 2. 优化内存访问模式
    // 3. 利用大显存容量进行批处理
}
```

## 1.4 性能度量指标与基准测试方法

### 1.4.1 核心性能指标

**计算性能指标**：
- **FLOPS** (Floating Point Operations Per Second)
  $$\text{FLOPS} = \frac{\text{总浮点运算数}}{\text{执行时间}}$$

- **算力利用率**
  $$\text{Utilization} = \frac{\text{实际FLOPS}}{\text{理论峰值FLOPS}} \times 100\%$$

**内存性能指标**：
- **带宽利用率**
  $$\text{Memory BW Utilization} = \frac{\text{实际内存吞吐量}}{\text{理论峰值带宽}} \times 100\%$$

- **内存访问效率**
  $$\text{Memory Efficiency} = \frac{\text{有效数据传输量}}{\text{总传输量}} \times 100\%$$

### 1.4.2 Roofline模型分析

Roofline模型是分析程序性能瓶颈的重要工具：

```
Performance (FLOPS)
    │
    │      /────────────── Compute Bound
    │     /
    │    /
    │   /
    │  /
    │ /
    └─────────────────────── Memory Bound
      Arithmetic Intensity (FLOPS/Byte)
```

数学表达式：
$$\text{Performance} = \min(\text{Peak FLOPS}, \text{Bandwidth} \times \text{AI})$$

其中算术强度 (Arithmetic Intensity, AI) 定义为：
$$\text{AI} = \frac{\text{浮点运算数}}{\text{内存访问字节数}}$$

### 1.4.3 基准测试方法论

**微基准测试设计原则**：

1. **隔离变量**：每次只测试一个优化因子
2. **充分预热**：前几次运行用于GPU预热
3. **多次采样**：取中位数或平均值减少噪声
4. **环境控制**：固定GPU频率，关闭动态调频

**标准测试框架**：
```cpp
// 基准测试模板
template<typename Kernel>
float benchmark_kernel(Kernel kernel, int iterations = 100) {
    // 预热阶段
    for(int i = 0; i < 10; i++) {
        kernel();
    }
    cudaDeviceSynchronize();

    // 正式测试
    auto start = std::chrono::high_resolution_clock::now();
    for(int i = 0; i < iterations; i++) {
        kernel();
    }
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    return duration.count() / 1000.0f / iterations; // 返回平均时间(ms)
}
```

**性能回归测试**：
```cpp
// 自动化性能验证
struct PerformanceBenchmark {
    string test_name;
    float baseline_time;
    float tolerance;

    bool validate(float measured_time) {
        float speedup = baseline_time / measured_time;
        return speedup >= (1.0f - tolerance);
    }
};
```

## 本章小结

本章建立了后续优化工作的理论和工具基础：

### 关键概念回顾
1. **CUDA编程模型**：理解线程层次、内存层次和执行模型是优化的前提
2. **分析工具链**：Nsight Systems用于系统级分析，Nsight Compute用于内核级优化
3. **架构差异**：4090适合计算密集型任务，A100适合内存密集和AI工作负载
4. **性能度量**：建立科学的基准测试方法，使用Roofline模型指导优化方向

### 核心公式总结
- 算力利用率：$\text{Utilization} = \frac{\text{实际FLOPS}}{\text{理论峰值FLOPS}}$
- 算术强度：$\text{AI} = \frac{\text{浮点运算数}}{\text{内存访问字节数}}$
- Roofline性能：$\text{Performance} = \min(\text{Peak FLOPS}, \text{Bandwidth} \times \text{AI})$

### 优化决策树
```
性能问题
├── 低GPU利用率 → 增加并行度，优化kernel启动配置
├── 内存带宽瓶颈 → 优化访问模式，使用共享内存
├── 计算瓶颈 → 算法优化，使用Tensor Core
└── 分支分歧 → 重构控制流，使用warp级原语
```

下一章我们将深入学习Memory Coalescing技术，这是CUDA优化中最基础也是最重要的技术之一。