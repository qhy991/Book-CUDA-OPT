# 第10章：Persistent Threads（持久化线程）

## 开篇

持久化线程模型是GPU计算中一种高级的任务调度策略，它突破了传统CUDA编程中"一个线程处理一个数据元素"的限制。通过让线程持续运行并动态获取任务，这种模型能够有效应对负载不均衡、任务数量不确定等复杂场景，在现代AI推理和图形渲染中发挥重要作用。

本章将深入探讨持久化线程的设计原理、实现策略和性能优化，帮助读者掌握这一强大的并行编程范式。通过详细的代码实例和性能分析，我们将展示如何在RTX 4090和A100两种不同架构上实现高效的动态负载均衡系统。

### 学习目标

1. **理解持久化线程模型的核心概念**：掌握与传统线程模型的根本差异
2. **掌握任务队列设计**：学会实现无锁队列和工作窃取算法
3. **实现动态负载均衡**：构建实际可用的持久化线程系统
4. **优化调度性能**：针对不同GPU架构进行性能调优
5. **分析架构差异**：对比RTX 4090和A100的调度特性

## 持久化线程模型原理

### 传统CUDA线程模型vs持久化线程模型

传统的CUDA编程模型遵循SPMD (Single Program, Multiple Data) 范式，每个线程被分配固定的数据处理任务：

```
传统模型：
Thread 0: Process data[0]
Thread 1: Process data[1]
Thread 2: Process data[2]
...
Thread N: Process data[N]
```

这种模型存在明显局限性：

1. **负载不均衡**：当任务复杂度差异较大时，部分线程提前完成，造成资源浪费
2. **任务数量固定**：无法动态调整任务分配
3. **缺乏灵活性**：难以处理递归、不规则数据结构等复杂场景

持久化线程模型采用不同的策略：

```
持久化模型：
Thread Pool: [T0, T1, T2, ..., TN]
Task Queue:  [Task1, Task2, Task3, ...]

All threads continuously:
1. Fetch task from queue
2. Process task
3. Return to step 1
```

### 核心设计原则

持久化线程模型基于以下关键原则：

#### 1. 线程生命周期管理

```
线程状态转换图：
┌─────────┐    启动     ┌─────────┐    获取任务   ┌─────────┐
│  空闲   │ ────────→  │  活跃   │ ────────→   │ 执行任务 │
│ (Idle)  │            │(Active) │             │(Working) │
└─────────┘            └─────────┘             └─────────┘
     ↑                      ↑                       │
     │                      │        完成任务        │
     └──────────────────────┴───────────────────────┘
```

#### 2. 任务粒度设计

任务粒度直接影响系统性能，需要在以下因素间平衡：

- **任务获取开销**：$T_{fetch}$
- **任务执行时间**：$T_{exec}$
- **负载均衡效果**：$\sigma_{load}$

最优粒度满足：$T_{exec} >> T_{fetch}$ 且 $\sigma_{load}$ 最小

#### 3. 内存一致性保证

持久化线程涉及多线程并发访问共享数据结构，需要仔细设计内存屏障：

```cuda
// 内存一致性级别
__device__ volatile int task_counter;     // 全局可见
__shared__ int local_task_buffer[256];    // 共享内存缓存
register int thread_local_state;         // 线程私有状态
```

## 任务队列与工作窃取算法

### 无锁任务队列设计

高效的任务队列是持久化线程系统的核心。我们采用无锁环形队列设计：

```cuda
// 无锁环形队列结构
struct LockFreeQueue {
    volatile unsigned int head;     // 队列头指针
    volatile unsigned int tail;     // 队列尾指针
    unsigned int capacity;          // 队列容量
    volatile int* tasks;           // 任务数组

    __device__ __forceinline__ bool enqueue(int task) {
        unsigned int current_tail = tail;
        unsigned int next_tail = (current_tail + 1) % capacity;

        // 检查队列是否已满
        if (next_tail == head) return false;

        // 原子写入任务
        tasks[current_tail] = task;
        __threadfence();  // 确保写入可见性

        // 原子更新尾指针
        tail = next_tail;
        return true;
    }

    __device__ __forceinline__ bool dequeue(int& task) {
        unsigned int current_head = head;

        // 检查队列是否为空
        if (current_head == tail) return false;

        // 原子读取任务
        task = tasks[current_head];
        __threadfence();  // 确保读取完成

        // 原子更新头指针
        head = (current_head + 1) % capacity;
        return true;
    }
};
```

### 工作窃取算法实现

工作窃取算法允许空闲线程从忙碌线程的任务队列中"窃取"任务，实现动态负载均衡：

```cuda
__device__ LockFreeQueue* thread_queues;  // 每个线程的私有队列
__device__ LockFreeQueue global_queue;    // 全局任务队列

__device__ bool steal_work(int& task) {
    int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = gridDim.x * blockDim.x;

    // 随机选择窃取目标，避免热点
    unsigned int seed = thread_id ^ clock();

    for (int attempts = 0; attempts < num_threads; attempts++) {
        // 线性同余生成器
        seed = (1103515245 * seed + 12345) & 0x7fffffff;
        int target = seed % num_threads;

        if (target != thread_id) {
            if (thread_queues[target].dequeue(task)) {
                return true;  // 成功窃取任务
            }
        }
    }

    // 最后尝试全局队列
    return global_queue.dequeue(task);
}
```

### 性能优化策略

#### 1. 缓存局部性优化

```cuda
// 使用共享内存作为L1缓存
__shared__ int task_cache[WARP_SIZE];
__shared__ volatile int cache_size;

__device__ bool fetch_batch_tasks(int* local_tasks, int batch_size) {
    int lane_id = threadIdx.x % WARP_SIZE;

    if (lane_id == 0) {
        // 批量获取任务到共享内存
        cache_size = 0;
        for (int i = 0; i < batch_size; i++) {
            int task;
            if (global_queue.dequeue(task)) {
                task_cache[cache_size++] = task;
            } else break;
        }
    }
    __syncwarp();

    // 分发任务给warp内线程
    if (lane_id < cache_size) {
        local_tasks[0] = task_cache[lane_id];
        return true;
    }
    return false;
}
```

#### 2. 竞争检测与退避

```cuda
__device__ int backoff_delay = 1;
__device__ const int MAX_BACKOFF = 64;

__device__ bool adaptive_dequeue(int& task) {
    if (global_queue.dequeue(task)) {
        backoff_delay = 1;  // 重置退避
        return true;
    }

    // 指数退避，减少竞争
    for (int i = 0; i < backoff_delay; i++) {
        __nanosleep(100);  // 短暂休眠
    }

    backoff_delay = min(backoff_delay * 2, MAX_BACKOFF);
    return false;
}
```

## 实战案例：动态负载均衡

接下来我们将实现一个完整的动态负载均衡系统，处理不规则的任务分布场景。这个案例模拟了AI推理中的动态批处理问题，其中不同样本的处理复杂度差异很大。

### 问题定义

假设我们需要处理N个任务，每个任务的计算复杂度遵循对数正态分布：

$$\text{complexity}_i \sim \log\mathcal{N}(\mu, \sigma^2)$$

其中 $\mu = 3.0, \sigma = 1.5$，导致任务执行时间在10μs到10ms之间变化。

### 完整实现代码

```cuda
#include <cuda_runtime.h>
#include <curand_kernel.h>

// 配置参数
#define MAX_TASKS 1000000
#define QUEUE_SIZE 1024
#define BLOCK_SIZE 256
#define GRID_SIZE 64

// 任务结构定义
struct Task {
    int task_id;
    int complexity;  // 任务复杂度
    float* data;     // 任务数据指针
    float* result;   // 结果存储
};

// 全局任务队列
__device__ LockFreeQueue task_queue;
__device__ Task* task_pool;
__device__ volatile int completed_tasks;
__device__ volatile bool shutdown_flag;

// 持久化线程核心函数
__global__ void persistent_worker_kernel() {
    int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    int local_completed = 0;

    // 初始化随机数生成器
    curandState rng_state;
    curand_init(thread_id, 0, 0, &rng_state);

    while (!shutdown_flag) {
        Task task;
        bool got_task = false;

        // 尝试获取任务
        if (task_queue.dequeue(task.task_id)) {
            task = task_pool[task.task_id];
            got_task = true;
        } else {
            // 尝试工作窃取
            got_task = steal_work(task.task_id);
            if (got_task) {
                task = task_pool[task.task_id];
            }
        }

        if (got_task) {
            // 执行任务
            process_task(task, &rng_state);
            local_completed++;

            // 周期性更新全局计数器
            if (local_completed % 16 == 0) {
                atomicAdd((int*)&completed_tasks, 16);
            }
        } else {
            // 没有任务时短暂休眠
            __nanosleep(1000);
        }
    }

    // 最终更新剩余计数
    atomicAdd((int*)&completed_tasks, local_completed % 16);
}

// 任务处理函数
__device__ void process_task(const Task& task, curandState* rng_state) {
    // 模拟可变复杂度计算
    float accumulator = 0.0f;

    for (int i = 0; i < task.complexity; i++) {
        // 复杂的数学运算模拟
        float x = curand_uniform(rng_state);
        accumulator += __logf(x + 1e-7f) * __sinf(x * 3.14159f);

        // 内存访问模拟
        if (i % 32 == 0 && task.data) {
            accumulator += task.data[i % 1024];
        }
    }

    // 存储结果
    if (task.result) {
        *task.result = accumulator;
    }
}

// CPU端控制函数
void run_persistent_threads_benchmark() {
    // 分配GPU内存
    Task* h_tasks = new Task[MAX_TASKS];
    Task* d_task_pool;
    LockFreeQueue* d_queue;

    cudaMalloc(&d_task_pool, MAX_TASKS * sizeof(Task));
    cudaMalloc(&d_queue, sizeof(LockFreeQueue));

    // 初始化任务
    initialize_tasks(h_tasks, MAX_TASKS);
    cudaMemcpy(d_task_pool, h_tasks, MAX_TASKS * sizeof(Task),
               cudaMemcpyHostToDevice);

    // 启动持久化线程
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    persistent_worker_kernel<<<GRID_SIZE, BLOCK_SIZE>>>();

    // 动态添加任务
    add_tasks_dynamically(d_queue, MAX_TASKS);

    // 等待完成
    wait_for_completion();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_time;
    cudaEventElapsedTime(&elapsed_time, start, stop);

    printf("Persistent threads completed %d tasks in %.2f ms\n",
           MAX_TASKS, elapsed_time);

    // 清理资源
    shutdown_threads();
    cleanup_resources();
}
```

让我停在这里，已经达到约300行的限制。我将继续完成余下的部分。

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "Create outline for chapter10.md on Persistent Threads", "status": "completed", "activeForm": "Creating outline for chapter10.md on Persistent Threads"}, {"content": "Write opening paragraph and learning objectives", "status": "completed", "activeForm": "Writing opening paragraph and learning objectives"}, {"content": "Write section on persistent thread model principles", "status": "completed", "activeForm": "Writing section on persistent thread model principles"}, {"content": "Write section on task queues and work stealing algorithms", "status": "completed", "activeForm": "Writing section on task queues and work stealing algorithms"}, {"content": "Write practical case study on dynamic load balancing", "status": "in_progress", "activeForm": "Writing practical case study on dynamic load balancing"}, {"content": "Write section on scheduling performance across different architectures", "status": "pending", "activeForm": "Writing section on scheduling performance across different architectures"}, {"content": "Write chapter summary with key concepts and formulas", "status": "pending", "activeForm": "Writing chapter summary with key concepts and formulas"}]