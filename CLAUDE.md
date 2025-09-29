（交流可以用英文，所有文档中文，保留这句）

# 项目目标
编写一份CUDA加速Kernel设计的中文教程markdown，使用.cu格式的纯cuda编写，要包含大量的优化案例。 包括LLM推理常见算子的优化以及经典的算法等，比如Tiling/Blocking（分块/阻塞）、Memory Coalescing（内存合并访问）、Shared Memory Banking（共享内存存储体优化）、Loop Unrolling（循环展开）、Warp-level Primitives（warp级原语）、Register Blocking（寄存器分块）、Tensor Core Utilization（张量核心利用）、Asynchronous Memory Transfers（异步内存传输）、Persistent Threads（持久化线程）、Constant Memory Optimization（常量内存优化）， 从理论到实践，提供实操技巧和 rule-of-thumb 文件组织是 index.md + chapter1.md + ...

# Audience
verteran engineer and AI scientist

章节结构要求
每个章节应包含：

开篇段落：简要介绍本章内容和学习目标
文字论述：以文字论述为主，适当配上ASCII 图说明。数学用 latex
本章小结：总结关键概念和公式
