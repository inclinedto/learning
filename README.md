# AI Infra 与后训练：一年学习清单（2026-12 至 2027-12）

> [!NOTE]
> 2026-12 起主线改为 CAD2Sim 和 sim2real，当前计划见 [plan-cad2sim.md](plan-cad2sim.md)。下面的 Infra 清单保留作参考。

https://bojieli.github.io/ai-infra-book/
如果没有现成空闲 GPU，去 AutoDL / 算力云 按小时租一张 RTX 4090（24G，约 2 块钱/小时），拉个 Qwen2.5-7B-Instruct 或 Qwen3-8B，亲手跑下面 4 个“破除虚幻感”的实验：

验证 Roofline（白嫖并发）： 分别用并发 1、16、64 压测，对比 单人吐字速度（TPOT） 和 整机总吞吐（Throughput） —— 你会亲眼看到总吞吐暴涨几十倍，而且拿你昨天学的 16 GB ÷ 4090 带宽(1008 GB/s) ≈ 16 ms 去对照并发 1 的实测延迟，自己算的数居然真能预测真实显卡！
验证 Prefix Caching（vLLM vs SGLang）： 构造一段 4000 字相同长 Prompt（模拟 RAG / Agent 系统提示词），分别对比关缓存 / 开 vLLM APC / 换 SGLang，亲眼看首字延迟 TTFT 暴降好几倍。
亲手把 KV Cache 压爆一次： 故意把 --gpu-memory-utilization 调低（比如 0.65）再打高并发，亲眼在终端日志里看到 KV cache usage 飙到 100%、触发 Preemption（请求抢占/重算）、延迟原地爆炸的真实画面。
量化实测（BF16 vs AWQ INT4 / FP8）： 同一张卡跑原版 vs 量化版，直接敲 nvidia-smi 看显存砍半、吐字速度肉眼提速。

## 总体安排

- **两条线并行**：推理与系统（Infra）约占六成时间，后训练与强化学习约占四成。两条线最后汇到同一个作品上：用强化学习训练一个生成 CAD 代码的小模型，再把训练和部署的性能做上去。
- **时间预算**：工作日每天 1～1.5 小时，看课、读文章、做小练习；周末 3～4 小时，写项目。每周约 10 小时，全年约 450～500 小时。
- **第一季度放轻**：这段时间工作忙，第一季度的量已经压过。
- **显卡**：本机没有合适的 N 卡时，租云端 4090（比如 AutoDL），按小时计费，价格以平台实时报价为准。全年预计用几百个小时，学 CUDA 和跑小模型够用。
- **C++ 起点**：The Cherno 的 C++ 系列第 1～93 集已学完。OpenGL 那 31 集做 Infra 用不上，可以跳过；以后做 CAD 渲染时再回来看。缺的部分在阶段 0 补。

| 阶段 | 时间 | 推理与系统 | 后训练与强化学习 | 阶段结束时要拿出的东西 |
|---|---|---|---|---|
| 0 | 12/14～12/27 | C++ 工程化：CMake、多线程、pybind11 | 准备环境 | 一个用 C++ 写、Python 调用的线程池 |
| 1 | 2027 年 1～3 月 | 推理直觉，深度学习系统课 | 从零训练 GPT，SFT，强化学习基础 | 压测报告，自己写的小框架跑通 CUDA 后端，决定两条线的比重 |
| 2 | 4～6 月 | CUDA 和 Triton 算子 | 第一个 CAD 强化学习项目 | 矩阵乘算子达到 cuBLAS 七成以上，项目仓库和第一篇博客 |
| 3 | 7～9 月 | 推理引擎源码，分布式 | 优化强化学习训练流水线，量化部署 | 至少一个合进开源仓的 PR，流水线提速的数据 |
| 4 | 10～12 月 | 选一个方向深挖 | 写技术报告 | 作品集、简历、面试准备 |

---

## 阶段 0：补 C++ 工程化（12/14～12/27，两周）

Cherno 的课把语言讲得很扎实，但做 Infra 还缺四块：构建系统、并发、Linux 开发环境、和 Python 互相调用。

**学什么**
- CMake：target、`target_link_libraries`、`find_package`、分清 Debug 和 Release 构建。
- 并发：`std::thread`、`mutex`、`condition_variable`、`atomic`，以及内存序（memory order）的直觉。Cherno 只讲了一集线程，远远不够。
- Linux 开发环境：WSL2 或云主机上的 gcc、gdb、`perf`、`htop`。
- pybind11：把 C++ 函数和类暴露给 Python。

**B 站**
- [CMake 教程（搜索）](https://search.bilibili.com/all?keyword=CMake%20教程)
- [C++ 并发编程实战（搜索）](https://search.bilibili.com/all?keyword=C%2B%2B%20并发编程%20实战)

**网页**
- [CMake 官方教程](https://cmake.org/cmake/help/latest/guide/tutorial/index.html)
- [Modern CMake](https://cliutils.gitlab.io/modern-cmake/)
- [pybind11 文档](https://pybind11.readthedocs.io/)
- 书：《C++ Concurrency in Action》第 2 版，只看第 1～5 章

**交付物**：用 CMake 构建一个 C++ 线程池加生产者消费者队列，用 pybind11 导出，在 Python 里提交任务、拿到结果。推理服务的请求队列和调度器就是这个结构的放大版。

---

## 阶段 1：打底（2027 年 1～3 月）

### 推理与系统

**1 月：推理直觉**
- 搞懂 Roofline 模型：为什么 Prefill 卡在算力上，Decode 卡在显存带宽上；KV Cache 占多少显存；给定显卡、模型、并发和上下文长度，能手算出吞吐上限。
- 在 4090 上用 vLLM 部署 Qwen3（8B 或更小），压测不同并发下的首字延迟（TTFT）、每 token 延迟（TPOT）和吞吐，再和你的手算结果对照。

| 类型 | 资源 |
|---|---|
| B 站 | [ZOMI酱 大模型推理（搜索）](https://search.bilibili.com/all?keyword=ZOMI酱%20大模型推理)、[ZOMI酱 GPU 原理（搜索）](https://search.bilibili.com/all?keyword=ZOMI酱%20GPU原理) |
| 网页 | [Transformer Inference Arithmetic（kipply）](https://kipp.ly/transformer-inference-arithmetic/)，先读这篇 |
| 网页 | [How To Scale Your Model](https://jax-ml.github.io/scaling-book/)，看 Roofline 和 Inference 两章 |
| 网页 | [vLLM 文档](https://docs.vllm.ai/)、[AISystem 文字教程（ZOMI酱 配套）](https://github.com/Infrasys-AI/AISystem)，当字典查 |

交付物：显存和吞吐的计算脚本（100 行以内），加一份 vLLM 压测报告。

**2～3 月：CMU 深度学习系统课（10-414/714）**

这是从 C++ 走到 Infra 最好的一座桥：从零写一个小深度学习框架 needle，包括自动求导、CPU 后端（C++）和 CUDA 后端。

| 类型 | 资源 |
|---|---|
| 网页 | [dlsyscourse.org](https://dlsyscourse.org/)，课件、视频和作业都公开 |
| B 站 | [CMU 10-414 深度学习系统（搜索）](https://search.bilibili.com/all?keyword=CMU%2010-414%20深度学习系统) |

做 hw0～hw3，hw4 选做。hw3（NDArray 的 C++ 和 CUDA 后端）是重点。

**周末穿插：计算机系统补课（非科班必补）**
- 《深入理解计算机系统》（CSAPP）只看这几章：第 2 章信息的表示，第 5 章优化程序性能，第 6 章存储器层次结构，第 9 章虚拟内存，第 12 章并发编程。
- [CSAPP 深入理解计算机系统（B 站搜索）](https://search.bilibili.com/all?keyword=CSAPP%20深入理解计算机系统)、[CSAPP 官网](https://csapp.cs.cmu.edu/)

### 后训练与强化学习

- **从零训练 GPT**：跟 Karpathy 的“Let's build GPT”写一遍，把 Transformer 训练从数据、损失到反向传播全部摸透。
  - [Karpathy 从零构建 GPT（B 站搜索）](https://search.bilibili.com/all?keyword=Karpathy%20从零构建GPT)、[nanoGPT](https://github.com/karpathy/nanoGPT)
- **SFT**：用 TRL 或 ms-swift 给 Qwen 小模型做一次 LoRA 微调，任务用你熟悉的结构化抽取。这部分你毕业时做过，复习加换工具就行。
  - [smol-course（Hugging Face）](https://github.com/huggingface/smol-course)、[TRL 文档](https://huggingface.co/docs/trl/index)、[ms-swift](https://github.com/modelscope/ms-swift)
- **强化学习基础**：策略梯度、优势函数、PPO。只看 Spinning Up 的 Part 1 和 VPG、PPO 两节。
  - [Spinning Up](https://spinningup.openai.com/)、[强化学习 PPO 原理（B 站搜索）](https://search.bilibili.com/all?keyword=强化学习%20PPO%20原理)

### 第一季度检查点（3 月底）

- [ ] vLLM 压测报告完成，实测和手算的差距能讲清楚原因
- [ ] needle 的 CUDA 后端通过作业测试
- [ ] nanoGPT 在小数据集上训练收敛
- [ ] **判断要不要往 Infra 偏**：写 hw3 的 CUDA 部分时，如果你很兴奋、愿意继续抠性能，后面三个季度按“Infra 七成、后训练三成”来排；如果觉得枯燥，就换成“后训练六成、Infra 四成”，阶段 3 的算子部分只做到 Triton。

---

## 阶段 2：算子和第一个强化学习项目（4～6 月）

### 推理与系统：CUDA 和 Triton

- **CUDA 基础**：线程层次、共享内存、访存合并、bank conflict、warp，以及用 Nsight Compute 看瓶颈。
- **矩阵乘逐步优化**：照着 Simon Boehm 的文章，从最朴素的写法一路优化到分块、向量化、双缓冲，目标是在 4090 上做到 cuBLAS 的七成以上。
- **Triton**：做完官方教程里的向量加、融合 softmax、矩阵乘、LayerNorm，再读 FlashAttention 论文，用 Triton 写一个简化版的前向。
- **接进 PyTorch**：把自己写的算子注册成 PyTorch 自定义算子。

| 类型 | 资源 |
|---|---|
| B 站 | [CUDA 编程 入门（搜索）](https://search.bilibili.com/all?keyword=CUDA编程%20入门)、[Triton 算子 教程（搜索）](https://search.bilibili.com/all?keyword=Triton%20算子%20教程) |
| 网页 | [How to Optimize a CUDA Matmul Kernel（Simon Boehm）](https://siboehm.com/articles/22/CUDA-MMM) |
| 网页 | [GPU MODE 讲座合集](https://github.com/gpu-mode/lectures)，看第 1～8 讲 |
| 网页 | [LeetCUDA](https://github.com/xlite-dev/LeetCUDA)，当练习题库 |
| 网页 | [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/)、[CUDA 最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) |
| 网页 | [Triton 官方教程](https://triton-lang.org/main/getting-started/tutorials/index.html)、[FlashAttention 论文](https://arxiv.org/abs/2205.14135) |
| 网页 | [PyTorch 自定义 C++/CUDA 算子](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) |
| 书 | 《Programming Massively Parallel Processors》（PMPP），看第 1～6 章和第 10 章（归约） |

### 后训练与强化学习：第一个 CAD 强化学习项目

**先读**
- [DeepSeekMath](https://arxiv.org/abs/2402.03300)（GRPO 出自这篇）、[DAPO](https://arxiv.org/abs/2503.14476)
- [RLHF Book（Nathan Lambert）](https://rlhfbook.com/)，看策略梯度、GRPO 和可验证奖励几章
- [GRPO 原理 verl 实战（B 站搜索）](https://search.bilibili.com/all?keyword=GRPO%20原理%20verl%20实战)

**项目 v1：用文本生成 CadQuery 代码**
1. 数据：[Text2CAD](https://github.com/SadilKhan/Text2CAD)（文本描述）、[CAD-Recode](https://github.com/filaPro/cad-recode)（CadQuery 代码）、[DeepCAD](https://github.com/rundiwu/DeepCAD)（原始序列）。
2. 基座：Qwen 0.6B～1.5B，先保证在一两张卡上跑得动。
3. SFT：先让模型学会输出能执行的 [CadQuery](https://github.com/CadQuery/cadquery) 代码。
4. 强化学习：用 [verl](https://github.com/verl-project/verl)（[文档](https://verl.readthedocs.io/)）跑 GRPO。奖励按三档给：代码能执行，几何有效，再加上和目标形状的 IoU 或 Chamfer 距离。这一步用得上你做管口吸附和干涉检测的几何经验。
5. 评测：固定一个测试集，对比基座、SFT 后、强化学习后三组的执行成功率和几何相似度。

交付物：GitHub 仓库，加一篇博客，讲清楚数据怎么来、奖励怎么设计、指标提升了多少、踩过哪些坑。

### 第二季度检查点（6 月底）

- [ ] 矩阵乘算子在 4090 上达到 cuBLAS 的七成以上，有 Nsight 截图和分析
- [ ] 用 Triton 写的 FlashAttention 前向，和 PyTorch 的结果对得上
- [ ] CAD 强化学习项目 v1 有完整的三组对比数据

---

## 阶段 3：推理引擎源码和强化学习系统（7～9 月）

### 推理与系统

- **精读极简引擎**：[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（调度器、Block 管理、CUDA Graph、前缀缓存），[mini-sglang](https://github.com/sgl-project/mini-sglang)（RadixAttention）。每读完一个模块，写一篇源码笔记。
- **再看正式仓库**：[vLLM](https://github.com/vllm-project/vllm) 的调度器和 KV Cache 管理，[SGLang](https://github.com/sgl-project/sglang)（[文档](https://docs.sglang.ai/)）。
- **论文**：[PagedAttention](https://arxiv.org/abs/2309.06180)、[DistServe（Prefill 和 Decode 分离部署）](https://arxiv.org/abs/2401.09670)，再加 Orca（连续批处理）和投机解码的综述。
- **分布式**：张量并行、流水线并行、专家并行，NCCL 通信。用两张卡跑一次 TP=2 的 vLLM，对比单卡。
  - [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)、[斯坦福 CS336](https://stanford-cs336.github.io/spring2025/)（挑 GPU、并行、显存那几讲）
  - [vLLM 源码解析（B 站搜索）](https://search.bilibili.com/all?keyword=vLLM%20源码解析)、[SGLang RadixAttention（B 站搜索）](https://search.bilibili.com/all?keyword=SGLang%20RadixAttention)
- **第一个开源 PR**：从文档、测试或小 bug 修起，目标仓库选 vllm、sglang、verl 或 [vllm-ascend](https://github.com/vllm-project/vllm-ascend)。vllm-ascend 面向国产 NPU 上的 vLLM 部署，适合从小问题修起。

### 后训练与强化学习：项目 v2，两条线在这里汇合

- **分析训练流水线的性能**：verl 生成样本时调的就是 vLLM 或 SGLang，用性能分析工具找出时间花在哪里：样本生成、奖励计算还是参数更新。
- **加速奖励计算**：几何校验很吃 CPU，用 C++ 加多进程（或你阶段 0 写的线程池）把奖励服务并发起来。这一段只有你同时懂几何和系统才写得出来，是简历上最有辨识度的部分。
- **改进训练方法**：试 DAPO 里的动态采样和异步样本生成，记录收敛速度和最终指标的变化。
- **量化部署**：对训好的模型做 AWQ、GPTQ 或 FP8 量化，用 vLLM 部署，用结构化输出保证代码格式合法，对比量化前后的精度和延迟。

### 第三季度检查点（9 月底）

- [ ] 至少一个 PR 合进开源仓库
- [ ] nano-vllm 源码笔记完成，调度器和 KV Cache 管理能对着白板讲清楚
- [ ] 强化学习流水线每步耗时下降多少，有前后对比数据
- [ ] 量化部署的精度和延迟对比表

---

## 阶段 4：深挖、收口和求职（10～12 月）

**Infra 方向从下面三个里选一个深挖**
- 算子：给项目写一个融合算子，可以参考 [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) 的做法，争取贡献到开源。
- 推理系统：做一次 Prefill 和 Decode 分离部署或投机解码的实验，给出完整的数据。
- 昇腾适配：在 vllm-ascend 上做性能分析和优化。

**后训练收口**
- 把 CAD 强化学习项目整理成技术报告，发到 Hugging Face（模型卡片加在线演示）。条件允许的话投一篇 workshop。

**面试准备**
- 基础知识：操作系统和 CSAPP 的重点章节，C++ 常见面试题，CUDA 常见面试题，大模型推理和训练常见面试题。
- 算法题：LeetCode Hot 100。Infra 岗位照样考算法题。
- 简历：按“场景、做法、指标”三段式改写，例如：“设计几何校验奖励，用 verl（SFT 加 GRPO）训练 1.5B 的 CAD 代码生成模型，执行成功率从 X% 提到 Y%；用 C++ 并发化奖励服务，训练每步耗时下降 Z%；量化后用 vLLM 部署，P99 延迟 W 毫秒。”

### 年底检查点（12 月）

- [ ] GitHub 上有三个能拿出手的仓库：CUDA 和 Triton 算子练习、CAD 强化学习项目、推理引擎源码笔记
- [ ] 三到五篇技术博客
- [ ] 至少一个合入的开源 PR
- [ ] 简历改写完成，目标公司清单列好

---

## 怎么用这份清单

- 每个阶段的交付物比看完多少视频重要。视频看不完可以跳，交付物不能跳。
- 每周日花 10 分钟看一下这周完成了什么，在检查点前面打勾。
- 卡住超过两个晚上，就换一个资源，或者直接把问题拿来问。
