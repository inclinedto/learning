# LLM 推理 Infra 面试核心笔记（结合 RTX 4090 + Qwen3-8B + vLLM 实测）

> **定位**：把 W1 在 AutoDL RTX 4090（24 GiB）+ `vLLM 0.36.0 (V1)` + `Qwen3-8B` 上的**亲手压测数据**，直接沉淀成面试官最爱深挖的 6 大考点与标准答题口径。回答时**先给结论，再甩公式，最后补一句实测数据**，直接与“纯背八股”拉开差距。

---

## 一、显存容量账（必考手算题）

### 1. 权重显存怎么算？（别把 bit 和 Byte 搞混）
`1 Byte = 8 bit`：
- **FP32**：4 Bytes/参数 → 8.2B 需 `32.8 GB (~30.5 GiB)`，单张 4090 装不下
- **BF16 / FP16**：2 Bytes/参数 → 8.2B 需 `16.4 GB = 15.27 GiB`（vLLM 默认 `--dtype auto` 读 `config.json` 即为 `bfloat16`）
- **FP8 / INT8**：1 Byte/参数 → 理论 `8.2 GB (~7.6 GiB)`，实际常为 **`~8.5~8.9 GiB`**（因为 `embed_tokens`、`lm_head`、Norm 等敏感层通常保留 BF16）
- **INT4 (AWQ/GPTQ)**：0.5 Byte/参数 → `~4.1 GB`（另加 group scale/zero-point 少量开销）

> **注意 GB vs GiB**：十进制 `16.40 GB ÷ 1.07374 = 15.27 GiB`，vLLM 日志统一按 `GiB` 报告，实测 `Model loading took 15.27 GiB` 与理论值完全一致。

### 2. 单 Token KV Cache 公式（必背）
$$\text{KV}_{\text{per\_tok}} = 2 \text{ (K+V)} \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times b_{\text{kv}}$$

以 `Qwen3-8B`（$L=36$，GQA $n_q=32, n_{kv}=8$，$d_{\text{head}}=128$，BF16 $b_{kv}=2$）为例：
$$2 \times 36 \times 8 \times 128 \times 2 = 147,456\text{ Bytes} = \mathbf{144\text{ KiB/token}}$$
- **GQA 的价值**：相比 MHA（32 个 KV 头），GQA（8 个 KV 头）直接把 KV Cache 压低了 **4 倍**。
- **DeepSeek MLA**：进一步通过低秩投影压缩 KV，单 token 显存还能再降一个数量级。

### 3. 面试深挖：为什么 `Available KV = 5.21 GiB`，但 `GPU KV cache size` 只有 `33,792 tokens (4.64 GiB)`？
- `24.00 GiB × 0.90 = 21.60 GiB` 总预算 → 减权重 `15.27 GiB` → 减激活与运行时 `1.12 GiB` → Profiling 报告 `Available KV = 5.21 GiB`。
- 差出的 **`~0.57 GiB`** 是因为 vLLM V1 开启了 `FULL_AND_PIECEWISE` CUDA Graph（捕获 51 个 Piecewise + 35 个 Full Decode 图），必须在划 KV Block 前预留图内存与工作区，防止捕获阶段 OOM。
- 实际落袋：`4.64 GiB ÷ 144 KiB/tok = 33,792 tokens`（对 4096 长度最大并发 `8.25x`）。

---

## 二、硬件规格与 Roofline 模型（必考推导）

### 1. 怎么从硬件规格算出 4090 的带宽和算力？
- **显存带宽**：$\text{位宽 (Bytes)} \times \text{等效速率} = \frac{384}{8} \times 21\text{ GT/s} = \mathbf{1008\text{ GB/s}}$
- **BF16 稠密算力**：$\text{SM 数} \times \text{单 SM 每周期 FLOPs} \times \text{频率} = 128 \times 512 \times 2.52\text{ GHz} \approx \mathbf{165.2\text{ TFLOPS}}$
- **避坑点**：
  1. 官网宣传页常写 330 / 660 TFLOPS，那是乘了 **2:4 结构化稀疏（Sparsity）** 的数；常规稠密推理只能看 **Dense** 列。
  2. 消费级 4090 的 **BF16（必须 FP32 累加）** 被 NVIDIA 刀了一半（专业卡 RTX 6000 Ada 满血翻倍）；而 4090 的 **FP8（FP32 累加）** 是满血 **330.3 TFLOPS**。

### 2. 10 秒现场推导 Roofline 拐点与临界 Batch
1. **硬件拐点（Ridge Point）** = 峰值算力 ÷ 显存带宽：
   $$\frac{165.2 \times 10^{12}\text{ FLOPs/s}}{1008 \times 10^{9}\text{ Bytes/s}} \approx \mathbf{164\text{ FLOPs/Byte}}$$
   含义：每从显存搬 1 Byte 数据，必须顺手做满 164 次浮点运算，Tensor Core 才不会闲着。
2. **算法算术强度（AI）**：设权重 $P$ 个参数、每参数 $b$ 字节、单步并行处理 $B$ 个 token：
   $$\text{AI} = \frac{\text{计算量}}{\text{搬运量}} = \frac{2 \cdot P \cdot B}{P \cdot b} = \frac{2B}{b}$$
   - 参数量 $P$ 直接消掉，**7B 和 70B 的临界 token 数一样！**
   - **BF16（$b=2$）**：$\text{AI} = B \Rightarrow$ 临界并行 token 数 **直接等于硬件拐点 ≈ 164**。
   - **FP8（$b=1$）**：算力翻倍（拐点 328）且 $\text{AI}=2B \Rightarrow$ 临界数仍约 **164**，但权重搬运量减半，**单步延迟理论砍半**。

### 3. 经典面试题：为什么并发 1 → 32 时，吞吐和 TTFT 变化巨大，TPOT 却几乎不变？
| 阶段 | 单步 token 数 | 瓶颈类型 | 并发 1 → 32 现象与原因 |
|---|---|---|---|
| **Decode（看 TPOT & 吞吐）** | `1 → 32`（远小于 164） | **Memory-Bound**（显存带宽受限） | 并发 1 要搬一遍 16.4 GB 权重，并发 32 **还是只搬同一遍权重**（仅多读少量 KV）。搬运耗时几乎不变 → **TPOT 稳如老狗**；但单步产出从 1 变 32（白嫖闲置 Tensor Core）→ **总吞吐暴涨十几到二十几倍** |
| **Prefill（看 TTFT）** | 单条 `512`（远大于 164） | **Compute-Bound**（算力受限） | 1 条请求就已经把 4090 算力打满，没有空闲算力可白嫖；32 条同时进来（16,384 tokens）只能老实排队（并切块穿插），所以 **TTFT 几乎随并发线性暴涨** |

> **实测带宽利用率检验**：Decode 下界 $\text{TPOT}_{\text{min}} = \frac{\text{权重} + \text{活跃 KV}}{\text{带宽}}$。实测 FP8 并发 1：`10.39 ms` vs 理论 `8.2 ms`（有效带宽利用率 **78.9%**）；FP8 并发 32 纯 Decode 中位 ITL `14.09 ms` vs 理论 `10.9 ms`（**77.4%**），稳定落在工程典型区间 **75%～85%**。

---

## 三、KV Cache vs Prefix Caching（APC）与 Chunked Prefill 干扰

### 1. 面试易混概念：普通 KV Cache 和 Prefix Caching 有什么区别？
- **普通 KV Cache**：**单条请求内部**的缓存（生成第 $t$ 个 token 时复用前 $t-1$ 个 token 的 K/V，避免 $O(N^2)$ 重复计算），推理时默认永远开启。
- **Prefix Caching（Automatic Prefix Caching / SGLang RadixAttention）**：**跨请求**的 KV Cache 复用！vLLM 将 KV 按固定 Block（如 16 tokens）分块，对前缀内容链式哈希；命中相同前缀块的新请求直接零计算复用物理块（引用计数 +1），只算独有后缀。
- **典型场景**：Agent 长 System Prompt + Tool 定义、多轮对话历史、RAG 共享检索文档、Few-shot 模板。

### 2. 实测数据与“面试杀手锏”归因
实验配置：32 条请求，并发 8，总输入 `2560`（前 `2048` = 80% 共享前缀 + `512` 独有后缀），输出 `64`：
- **Mean TTFT**：`940.30 ms` → **`396.85 ms`**（降 **58%**，提速 **2.37×**）；**P99 TTFT**：`2038 ms` → **`674 ms`**（降 **3.0×**）
- **Output 吞吐**：`154.84` → **`295.48 tok/s`**（翻倍 **1.91×**）
- **隐藏王炸指标 —— `Mean TPOT` 与 `P99 ITL`**：
  - 关缓存：`Mean TPOT = 37.19 ms`，**`P99 ITL = 210.18 ms`**
  - 开缓存：`Mean TPOT = 21.09 ms`，**`P99 ITL = 23.44 ms`（暴降 9 倍！）**
- **为什么开 Prefix Caching 连 Decode 吐字卡顿都降了 9 倍？**
  - 关缓存时，每条新请求都要硬算 `2560` token 的重 Prefill，持续抢占 GPU 算力切片，把正在 Decode 的请求卡出 `210 ms` 毛刺；
  - 开缓存后每条只需算 `512` token，Prefill 压力骤降 80%，**不再拖垮 Decode**。
  - *（顺势引出 **P/D 分离**：即使没有公共前缀，只要长 Prefill 和 Decode 混跑在同卡，就会互相干扰拉爆 ITL/TPOT，所以工业界大规模服务会做 Prefill / Decode 分离。）*

---

## 四、KV Cache 爆池、Preemption（抢占）与显存调优 5 板斧

### 1. `--gpu-memory-utilization` 的“房租杠杆效应”
权重和运行时是**刚性固定开销**（约 `16.96 GiB`），削减的总预算 **100% 全部从 KV Cache 池里扣**：
- `util = 0.90`（预算 `21.60 GiB`）→ 实得 KV 池 `4.64 GiB`（`33,792 tokens`）
- `util = 0.78`（预算 `18.72 GiB`）→ 实得 KV 池 `~1.76 GiB`（`~12,800 tokens`）
- **总预算只降 12%，KV 池暴砍 62%**，长文本并发上限从 ~22 路瞬间腰斩到 ~8–10 路。

### 2. 为什么 PagedAttention 还会触发 Preemption？实测表现是什么？
- **成因**：PagedAttention 按需逐块分配 KV。请求进入时只占 Prompt 长度（1024 tokens），调度器放进了 10~11 条请求；随着它们同时 Decode 变长（向 1536 增长），`GPU KV cache usage` 顶到 **`95.5%~97.0%`** 无空闲块可分，被迫将后进请求**踢回 `Waiting` 队列并释放其 KV 块**，待空间腾出后再将已生成 token 拼回 Prompt **重算（Recompute）**。
- **实测现象**（`util=0.78`, `1024+512`, 32 并发）：
  - `Running: 7~11 reqs`、`Waiting: 18~24 reqs`，累计触发 **22 次 `Preemptions`**；
  - **TTFT 爆炸**：`Mean TTFT = 20.2 s`（`P99 = 34.7 s`），绝大部分时间耗在排队；
  - **长尾 TPOT 拉爆**：`Median TPOT = 21.31 ms` 但 **`P99 TPOT = 38.36 ms`（1.8×）**——被抢占踢出去等待+重算的耗时拉高了尾延迟；
  - **吞吐锁死**：客户端打 32 并发，但受 KV 容量限制实际并发只有 ~9–10 路，吞吐卡死在 `412 tok/s`。
- **追问：`RECOMPUTE` vs `SWAP` 怎么选？**
  - **Recompute**（vLLM V1 默认）：直接丢弃 KV，回来重新 Prefill。因为现代 GPU Prefill 算力极强（且有 Chunked Prefill），通常比走慢速 PCIe 搬运大块 KV 到 CPU 内存更快，且不额外占主机内存。
  - **Swap**：适合输入极长（几十 K）重算代价极高、同时 PCIe 带宽与 CPU RAM 充裕的场景。

### 3. 面试标准答法：线上显存吃紧 / OOM / 频繁 Preemption 怎么办？（5 维度由近到远）
1. **调总预算**：安全范围内上调 `--gpu-memory-utilization`（如 `0.85 → 0.92~0.94`，留 `5~8%` 防碎片与 NCCL 缓冲区 OOM）。
2. **砍权重（立竿见影）**：BF16 → **FP8 (W8A8)** 或 **AWQ/GPTQ (W4A16)**；实测 FP8 让可用 KV 池从 `5.21 GiB` 暴涨到 **`11.55 GiB`（2.22×）**。
3. **省 KV Cache**：
   - `--kv-cache-dtype fp8`（单 token KV 从 144 KB 砍到 **72 KB**，容量再翻倍）；
   - 开启 `--enable-prefix-caching`（跨请求共享物理块）；
   - 按真实业务收紧 `--max-model-len`；
   - 超长冷前缀做 CPU/SSD 卸载（LMCache / Mooncake）架构选型优先 GQA / MLA。
4. **控峰值与调度**：
   - 开启 `--enable-chunked-prefill` 并合理调小 `--max-num-batched-tokens`（削平长 Prefill 激活峰值）；
   - 调小 `--max-num-seqs`（宁可在队列等，不要放进来反复抢占抖动浪费算力）；
   - 极端救急缩减/关闭 CUDA Graph（`--enforce-eager` 省 `0.5~1 GiB`，但牺牲小 batch TPOT）。
5. **多卡并行与架构拆分**：单卡装不下/低延迟上 **TP**（依赖 NVLink）；高 QPS 优先横向 **DP 多副本**（零通信开销）；长输入混跑干扰严重上 **P/D 分离**。

---

## 五、FP8 量化实测与细节拆解

- **显存收益**：可用 KV 显存 `5.21 GiB → 11.55 GiB`（**2.22×**）。
  - *追问：为什么不是精确的 8B×1B = 7.6 GiB？* 因为 Embedding、LM Head 等对量化敏感的层保留 BF16，外加 block-wise scale 因子，实际权重约 `~8.9 GiB`。
- **性能收益**（`512 + 256`）：
  - **并发=1**：`Mean TPOT = 10.39 ms`（**93.94 tok/s**），相比 BF16（~20 ms / ~50 tok/s）几乎翻倍提速，`TTFT = 74.84 ms`。
  - **并发=32**：输出吞吐 **`1,556.95 tok/s`（峰值 2,336 tok/s）**，`TTFT = 852.76 ms`。
- **细节分析：为什么 FP8 并发 32 时 `Mean TPOT = 17.19 ms`，但 `Median ITL = 14.09 ms`？**
  - 看 `P99 ITL = 203.13 ms`：`num-prompts = 64, max-concurrency = 32` 分为两波请求，第 1 波 Decode 到中途时第 2 波新请求进来触发 Chunked Prefill 插队，产生少量 ~200 ms 毛刺，把 `Mean TPOT` 拉高了 ~3 ms；纯 Decode 稳定步长其实就是 `14.09 ms`（带宽利用率 **77.4%**）。

---

## 六、高频追问速答卡（面试临场防呆）

1. **TTFT / TPOT / ITL 三个指标的区别？**
   - **TTFT**（Time to First Token）：首字延迟，主要反映 **排队 + Prefill**。
   - **TPOT**（Time Per Output Token）：单条请求去掉首字后的平均每 token 耗时 $= (\text{总耗时} - \text{TTFT}) / (N_{\text{out}} - 1)$，受整条请求期间的所有卡顿影响。
   - **ITL**（Inter-Token Latency）：相邻两个输出 token 之间的**逐个时间间隔**，看 `P99 ITL` 最能抓出“Prefill 插队导致的瞬间卡顿毛刺”。
2. **CUDA Graph 为什么能加速 Decode？有什么代价？**
   - Decode 小 batch 时单个 GPU kernel 执行极快（微秒级），CPU 逐个发射 kernel 的 Launch Overhead 成为瓶颈；CUDA Graph 把整轮前向的 kernel 录成一张静态图一次发射，大幅降低 CPU 开销。
   - 代价：只能针对离散捕获的 batch size（如 `1, 2, 4, 8, 16...`），需要 padding，且会额外占用 **0.5~1 GiB** 显存。
3. **Chunked Prefill 是什么？利弊是什么？**
   - 把超长 Prompt 切成固定大小（`max_num_batched_tokens`）的 chunk，与正在进行的 Decode token 拼进同一个 batch 一起前向。
   - **利**：把 Decode 的小 batch 和 Prefill 的大算力需求混在一起，提高算力利用率，同时避免超长 Prefill 一次性吃光激活显存或把 Decode 彻底饿死。
   - **弊**：每个 chunk 仍会轻微拉长该步的 Decode ITL（实测可见 P99 ITL 毛刺），极度严苛的延迟 SLA 下仍需 P/D 分离。
4. **为什么压测时必须开 `--ignore-eos`？**
   - 否则模型随机提前输出 `<|im_end|>` 导致实际输出远短于设定长度，Decode 步数、KV 占用和吞吐对账全部失真。
5. **PagedAttention 的核心思想是什么？（为 W2 读 `nano-vllm` 铺垫）**
   - 借鉴操作系统**虚拟内存分页**：把连续逻辑 KV 序列映射到显存里**非连续的固定大小物理 Block（如 16 tokens/块）**，用 Block Table 维护映射；彻底消除外部碎片和按 `max_model_len` 预分配造成的巨大内部浪费，同时天然支持 **Copy-on-Write（Beam Search）和 Prefix Caching 跨请求块共享**。
6. **容器部署 vLLM 遇到 `OMP_NUM_THREADS=16` 警告为什么要注意？**
   - 在 Docker/K8s 有 CPU cgroup 限额的容器里，PyTorch 开过多 OpenMP 线程会导致线程自旋争抢（spin-wait contention）和被内核节流，拖慢调度线程甚至假死；线上通常设 `OMP_NUM_THREADS=1`。
