# W3 源码架构与核心论文精要笔记：`nano-vllm` 下半场 + 推理四大论文

---

## 一、彻底打通：层（Layer）vs 头（Head）vs 柜子（Block）vs 格子（Slot）

### 1. 一句话分清“层”和“头”（绝不再绕一起！）
| 概念 | 数量（Qwen3-8B） | 执行方式 | 干嘛的 |
|---|---|---|---|
| **层（Layer）** | `36` 层（0~35 楼） | **纵向串行接力 + 残差累加**（$x_{\text{新}} = x_{\text{旧}} + \Delta$） | 从浅层词法 → 中层句法 → 深层语义，必须 0 楼算完传 1 楼，各楼**独立存自己的 KV** |
| **头（Head）** | `32` Q 头 / `8` KV 头 | **横向完全独立并行**（存在同一个 Slot 里！） | 同一层里不同视角并行看上下文（主谓/指代/修饰等），正因彼此独立，多卡 **TP 张量并行** 才能直接按头切开！ |

### 2. 用“今天天气很好 + 新字 `啊`”看清 1 层楼里的 4 步 Decode
把 Qwen3-8B 想象成 **36 层大楼**，每层楼都有编号相同的 **`0 ~ 131` 号存包柜（Block）**。当请求领到小票 `block_table = [17]` 时，**36 层共用柜号 `17`，但每层各存各的显存互不覆盖**！

假设前 6 个字 `今天天气很好` 已存在 **0 楼 17 号柜的 `Slot 0 ~ 5`**，现在 Decode 来了第 7 个字 **`啊`**：
1. **查向量**：`啊` 变成向量 $x$；
2. **乘 3 个不同矩阵**：分别算出 $q_{\text{啊}} = x W_q$、$k_{\text{啊}} = x W_k$、$v_{\text{啊}} = x W_v$，并拆成多头（`k, v` 各拆成 **8 个并行的 KV 头 × 128 维**）；
3. **存柜子**：把 $k_{\text{啊}}, v_{\text{啊}}$ 存进 **0 楼 17 号柜的 `Slot 6`**（整句话按顺序排在连续 Slot 里）；
4. **读柜子算 Attention**：拿 `啊` 的 $q_{\text{啊}}$ 直接读 **0 楼 17 号柜里全部 7 个字现成的 K、V**（不用重算前 6 个字！）→ 算完注意力 + MLP + 残差累加 → 得到 $x_1$ **送上 1 楼**，重复同样 4 步直到 35 楼！

### 3. 显存地址 6 层套娃全景图（[model_runner.py L115](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py#L115)）
> 注意：1~6 层是**显存地址嵌套顺序**（省→市→区→街道→门牌→房间），不是计算先后顺序。

```text
self.kv_cache  shape = (2, 36, 132, 256, 8, 128), dtype = BF16 (2 Bytes)
│
├── 第 1 层：K 还是 V  [2]
├── 第 2 层：Transformer 第几层大楼  [36]     ← 启动时切给 0~35 楼，各自独立！
├── 第 3 层：物理块 Block（存包柜号）  [132]  ← block_table 存的编号 (0~131)
├── 第 4 层：槽位 Slot（柜内第几个字） [256]  ← block_size=256；132×256 = 33,792 tokens!
├── 第 5 层：KV 注意力头（并行！）     [8]    ← 同一个 Slot 里 8 个头并排躺着
└── 第 6 层：单头向量维度             [128]  ← 最底层：128 个 BF16 数字 (256 Bytes)
```

| 层级 | 含义 | 算式 | 4090 Qwen3-8B 实测对账 |
|---|---|---|---|
| 第 5~6 层 | 单 token 单层 K（Triton 搬运宽度 `D = 1024`） | `8 × 128 × 2 B` | `2 KiB` |
| 跨第 1~2 层 | **单 token 全模型 KV** | `2 × 36 × 2 KiB` | **`144 KiB`**（W1 理论值） |
| 第 4 层（×256） | **单物理 Block 字节数 `block_bytes`** | `256 × 144 KiB` | **`36 MiB`** |
| 第 3 层（×132） | **整张 4090 的 KV 大厅** | `132 × 36 MiB` | **`4.64 GiB`（33,792 tokens，W1 实测！）** |

---

## 二、`nano-vllm` 下半场源码核心要点（执行层）

### 1. [llm_engine.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/llm_engine.py)：总指挥启动顺序与主循环
- **初始化顺序铁律**（[L25-L34](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/llm_engine.py#L25-L34)）：
  `Config(两个 -1 占位)` → **`ModelRunner`**（测显存回填 `num_kvcache_blocks`）→ **`Tokenizer`**（回填 `eos`）→ **`Scheduler`**（拿到真值建 `BlockManager`）。
- **核心 3 步心跳 `step()`**（[L49-L55](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/llm_engine.py#L49-L55)）：
  1. `scheduler.schedule()`（CPU 选请求、分块）
  2. `model_runner.call("run", seqs, is_prefill)`（GPU 跑模型 + 采样吐新字）
  3. `scheduler.postprocess()`（CPU 写哈希缓存、追加字、完结释块）

### 2. [model_runner.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py)：显存测算、地址翻译、CUDA Graph
- **显存测算公式**（`warmup_model` + `allocate_kv_cache`，[L91-L115](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py#L91-L115)）：
  - 先用最大单步预算空跑一次 Prefill 逼出最坏激活值峰值 `peak`；
  - `num_kvcache_blocks = int(total * util - used - (peak - current)) // block_bytes`
  - `used + (peak - current)` = 静态权重 + 运行时 + 最坏激活峰值（最大不可用显存）；除以 `block_bytes` 算出来的是**全局物理块总数**（不是 `block_table` 数量！）。
- **关键名词大白话速查**：
  - **`bs`**：`batch size`，Decode 时即本轮同时在 GPU 上跑的请求数。
  - **`offset`**：单个 256 格盒子里的偏移位置（`0 ~ 255`，等于 `last_block_num_tokens - 1`）。
  - **`slot_mapping`（快递投递地址清单）**：`slot = block_id × block_size + offset`，把本轮每个 token 该写进哪号全局格子排成清单发给搬运工（Triton），如 `[1281, 4096, 515, -1, -1]`。
  - **`cu_seqlens`（变长拼接边界）**：把不同长度请求首尾拼成 1D 向量零 Padding，用 `[0, 3, 8]` 标边界。
- **Prefill 何时才传 `block_tables`？**（[L162-L163](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py#L162-L163) + [attention.py L62-L70](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/layers/attention.py#L62-L70)）：
  - **写 KV 永远会做**（用 `slot_mapping` 存进柜子留给未来）；
  - **读 KV 算本轮 Attention 分两种**：
    - 没命中 Prefix Cache：`cu_seqlens_k == cu_seqlens_q`，手边刚算出的连续 `q, k, v` 本身就齐整，直接算最快（`block_tables = None`）；
    - 命中 Prefix Cache：`cu_seqlens_k > cu_seqlens_q`，手边只有补算的后缀 `k, v`，必须传 `block_tables` 让 FlashAttention 去柜子里把复用的老前缀 K/V 一起读出来！
- **CUDA Graph 捕获与回放的 3 个魔鬼细节**（[L195-L257](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py#L195-L257)）：
  1. **固定地址缓冲区 `graph_vars`**：录图写死了显存指针，回放前必须把新数据拷入固定张量再 `graph.replay()`；
  2. **倒序捕获 + 共用 `graph_pool`**（[L238-L245](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/model_runner.py#L238-L245)）：先录最大 `bs=512` 撑大内存池，再录小图全部复用同一块临时显存，防止 OOM；
  3. **固定尺码向上借用 + `-1` 防污染**：只录 `[1, 2, 4, 8, 16, 32, ..., 512]`；来 `bs=5` 借用 `bs=8` 的纸箱，多出的 3 个假人位把 `slot_mapping` 填 **`-1`**，让写 KV 算子直接跳过！

### 3. [attention.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/layers/attention.py) + [linear.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/layers/linear.py)：Triton 搬运与多卡 TP
- **Triton `store_kvcache_kernel`**（[attention.py L10-L41](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/layers/attention.py#L10-L41)）：启动 `N` 个程序块并行搬 `N` 个 token，查 `slot_mapping[idx]`，遇 `-1` 立刻 `return`，把宽度 `D = num_kv_heads × head_dim` 的 K/V 一次搬进 `slot * D`。
- **Megatron 张量并行（TP）两层一套**（[linear.py L54-L156](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/layers/linear.py#L54-L156)）：
  - **先列切（`ColumnParallelLinear`：`QKV` / `gate_up_proj`）**：按输出维（头）均分权重，每卡只算一部分头、连 KV Cache 显存也均摊减半，**0 通信**；
  - **后行切（`RowParallelLinear`：`o_proj` / `down_proj`）**：按输入维均分权重，算完部分和做 **1 次 `AllReduce`** 汇总；**`bias` 只能 `rank == 0` 加一次**防止重复累加！
  - **结论**：每层 Transformer 共 **2 次 `AllReduce`**，因此 TP 强依赖 NVLink 高速互联。

---

## 三、大模型推理 4 篇核心论文精要（面试直接甩要点）

### 1. PagedAttention / vLLM（SOSP 2023）
- **痛点**：早期推理框架按 `max_model_len` 静态预分配连续 KV 显存，内部碎片 + 预留浪费高达 **60%～80%**，并发被严重锁死。
- **核心创新**：借鉴操作系统**虚拟内存分页**，把逻辑连续 KV 切块映射到非连续物理 Block，用 `block_table` 寻址；按需动态分配，显存浪费压到 **< 4%**（仅最后半块）。
- **衍生效益**：天然支持 **Copy-on-Write**（Parallel Sampling / Beam Search 共享前缀，修改时再复制）与 **Prefix Caching**。

### 2. RadixAttention / SGLang（NeurIPS 2024）
- **痛点**：定长哈希块在**复杂多轮 Agent、树状思维链（ToT）、多分支 Few-shot** 场景下难以高效做前缀树匹配与 LRU 缓存管理。
- **核心创新**：用 **Radix Tree（压缩前缀树 / 基数树）** 管理 KV Cache！
  - 树上每条边存一段 token 序列及其对应 KV 块指针；
  - 请求结束后**不删除树节点**，显存不足时按 **LRU 从叶子节点逐层驱逐**（天然保住高频共享的根节点前缀！）；
  - 配合 **Cache-Aware Scheduling（缓存感知调度）**：把相同前缀的等待请求排在一起集中批处理，最大化命中率。
- **面试对比 vLLM vs SGLang**：vLLM V1 现已内置高性能 APC（Block Hash 表 + LRU Evictor），两者殊途同归；SGLang 的 Radix Tree 表达更直观且与结构化输出（FSM 跳跃解码）结合极深。

### 3. DistServe — Prefill / Decode 分离（OSDI 2024）
- **痛点（你 W1 实验 2 亲手验证过！）**：Prefill 是 **Compute-Bound**，Decode 是 **Memory-Bound**；混在同卡跑时，长 Prefill 会把正在 Decode 的请求卡出 `200+ ms` 的 ITL 毛刺（Prefill-Decode Interference），且两者对并行的最优需求相反。
- **核心创新**：把 Prefill 和 Decode **物理拆分到不同 GPU 实例池**，各自独立选最优并行策略，Prefill 算完后通过高速网络（NVLink / RDMA / Mooncake）把 KV Cache 传给 Decode 节点继续吐字。
- **工程权衡**：消除干扰、大幅提升满足 TTFT+TPOT 双重 SLA 下的 **Goodput**；代价是引入 **KV Cache 跨机传输带宽开销** 和复杂的路由调度。

### 4. Speculative Decoding — 投机解码（ICML 2023 / Medusa / EAGLE）
- **痛点（你 W1 Roofline 亲手算过！）**：Decode 小 batch（如 `bs=1`）严重 **Memory-Bound**——搬一遍 16.4 GB 权重只为算 1 个 token，算力闲置 >99%；**一次验证 5 个 token 和算 1 个 token 耗时几乎一样！**
- **核心创新（Draft-then-Verify，“小模型猜、大模型一次批改”）**：
  1. 用极快的 **Draft 模型**（如 0.5B 小模型或 EAGLE 轻量预测头）连续猜出 $K$ 个草稿 token（如 $K=5$）；
  2. 把这 $K$ 个草稿打包一次性喂给大模型做并行验证（只搬 **1 遍**大模型权重！）；
  3. 用 **拒绝采样（Rejection Sampling）** 逐位核对：猜中几个白赚几个，猜错位置用修正分布重采 1 个正确 token——**数学上严格保证输出分布与原始大模型 100% 无损一致！**
- **适用边界**：**低并发 / Memory-Bound** 场景提速极猛（1.8×～3×）；**极高并发已经 Compute-Bound** 时收益收窄甚至倒退。
