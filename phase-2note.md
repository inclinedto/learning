# W2 源码精读与面试笔记：`nano-vllm` 上半场（Sequence / BlockManager / Scheduler）

> **对应代码**：`ai_infra_lab/nano-vllm/nanovllm/`（[config.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/config.py)、[sequence.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/sequence.py)、[block_manager.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py)、[scheduler.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py)）
> **核心价值**：把 W1 在 4090 上看到的 `Running/Waiting`、`Prefix Caching`、`Preemptions`、`CUDA Graph` 全部落到不到 300 行核心源码，并沉淀成面试高频追问的标准口径。

---

## 一、核心调度与显存流转全景图

```mermaid
flowchart TD
    A["新请求到达 -> 创建 Sequence (WAITING)"] --> B["加入 scheduler.waiting 队尾"]
    B --> C{"schedule(): waiting 有请求?"}
    C -- "是 (Prefill 优先)" --> D["block_manager.can_allocate() 查缓存 & 空闲块"]
    D -- "显存不够 (-1)" --> E["break 留在 waiting 干等 (绝不踢老人!)"]
    D -- "足够" --> F["allocate() 复用/分配物理块 -> 仅补算未命中后缀"]
    F --> G["Prefill 跑完 -> 移入 running 队列"]
    C -- "否 / Prefill 装不下" --> H["进入 Decode: 逐个取出 running 队头 seq"]
    H --> I{"can_append(): len % block_size == 1 且有空闲块?"}
    I -- "否 (全局池空!)" --> J["preempt(running.pop()): 踢队尾 -> 释放块 -> 插到 waiting[0]"]
    J --> I
    I -- "是" --> K["may_append() 按需领 1 块 -> GPU Decode 吐 1 字"]
    K --> L["postprocess(): hash_blocks() 登记满块 -> 逢 eos/max_tokens 释放并 FINISHED"]
```

---

## 二、实战中亲自打通的 8 个高频易混点（避坑宝典）

### 1. `enforce_eager` 与 `CUDA Graph`（不是 LangGraph！）
- **`enforce_eager = True`**：关闭 CUDA Graph，走 PyTorch Eager 模式——每生成一个 token，CPU 都要逐个向 GPU 发射几百次 kernel（“切一刀喊一声”），Decode 小 batch 时 CPU 发射开销成瓶颈。
- **`enforce_eager = False`（默认）**：启动时对常见 batch size 提前“录屏”成静态 **CUDA Graph**，Decode 时 CPU 只需喊 1 声“回放”，大幅压低小 batch TPOT。
- **代价**：额外占用显存（W1 4090 实测 `5.21 GiB → 4.64 GiB`，其中约 **`0.57 GiB`** 即用于 CUDA Graph 捕获与工作区）。

### 2. `kvcache_block_size = 256` vs 词向量宽度 `d_model / head_dim`
- **完全正交的两个维度**，只是数字碰巧都是 2 的幂！看单层 KV 显存池的 4D 张量形状一眼分清：
  ```python
  k_cache.shape = (num_blocks, block_size, num_kv_heads, head_dim)
  # Qwen3-8B:     (   132,        256,          8,         128   )
  #                    ↑           ↑            ↑           ↑
  #               全局盒子数   每盒几个token   KV头数    每个头的向量宽度
  ```
- `d_model (4096)` / `head_dim (128)` 是**每个字有多胖**（特征维度）；`block_size (256)` 是**每多少个连续字打包进 1 个显存盒**（序列长度维度）。
- **为何 `nano-vllm` 断言 `kvcache_block_size % 256 == 0`？**（[config.py L22](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/config.py#L22)）因为底层调用 `flash_attn_with_kvcache`，FlashAttention Paged KV 接口要求块大小是 256 的倍数（正式 vLLM 默认 `16`）。

### 3. `Sequence`、请求、并发的关系
- 在 `nano-vllm`（及日常 `n=1` 对话场景）中：**`1 个 Sequence = 1 条 HTTP 请求 = 1 路并发**（无论 1 人并发发 2 条还是 2 人各发 1 条）。
- `len(scheduler.running)` 就是 W1 日志里的 `Running: N reqs`；`--max-concurrency 32` 就是同时塞进 32 个 `Sequence`。

### 4. `block_table`（逻辑块 → 物理块映射表）
- 显存里的物理块就像商场里编号 `0 ~ 99` 的存包柜，所有请求共用、用完归还后零散分布。
- `seq.block_table = [17, 5, 42]` 就是这条请求的“存包小票”：逻辑第 0 段存在 `k_cache[17]`、第 1 段在 `k_cache[5]`、第 2 段在 `k_cache[42]`。
- **两大王炸好处**：
  1. **消灭外部碎片 & 杜绝预分配浪费**：写满 1 块再按需领 1 块，散落空位也能拼着用；
  2. **零拷贝实现 Prefix Caching 共享**：请求 A（`[17, 5]`）和请求 B（`[17, 88]`）只需同时抄下物理柜号 `17`，不复制显存、不重算前缀！

### 5. `len(seq) % block_size == 1` 的触发时机
- **`%` 是取余数（不是商），除数是 `block_size (256)`（不是块数）！**
- 例：`511 % 256 = 255`（还有 1 空位，不领）→ `512 % 256 = 0`（刚好塞满 2 盒，还没来新字，不领）→ **`513 % 256 = 1`**（溢出第 1 个新字没地放，立刻领第 3 盒！）。
- [block_manager.py L104](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L104)：`len(self.free_block_ids) >= (len(seq) % self.block_size == 1)` 利用 Python `True == 1, False == 0` 一行搞定判断。

### 6. 什么是“补算 Prefill”？为何 `L62` 故意 `range(seq.num_blocks - 1)` 少查最后 1 块？
以 `block_size = 256`、输入刚好 `512` token（2 个满块 `block 0` 和 `block 1`）走一遍时间线：
1. **时刻 0（收到请求）**：`len(seq) = 512`，此时回答的第 1 个字（第 513 个字）**还不存在**，所以此时**不需要 `block[2]`**。
2. **时刻 1（Prefill 前查 Prefix Cache，[L62](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L62)）**：
   - **关键事实**：KV Cache Block **只存 K 和 V，不存输出概率 `logits`**！想生出第 513 个字，GPU 必须把最后一个输入 token 送进网络算一遍拿到 `logits`。
   - 如果 2 块全命中跳过，待算切片 `seq[512:] = []`（0 个 token 进 GPU），根本吐不出第 1 个回答字！
   - 所以故意留最后 1 块不查缓存：`block 0`（前 256 字）跳过复用，`block 1`（后 256 字）**补算 Prefill** → 拿到 `logits` 生出第 513 个字！（W1 实验 2 跳过 2048 前缀、只补算 512 后缀，TTFT 从 `940 ms` 暴跌至 `397 ms`。）
3. **时刻 2（Prefill 结束 `postprocess`）**：把刚生出的第 513 个字 `append` 进 `seq.token_ids` → `len(seq)` 变成 `513`。
4. **时刻 3（下一轮 Decode `may_append`）**：发现 `513 % 256 == 1` → **此时才真正领 `block[2]`**，把第 513 个字送进 GPU 算 KV 并预测第 514 个字！

### 7. `eos: int = -1` 与 `num_kvcache_blocks: int = -1`
- 不同模型词表的结束符 ID（如 Qwen3 `<|im_end|> = 151645`）和不同显卡的显存块总数在定义 `Config` 时未知；
- 合法值恒为非负整数，因此用 **`-1` 作为未初始化占位符**，启动加载 `tokenizer` 和显存 Profiling 后再回填。

### 8. 全局显存池与 `preempt()`（踢人动作）的真相
- **全局共享**：整张卡只有 **1 个全局空闲池 `free_block_ids`**，A、B、C 所有请求一起抢块。
- **绝不为新人踢老人**：门口 `waiting` 来了新 Prefill 但显存不够（`can_allocate == -1`），只 `break` 留在门口干等，**绝不踢屋里正在 Decode 的请求**。
- **何时踢人？** 屋里 `running = [A, B, C]` 在 Decode 阶段各自变长，某一步老大哥 A 溢出新字要领块（`513 % 256 == 1`），撞上全局池空（`free == 0`），只能调用动词 **`self.preempt(running.pop())`** 把最晚进屋的 **`running[-1]`（C）** 踢出去腾块救 A！
- **`preempt(X)` 固定 4 步**（[scheduler.py L75-L79](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L75-L79)）：改 `WAITING` → 置 `is_prefill = True`（下次回来重算 Recompute）→ `deallocate(X)` 扒光并归还全部物理块 → `waiting.appendleft(X)` 插到 **`waiting[0]`（队头）** 优先等复活。

---

## 三、三大核心模块源码要点速查

| 文件 | 核心职责 | 最值得记住的精妙代码细节 |
|---|---|---|
| [sequence.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/sequence.py)（83 行） | 单条请求状态机、切块属性、`block_table` | **[L72-L83](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/sequence.py#L72-L83) `__getstate__`**：多卡 TP 进程间 pickle 通信时，Decode 阶段只传 **1 个 `last_token`** 不传完整 `token_ids`，大幅节省 IPC 带宽！ |
| [block_manager.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py)（120 行） | PagedAttention 分配回收 + Prefix Caching | ① **[L36-L41](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L36-L41) 链式哈希**：把前一块 hash 拼入当前块（因因果 Attention 依赖全部上文）；<br>② **[L53-L56](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L53-L56) 惰性驱逐**：`ref_count == 0` 放回 `free_block_ids` 队尾时**不清 hash**，新请求命中可直接从空闲池“复活”（[L85-L88](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L85-L88)），直到排到队头被新分配覆盖才删旧 hash（[L47-L49](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L47-L49)）；<br>③ **[L66](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L66) 防哈希碰撞**：命中后二次核对 `block.token_ids == token_ids`；<br>④ **[L69-L70](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/block_manager.py#L69-L70) 空闲块扣减**：命中 `used` 块（搭便车 `ref_count+1`）消耗 0 个空闲块（`num_new_blocks -= 1`）；命中 `free` 块（复活移出空闲池）仍消耗 1 个空闲块名额，不能减！ |
| [scheduler.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py)（92 行） | Continuous Batching 调度、Chunked Prefill、Preemption | ① **Prefill 优先且不与 Decode 混跑**（[L54-L55](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L54-L55)）；<br>② **Chunked Prefill**（[L42-L51](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L42-L51)）：仅允许队头第 1 条超长请求切块，算完最后一块才移入 `running` 并在 `postprocess` 吐首字（[L86-L87](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L86-L87)）；<br>③ **Decode 抢占 `while-else`**（[L60-L72](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L60-L72)）：LIFO 踢队尾保队头，防死锁防饿死；<br>④ **`postprocess` 才写回哈希**（[L83](file:///d:/2026.11zhangjinshuai/ai_infra_lab/nano-vllm/nanovllm/engine/scheduler.py#L83)）：确保 GPU 真正把 KV 写进显存后，才把该块暴露给后续请求复用。 |

---

## 四、W2 面试高频 8 问速答卡

1. **Prefix Caching 算 Block 哈希时，为什么一定要把上一块的 hash 拼进去？**
   - 自回归因果 Attention 中，第 $i$ 块的 K/V 依赖于前面所有 $0 \sim i-1$ 块的上下文；哪怕两句话第 $i$ 块文字完全相同，只要前面有任何 1 个 token 不同，K/V 数值就不一样。链式哈希保证必须从第 0 块开始完全前缀匹配才能命中。
2. **为什么请求释放物理块（`ref_count == 0`）时不立刻删除 Prefix Cache 映射？**
   - 采用**惰性驱逐（Lazy Eviction）**+ FIFO/LRU 队列：刚释放的块归还到 `free_block_ids` 队尾但保留 KV 数据与哈希索引；若近期新请求命中可直接从空闲池“复活”复用（比如多轮对话或 Agent 连续调用）；只有显存紧张、该块滚动到队头被重新分配时才真正擦除旧映射。
3. **如果某条请求的全部 Prompt 刚好填满整数个 Block 且全在缓存里，能 100% 跳过 Prefill 吗？**
   - 不能！KV Cache 只存每层 K/V，不存最后一位的 `logits`。至少要留最后 1 个 token（`nano-vllm` 简化为留最后 1 块）送进模型前向计算，才能算出 `logits` 采样生成第 1 个输出 token。
4. **Prefill 阶段新请求显存不够，会抢占正在 Decode 的请求吗？**
   - 不会。新请求会留在 `waiting` 队列等待；抢占（Preemption）只发生在 Decode 阶段，当 `running` 里的请求因序列变长需要追加新 Block、而全局空闲池耗尽时触发。
5. **Preemption 为什么踢 `running` 队尾（LIFO），踢完为什么要插到 `waiting` 队头？**
   - **踢队尾**：队头是最早进来的请求，最接近完成，保住它先跑完能立刻释放整串 KV 块，最大化系统吞吐并防止活锁；
   - **插 `waiting` 队头**：被抢占请求已付出重算代价，显存释放后必须优先调度它恢复执行，避免排到队尾饿死拉爆 P99 延迟。
6. **哈希碰撞了怎么办？**
   - 64 位 `xxhash` 理论上仍有极低概率碰撞，所以在 `can_allocate` 命中 `hash_to_block_id` 后，必须二次比对 `block.token_ids == seq.block(i)` 确保 token 内容完全一致。
7. **`nano-vllm` 里 `deallocate` 为什么倒序遍历 `reversed(seq.block_table)` 归还块？**
   - 这样排在前面的**公共前缀块**最后才被 `append` 到 `free_block_ids` 队尾（离队头最远），在显存淘汰时**最晚被覆盖、存活时间最长**，显著提高后续请求的前缀命中率！*(超加分的源码细节！)*
8. **面试官追问：`nano-vllm` 和正式版 `vLLM V1` 的调度器有哪些主要区别？**
   1. **混批能力**：`nano-vllm` 每步 Prefill 和 Decode 分开跑；正式版 vLLM V1 默认 **Unified / Mixed Batching**，把 Chunked Prefill 和 Decode 拼在同一个 step 里并行算，同时最大化算力利用并减少 Decode 饥饿；
   2. **Block 粒度**：`nano-vllm` 用 `block_size=256`（适配 FlashAttention）；正式版 vLLM 默认 `block_size=16`，内部碎片更小、Prefix Caching 粒度更细（且只需重算最后 1 个 token 而非整块）；
   3. **缓存淘汰**：`nano-vllm` 用简单 FIFO `deque`；正式版 vLLM V1 维护精细的 LRU Evictor（按时间戳+前缀深度淘汰）；
   4. **多级存储与特性**：正式版支持 KV Cache FP8 量化、投机解码、多模态、LoRA 及 P/D 分离 KV 传输。
