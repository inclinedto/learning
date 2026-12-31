# W4 核心笔记：CUDA 5 大概念、Triton 算子、FlashAttention 与全链路总图

> **配套代码**：[w4_triton_kernels.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/w4_triton_kernels.py)（含本地 CPU 原理验证 + AutoDL 4090 一键跑通 3 个 Triton 算子）
> **对应计划**：[plan_4months.md W4 主线 B](file:///d:/2026.11zhangjinshuai/ai_infra_lab/plan_4months.md#L38-L45)（第 1 月收官！）

---

## 一、W1～W4 终极全景总图（从 CPU 调度一路透视到 GPU 灶台）

> **先排 1 个同名坑**：
> - **KV Block（W2/W3）** = **HBM 大仓库里的存包柜**（存 256 个 token 的数据）；
> - **Thread Block（W4）** = **派给 SM 厨房干活的工人小组**（里面按 32 人分成 Warp）。

```mermaid
flowchart TD
    subgraph CPU["1. CPU 大脑层 (W2: Scheduler + BlockManager)"]
        S1["Sequence 请求队列: waiting / running"]
        S2["BlockManager 管理 132 个 KV Block (存包柜)"]
        S3["查 Prefix Cache 哈希 / Decode 溢出领新块 / 满池 preempt 踢队尾"]
        S4["ModelRunner 翻译地址: block_table=[17], slot_mapping=[17*256+6]"]
        S5["拷入固定区 graph_vars -> CPU 喊 1 声 CUDA Graph replay() (W3)"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph HBM["2. GPU 全局显存 HBM 大仓库 (W1: 24GB / 1008 GB/s 瓶颈!)"]
        H1["模型权重 (BF16 15.27 GiB / FP8 ~8.9 GiB)"]
        H2["全局 kv_cache 大池 (36层 x 132个KV Block x 256 Slot x 8头 x 128维)"]
    end

    subgraph SM["3. GPU 128个SM厨房 + 100KB SRAM灶台 (W4: CUDA / Triton / FlashAttention)"]
        K1["步骤A 算 QKV: 从 HBM 搬权重算新字 q,k,v (W1 Roofline 搬运瓶颈在这!)"]
        K2["步骤B 写 KV: Triton 派 Thread Block 按 slot_mapping 合并访存写入 Slot 6"]
        K3["步骤C 算 Attention: 按 block_table=[17] 把历史 KV 分块 Tiling 搬上 SRAM 灶台"]
        K4["32人 Warp 在灶台上无 Bank Conflict 一口气算完 QK^T -> Online Softmax -> xV"]
        K5["只把最终结果写回 + 残差累加 -> 送上 1楼...35楼 (中间矩阵绝不落 HBM!)"]
        K1 --> K2 --> K3 --> K4 --> K5
    end

    S5 --> K1
    H1 -. "每生成1字搬1遍权重 (Memory-Bound)" .-> K1
    K2 -. "纯归档存盘: 写入 0楼 17号柜 Slot 6" .-> H2
    H2 -. "顺着 block_table=[17] 读出 Slot 0~6" .-> K3
    K5 -->|"35楼出门 (1x4096) 乘 lm_head -> (1x151936) Softmax + Top-k 抽字"| P1["4. 回到 CPU postprocess(): 追加新字 + 满256登记哈希 + 逢 eos 释放 KV Block"]
    P1 -. "下一轮 Decode 循环" .-> S1
```

### 3 个极易混的核心关系（一表彻底锁定）
1. **硬件、工人、货物三分天下**：
   - **硬件**：128 个 SM 厨房（每个自带 ~100 KB 临时灶台 SRAM）+ 1 个 24 GB HBM 长期大仓库；
   - **工人**：`Grid → Thread Block → Warp (32人) → Thread`，由硬件轮流派到 128 个 SM 上并行干活；
   - **货物**：`KV Block` 与 `Slot` 全躺在 HBM 仓库里（Slot 是长期货架，**不是**临时存储，里面也没有工人）。
2. **为什么要每吐 1 个字搬一遍权重？**
   - SM 灶台只有 100 KB 装不下 16 GB 权重，只能逐层现搬现算。BF16 每字搬 `16.4 GB`（÷ `1008 GB/s ≈ 16.3 ms`）；FP8 权重减半，每字只搬 `~8.2 GB`（实测 `10.39 ms`，速度翻倍，HBM 空出的显存让 KV 池扩容 2.22×）。
3. **单层 5 步 + 3 个形状与两个 Softmax**：
   - 单层顺序：`RMSNorm → 搬权重算 q,k,v → 步骤 B（Triton 存盘进 HBM Slot）→ FlashAttention 在 SRAM 算完乘 Wo → 残差 + MLP 上楼`；
   - **两个 Softmax 别混**：
     - 层内 Softmax：形状 `1 × N`（句子长度），给前文每个字的相关性打分，立刻乘 `V` 变回 **`1 × 4096`** 语义向量传给下一楼；
     - 35 楼出口 Softmax：先把 `1 × 4096` 乘 `lm_head` 变成 **`1 × 151,936`**（词表大小），再做 Softmax + `top-k / top-p` 抽签吐字！

---

## 二、CUDA 5 大核心概念（面试标准口径）

1. **线程层级与 SIMT（`Grid → Thread Block → Warp → Thread`）**
   - `Warp` 是 GPU 调度最小单元（NVIDIA 固定 **32 线程**），同一拍执行同一条指令；
   - **Warp Divergence（分支发散）**：同 Warp 内遇到 `if / else` 走不同分支，未命中的线程只能空转掩码等待，吞吐折半。
2. **三级存储层级**
   - **Global Memory (HBM)**：24 GB，慢（~1 TB/s），全卡共享；
   - **Shared Memory (SRAM)**：每 SM ~100 KB，极快（~20+ TB/s），同 Thread Block 共享；
   - **Register（寄存器）**：最快，每 Thread 私有。
   - **核心优化心法**：尽量把反复读写的数据搬上 SRAM / Register，减少访问 HBM。
3. **合并访存（Memory Coalescing）**
   - 同 1 个 Warp 的 32 个线程访问 HBM 时，如果地址连续（如 `tl.arange(0, D)`），硬件合并成 1 次宽内存事务拉回；若随机跨步访问，拆成多次事务，带宽利用率暴跌 5～10×。
4. **Bank Conflict（共享内存银行冲突）**
   - Shared Memory 按每 4 字节切分成 **32 个独立 Bank**；32 个线程访问不同 Bank 或广播读**同一地址**均无冲突（1 周期）；若多线程同时访问**同一 Bank 的不同地址**则串行排队（最差慢 32×）。经典解法：二维数组列宽 +1 做 Padding 错开 Bank。
5. **算子融合（Kernel Fusion）**
   - 把原本多个独立算子（如 `Add + RMSNorm`、Softmax 的 `Max + Exp + Sum + Div`、Attention 的 `QK^T + Softmax + ×V`）融进 1 个 Kernel，在片上 SRAM/Register 一口气算完，彻底消灭中间结果往返 HBM 的读写瓶颈。

---

## 三、FlashAttention 核心原理（面试必问！）

- **标准 Attention 为何慢且爆显存？** 显式构造 $N \times N$ 矩阵 $S = QK^T$ 和 $P = \text{Softmax}(S)$ 并反复写回/读出 HBM，访存与显存复杂度均为 $O(N^2)$。
- **FlashAttention 两大核心技术**：
  1. **Tiling（分块）**：把 $Q, K, V$ 切成能塞进 SRAM 的小块（`BLOCK_M × D`、`BLOCK_N × D`），外循环固定一块 $Q_i$ 常驻片上，内循环流式搬入 $K_j, V_j$ 算局部得分；
  2. **Online Softmax（在线修正）**：不用等看完一整行，每来一块 $K_j, V_j$ 就动态更新局部最大值 $m$、分母 $l$ 与累加输出 $O$：
     $$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \quad \alpha = e^{m_{\text{old}} - m_{\text{new}}}$$
     $$l_{\text{new}} = l_{\text{old}} \cdot \alpha + \sum e^{S_{\text{tile}} - m_{\text{new}}}, \quad O_{\text{new}} = O_{\text{old}} \cdot \alpha + e^{S_{\text{tile}} - m_{\text{new}}} V_{\text{tile}}$$
     循环结束后统一 $O = O_{\text{new}} / l_{\text{new}}$ 写回 HBM！
- **收益**：HBM 额外显存从 $O(N^2) \to O(N)$，大幅减少 HBM 读写，提速 **2～4×**（且 Causal Mask 可直接跳过上三角未来块，再省一半计算与访存！）。

---

## 四、Nsight Compute (`ncu`) 读图 3 大必看指标

面试官问“你写完一个算子怎么用 Nsight Compute 定位性能瓶颈？”，直接按这 3 步答：

1. **先看 SOL（Speed of Light）：`Compute (SM) Throughput` vs `Memory Throughput`**
   - `Memory > 70%` 且 `Compute < 30%` → **Memory-Bound**（典型如 Vector Add、Softmax、Decode GEMV）→ 优化方向：算子融合、量化降字节数、向量化/合并访存；
   - `Compute > 70%` 且 `Memory < 40%` → **Compute-Bound**（典型如 Prefill GEMM）→ 优化方向：走 Tensor Core（`tl.dot` / FP8）、增大 Tile 尺寸提计算强度；
   - **两者都很低（如双双 < 40%）** → **Latency / Overhead Bound**（小 batch CPU launch 慢、Occupancy 太低或同步阻塞）→ 上 CUDA Graph、调小寄存器/Shared Memory 占用提升活跃 Warp 数。
2. **查 `Memory Workload Analysis`（访存健康度）**
   - 看 Global Load/Store 的 **Sector per Request / Coalescing 效率**（是否合并访存）；
   - 看 Shared Memory 的 **Bank Conflicts** 计数（是否严重排队）。
3. **查 `Occupancy`（SM 活跃度）与 `Warp Stall Reasons`（卡在哪等）**
   - `Achieved Occupancy` 过低 → 看是不是单线程寄存器用爆或每 Block Shared Memory 申请过大，导致一个 SM 同时塞不下几个 Block；
   - `Stall Long Scoreboard` 高 → 线程在干等 HBM 数据回来（访存延迟隐藏不够）；`Stall Barrier` 高 → 块内同步等待不均。

---

## 五、配套脚本一键运行指南

已为你准备好 [w4_triton_kernels.py](file:///d:/2026.11zhangjinshuai/ai_infra_lab/w4_triton_kernels.py)：
- **现在本机（无 GPU）即可跑**：`python d:\2026.11zhangjinshuai\ai_infra_lab\w4_triton_kernels.py` → 自动验证 Tiling + Online Softmax 与 `F.scaled_dot_product_attention` 的数学严格对齐；
- **下次租 AutoDL 4090（跑 M2 SFT 时顺手跑，0 额外机时！）**：传上去执行 `python w4_triton_kernels.py` → 10 秒跑通 `Vector Add`、`Fused Softmax`、`FlashAttention 前向` 三个真实 Triton GPU 算子，自动打印误差与带宽/耗时对比！
