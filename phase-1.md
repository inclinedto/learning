# AutoDL 4090 实战手册：Qwen3-8B + vLLM 推理压测（2 小时 / 花费 < ¥6）

> 目标：亲手验证你刚学完的 **显存容量账、Roofline 拐点、Prefix Caching、KV Cache 抢占（Preemption）、FP8 量化提速**，并产出一份对照实测报告。

---

## 阶段 0：开机前（在本地 0 元完成）

1. 先在本机运行 `python roofline_calc.py`，记住你算出来的理论值：
   - **Qwen3-8B (BF16)**：权重 ~16.4 GB，单 Token KV Cache = **144 KB**，单请求（512+256）~108 MB。
   - **Batch=1 理论 TPOT 下界**：~16.4 ms（实际按 ~75–85% 带宽利用率，预计 **19～23 ms/tok，约 45～52 tok/s**）。
   - **Batch=1 → 32**：理论总吞吐暴涨约 **20～30 倍**！

---

## 阶段 1：AutoDL 选卡与环境初始化（约 15 分钟）

### 1.1 租卡避坑要点
- **GPU**：选 **RTX 4090（24GB）**（按量计费约 ¥2/小时，选有空闲卡的区即可）。
- **镜像**：选官方基础镜像 **PyTorch 2.4+ / Python 3.10+ / CUDA 12.4**。
- **⚠️ 铁律**：模型和缓存**全部放数据盘 `/root/autodl-tmp`**！系统盘只有 30GB，塞一个 8B 模型就会直接爆盘报错。

### 1.2 开机后一条龙装环境 & 下模型（走国内源，极快）
打开 AutoDL 终端（SSH 或 Jupyter Terminal），逐段执行：

```bash
# 1. 把缓存和模型目录全部指到数据盘
mkdir -p /root/autodl-tmp/models /root/autodl-tmp/cache
export HF_HOME=/root/autodl-tmp/cache
export MODELSCOPE_CACHE=/root/autodl-tmp/cache

# 2. 用清华源装 vLLM 和 modelscope
pip install -U vllm modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 从魔搭极速下载 Qwen3-8B（约 16GB，AutoDL 内网一般 2~3 分钟下完）
modelscope download --model Qwen/Qwen3-8B --local_dir /root/autodl-tmp/models/Qwen3-8B
```

*(如果想顺便做实验 4 的 FP8 量化对照，额外下这一份约 8.5GB，4090 原生支持 FP8)：*
```bash
modelscope download --model Qwen/Qwen3-8B-FP8 --local_dir /root/autodl-tmp/models/Qwen3-8B-FP8
```

---

## 阶段 2：4 组核心实验（约 60～90 分钟）

建议开 **两个终端窗口**（或用 `tmux`）：**终端 A** 跑 `vllm serve` 看实时日志（重点盯 `KV cache usage` 和 `Preempted`），**终端 B** 跑压测命令和 `nvidia-smi dmon`。

### 实验 1：并发阶梯压测（验证 Roofline 白嫖算力！）

**终端 A 启动 vLLM（BF16）：**
```bash
vllm serve /root/autodl-tmp/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --no-enable-prefix-caching
```
> 启动日志里**立刻记录两行关键数字**，和 `roofline_calc.py` 对账：
> 1. `Model loading took XX GB`（权重真实占用）
> 2. `Available KV cache memory: XX GiB` & `GPU KV cache size: XXXXX tokens`（大厅真实容量！）

**终端 B 依次跑并发 `1` / `4` / `16` / `32`（输入 512，输出 256）：**
```bash
for c in 1 4 16 32; do
  echo "====== Concurrency = $c ======"
  vllm bench serve \
    --backend openai \
    --model qwen3-8b \
    --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 256 \
    --num-prompts $((c * 2)) \
    --max-concurrency $c
done
```
> **重点记录 3 个数**：`Mean TTFT (ms)`、`Mean TPOT (ms)`、`Output token throughput (tok/s)`。
> 你会亲眼看到：从并发 1 到 32，单人 TPOT 只慢了一点点，但整机总吞吐暴涨十几倍！

---

### 实验 2：Prefix Caching 魔术（模拟你熟悉的 RAG / Agent 长系统提示词）

先按 `Ctrl+C` 停掉终端 A，**把 `--no-enable-prefix-caching` 改成 `--enable-prefix-caching` 重启**（vLLM 新版默认开启，这里显式写出来方便对照）：

**先在关缓存状态下跑 1 次（或者直接对照下面开/关两次）：**
```bash
# 输入总长 2560，其中前 2048 个 token 是完全共享的公共前缀！
vllm bench serve \
  --backend openai \
  --model qwen3-8b \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 2560 \
  --random-output-len 64 \
  --random-prefix-len 2048 \
  --num-prompts 32 \
  --max-concurrency 8
```
> 对比**关缓存 vs 开缓存**的 `Mean TTFT (ms)` 和终端 A 日志里的 `Prefix cache hit rate`——你会亲眼看到首字延迟断崖式下跌！

---

### 实验 3：故意把 KV Cache 压爆，亲眼看 Preemption（抢占重算）！

**终端 A 故意把显存压紧重启（只留很小大厅）：**
```bash
vllm serve /root/autodl-tmp/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --port 8000 \
  --gpu-memory-utilization 0.78 \
  --max-model-len 4096 \
  --no-enable-prefix-caching
```

**终端 B 猛打 32 并发长文本：**
```bash
vllm bench serve \
  --backend openai \
  --model qwen3-8b \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 512 \
  --num-prompts 64 \
  --max-concurrency 32
```
> 紧盯终端 A 日志！你会亲眼看到：
> - `GPU KV cache usage` 飙到 **99%～100%**
> - 蹦出警告：`Sequence group ... is preempted by PreemptionMode.RECOMPUTE`
> - 同时终端 B 的 `P99 TPOT` 瞬间爆炸！以后面试官问“KV Cache 满了怎么办”，你直接讲这段实操现象！

---

### 实验 4（加餐，10 分钟）：FP8 量化对照（验证“后厨砍半、大厅暴涨、吐字翻倍”）

**终端 A 换成 `Qwen3-8B-FP8` 启动：**
```bash
vllm serve /root/autodl-tmp/models/Qwen3-8B-FP8 \
  --served-model-name qwen3-8b-fp8 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --no-enable-prefix-caching
```
**终端 B 再跑一遍并发 `1` 和 `32`：**
```bash
for c in 1 32; do
  vllm bench serve \
    --backend openai \
    --model qwen3-8b-fp8 \
    --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 256 \
    --num-prompts $((c * 2)) \
    --max-concurrency $c
done
```
> 对比实验 1：权重从 ~16.4 GB 降到 **~8.5 GB**，KV 池容量直接翻近 **3 倍**，并发 1 的 TPOT 几乎砍半！

---

## 阶段 3：立刻关机释放！& 填写你的 1 月实测报告

跑完立刻把终端输出复制回本地，**在 AutoDL 控制台点“关机”或“释放实例”**（数据盘不保留的话直接释放，一分钱不浪费）。

### 我的 1 月实测对账表（填完就是交付物②）

| 场景 | 理论 TPOT (ms) | 实测 Mean TPOT (ms) | 理论/实测比 | 实测 TTFT (ms) | 实测总吞吐 (tok/s) | 观察到的现象 / 归因 |
|---|---:|---:|---:|---:|---:|---|
| BF16, 并发=1 | 16.4 | | | | | |
| BF16, 并发=4 | 16.6 | | | | | |
| BF16, 并发=16 | 17.7 | | | | | |
| BF16, 并发=32 | 19.1 | | | | | |
| Prefix Caching 关 vs 开 | — | | — | | | |
| 压爆 KV (`util=0.78`) | — | | — | | | 是否触发 Preemption？ |
| FP8, 并发=1 / 32 | 8.2 / 10.9 | | | | | 对比 BF16 显存与提速 |


"""
AI Infra 1月交付物①：大模型显存与 Roofline 吞吐/延迟理论计算脚本
默认配置：Qwen3-8B + NVIDIA RTX 4090 (24GB)
可直接运行：python roofline_calc.py
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str
    params_b: float         # 参数量 (Billion)
    n_layers: int           # 层数
    d_model: int            # 隐藏层宽度
    n_heads: int            # Q 头数
    n_kv_heads: int         # KV 头数 (GQA)
    head_dim: int           # 单头维度
    weight_bytes: float = 2.0   # 权重精度字节数：BF16=2, FP8/INT8=1, INT4=0.5
    kv_bytes: float = 2.0       # KV Cache 精度字节数：BF16=2, FP8=1


@dataclass
class GPUConfig:
    name: str
    vram_gb: float          # 显存容量 (GB)
    bw_gb_s: float          # 显存带宽 (GB/s)
    tflops: float           # 对应精度的稠密算力 (TFLOPS)
    vram_util: float = 0.90 # vLLM --gpu-memory-utilization
    overhead_gb: float = 1.0 # 激活值与 CUDA Graph 预留开销 (GB)


# 预设模型与显卡（Qwen3-8B 真实 config.json 参数）
QWEN3_8B_BF16 = ModelConfig("Qwen3-8B (BF16)", 8.2, 36, 4096, 32, 8, 128, weight_bytes=2.0, kv_bytes=2.0)
QWEN3_8B_FP8 = ModelConfig("Qwen3-8B (FP8)", 8.2, 36, 4096, 32, 8, 128, weight_bytes=1.0, kv_bytes=2.0)
RTX_4090_BF16 = GPUConfig("RTX 4090 (24GB)", vram_gb=24.0, bw_gb_s=1008.0, tflops=165.2)
RTX_4090_FP8 = GPUConfig("RTX 4090 (24GB, FP8)", vram_gb=24.0, bw_gb_s=1008.0, tflops=330.3)


def analyze(model: ModelConfig, gpu: GPUConfig, input_len: int = 512, output_len: int = 256, batches=(1, 4, 16, 32, 64)):
    seq_len = input_len + output_len
    weight_gb = model.params_b * model.weight_bytes
    kv_per_tok_bytes = 2 * model.kv_bytes * model.n_layers * model.n_kv_heads * model.head_dim
    kv_per_tok_kb = kv_per_tok_bytes / 1024
    kv_per_req_gb = (kv_per_tok_bytes * seq_len) / (1024 ** 3)

    avail_kv_gb = gpu.vram_gb * gpu.vram_util - weight_gb - gpu.overhead_gb
    max_tokens_in_kv = int((avail_kv_gb * (1024 ** 3)) / kv_per_tok_bytes) if avail_kv_gb > 0 else 0
    max_concurrency = int(avail_kv_gb / kv_per_req_gb) if avail_kv_gb > 0 else 0
    ridge_point = (gpu.tflops * 1000) / gpu.bw_gb_s  # FLOPs / Byte

    print(f"\n================ {model.name} @ {gpu.name} ================")
    print(f"权重显存: {weight_gb:.2f} GB | 可用 KV 显存(估算): {avail_kv_gb:.2f} GB")
    print(f"单 Token KV Cache: {kv_per_tok_kb:.1f} KB | 单请求({seq_len} tok): {kv_per_req_gb*1024:.1f} MB")
    print(f"KV 池上限: ~{max_tokens_in_kv:,} tokens | 理论最大并发(满长): ~{max_concurrency} 路")
    print(f"硬件 Roofline 拐点: {ridge_point:.1f} FLOPs/Byte")

    # 估算单请求 Prefill (TTFT 下界，假设单请求输入 input_len)
    prefill_flops = 2 * (model.params_b * 1e9) * input_len
    ttft_compute_ms = (prefill_flops / (gpu.tflops * 1e12)) * 1000
    ttft_mem_ms = (weight_gb / gpu.bw_gb_s) * 1000
    print(f"单请求 Prefill({input_len} tok) 理论 TTFT 下界: {max(ttft_compute_ms, ttft_mem_ms):.1f} ms")

    print(f"\n{'Batch':>6} | {'KV总占(GB)':>10} | {'搬运耗时(ms)':>12} | {'计算耗时(ms)':>12} | {'理论TPOT(ms)':>12} | {'理论总吞吐(tok/s)':>17} | 瓶颈")
    print("-" * 92)
    for b in batches:
        kv_total_gb = b * kv_per_req_gb
        # Decode 单步：搬 1 遍权重 + 读当前活跃 KV（按平均长度 input_len + output_len/2 估算）
        avg_kv_read_gb = b * (kv_per_tok_bytes * (input_len + output_len / 2)) / (1024 ** 3)
        t_mem_ms = ((weight_gb + avg_kv_read_gb) / gpu.bw_gb_s) * 1000
        t_math_ms = ((2 * model.params_b * 1e9 * b) / (gpu.tflops * 1e12)) * 1000
        tpot_ms = max(t_mem_ms, t_math_ms)
        throughput = b / (tpot_ms / 1000)
        bound = "OOM/抢占风险" if kv_total_gb > avail_kv_gb else ("Compute" if t_math_ms > t_mem_ms else "Memory")
        print(f"{b:>6} | {kv_total_gb:>10.2f} | {t_mem_ms:>12.2f} | {t_math_ms:>12.2f} | {tpot_ms:>12.2f} | {throughput:>17.1f} | {bound}")


if __name__ == "__main__":
    analyze(QWEN3_8B_BF16, RTX_4090_BF16, input_len=512, output_len=256)
    analyze(QWEN3_8B_FP8, RTX_4090_FP8, input_len=512, output_len=256)
