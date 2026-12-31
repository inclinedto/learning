# 双线总进度盘点 & 剩余项目冲刺清单（截至 2026-12-31）

> **一句话现状**：原定 4 个月计划里的两大底层地基已全部打穿——主线 A（`cad2sim` M1～M4）已完成约 **85%**，主线 B（`ai_infra_lab` W1～W4）已完成约 **45%**。接下来剩下的全部是直接往简历和 GitHub 上贴金的实战交付。

---

## 一、双线已完成进度全景盘点（100% 核对本机真实文件）

### 1. 主线 A：`cad2sim` 具身物理仿真与 Sim2Real（已完成 ≈ 85%）

| 阶段 | 状态 | 已落地的核心代码与硬核实测指标 | 复盘笔记 |
|---|:---:|---|---|
| **M1 (W1~W4)** | ✅ | MuJoCo 刚体惯量手算对账（相对误差 `6.56e-16`）、接触 `solref/timestep` 扫参画图、URDF 两连杆机械臂、STEP 水密网格焊接 + `BRepGProp` 解析惯量 | `cad2sim/docs/month1_review_notes.md` |
| **M2 (W5~W8)** | ✅ | 单零件 `cad2sim` v0 CLI + CoACD 凸分解（`preprocess_mode="off"` 修复小孔糊化）+ MJCF/URDF 双导出 + 50 工业件 6 进程压测（**`49/50 = 98%`**, `3.06 s/件`, 静置穿透 `0.001 mm`） | `cad2sim/docs/month2_review_notes.md` |
| **M3 (W9~W12)** | ✅ | STEP XCAF 多零件装配体 + 关节坐标系对齐 + **OpenUSD (`UsdPhysics`)** 导出 + SimReady 7 项合规校验（5 家族 10 装配体双引擎 **`10/10 = 100%`**，5 进程 `2.4×` 提速，修复 `SdfPath` 规范与欠阻尼甩门过冲） | `cad2sim/docs/month3_review_notes.md` |
| **M4 (W13~W14)** | ✅ | **100% 真机数据** SO-101 系统辨识（DeepMind `robotstudio_so101` + HF `lerobot/svla_so101_pickplace` + 8 线程 `mujoco.minimize.least_squares`），留出末端误差 **`19.11 mm → 2.88 mm` (↓84.9%)**；30 台漂移真机 DR 压测成功率 **`47.8% → 71.1% → 84.4%`** | `cad2sim/docs/month4_review_notes.md` |

### 2. 主线 B：`ai_infra_lab` 大模型推理 Infra 与后训练（已完成 ≈ 45%）

| 阶段 | 状态 | 已落地的核心代码与硬核实测指标 | 对应文件 |
|---|:---:|---|---|
| **W1：Roofline & 4090 vLLM 实测** | ✅ | `roofline_calc.py` + **AutoDL RTX 4090 真实跑完 `vLLM 0.36.0 (V1)` + `Qwen3-8B` (BF16 & FP8) 全套压测**，形成 6 大考点实测面试对账手册 | `ai_infra_lab/vllm_interview_notes.md` |
| **W2：`nano-vllm` 上半场** | ✅ | 精读 `Scheduler`、`BlockManager`、KV Cache 页表映射与 Prefix Cache 哈希机制 | `ai_infra_lab/w2_nanovllm_notes.md` |
| **W3：`nano-vllm` 下半场 & 论文** | ✅ | 精读 `ModelRunner`、`CUDA Graph`、`Triton store_kvcache`、Megatron TP + PagedAttention / RadixAttention / DistServe / 投机解码精要 | `ai_infra_lab/w3_nanovllm_and_papers.md` |
| **W4：CUDA 5 大概念 & Triton** | 🟡 **90%** | 笔记与 `Vector Add` / `Fused Softmax` / `FlashAttention 前向` 代码已写完；**仅差下次租 4090 顺手 10 秒实跑 GPU 吞吐记录** | `ai_infra_lab/w4_cuda_triton_notes.md` / `w4_triton_kernels.py` |

---

## 二、剩余必须完成的项目清单（按优先级排序）

### 🔥 P0：`cad2sim`「去玩具化」封箱（1～2 天，0 元 CPU）
- [ ] **A1. 真实第三方开源 STEP 零件验货**：从 ABC Dataset / GrabCAD 拉 **30～50 个真实机械 STEP 零件**跑 `cad2sim` CLI，统计真实通过率与失败归因写入 README。
- [ ] **A2. README 视觉门面 GIF**：离屏渲染生成 2 个 10 秒高清 GIF（SO-101 校准复现真机抓取；机柜开门拉抽屉 + 红色 CoACD 凸包）贴在 README 顶部。
- [ ] **A3. 公开 GitHub 仓库上线**：整理 `.gitignore`、许可证与 3 行一键复现命令，正式 Push。

### 🚀 P1：终极差异化核武器 `cad-rlvr`（主线 A + B 合体，1.5～2 周，4090 约 8～12h / ￥20～30）
- [ ] **B0. 先看 2 个短视频 + 出架构 Note**：刷 `DeepSeek R1 GRPO 原理动画` + `RLVR 可验证奖励`。
- [ ] **B1. 物理 Verifier 并发沙箱（本机 CPU 即可测通）**：带硬超时 + 独立子进程隔离的 4 层阶梯物理打分（可执行 → 水密合法 → 尺寸与重心防倾倒 → MuJoCo 静置零穿透）+ 多进程并发池加速压测。
- [ ] **B2. 构造参数化 CAD 任务集**：600～1000 条训练样例 + 100 条独立测试集。
- [ ] **B3. AutoDL 4090 真跑训练与消融（顺手 10 秒跑完 W4 Triton GPU！）**：用 `TRL` / `ms-swift` / `verl` 跑齐 `Base` / `LoRA SFT` / `仅几何 GRPO` / `+MuJoCo 物理校验 GRPO` 4 组消融曲线 + Reward Hacking 拦截案例。
- [ ] **B4. 量化部署与 P99 压测**：对最优模型做 FP8 / AWQ 量化，上 vLLM + 结构化输出对比 `BF16 vs 量化` 精度与 P99 延迟。

### ⭐ P2：1 个知名开源大仓 Merged PR（3～5 天穿插，0 元）
- [ ] 在 `lerobot` / `mujoco_menagerie` / `vllm` / `verl` / `CoACD` 中挑 1 个真实小痛点（文档、边界兼容、单测、报错提示）提交并跟进合入，拿到 `PR #xxxx merged` 背书。

### 🛠️ P3：选做加分项（严控止损线）
- [ ] **Isaac Sim 导入对照**（装环境超 2 小时立刻止损）：把 `.usda` 导入 Isaac Sim 跑一帧截图出 `MuJoCo vs Isaac Sim` 对比表。
- [ ] **双卡 `TP=2` vLLM 实测**（租 1 小时双 4090，约 ￥5）：实测 `TP=1` vs `TP=2` 吞吐与通信开销。

### 🎯 P4：求职收口（最后 1～2 周并行）
- [ ] LeetCode Hot 100 高频 60～80 题保持手感（每天 1～2 题）。
- [ ] 写 1～2 篇高辨识度技术长文发知乎 / 掘金 / GitHub Blog。
- [ ] 定稿 **A 版（具身仿真/Sim2Real）** 与 **B 版（AI Infra/RLVR/工业 AI）** 两版简历，开启社招投递。

---

## 三、推荐接下来 4 周落地排期

| 周次 | 核心动作 | 硬交付物 |
|---|---|---|
| **第 1 周** | **P0 封箱 `cad2sim`**（真实 ABC STEP 50 件验货 + 2 张 GIF 动图 + Push GitHub）+ 刷 GRPO/RLVR 2 个短视频 | `cad2sim` 公开精品仓上线 |
| **第 2 周** | **P1 前半段 `cad-rlvr`**（架构 Note + 带超时多进程 MuJoCo Verifier 沙箱 + 构造 800 条 CAD 任务集） | 本地跑通并发物理 Verifier + 加速比 |
| **第 3 周** | **P1 后半段（集中租 4090 一天）**：顺跑 W4 Triton GPU + 4 组 SFT/GRPO 消融 + vLLM 量化压测 | 真实 4090 训练曲线、消融表、量化 P99 对比表 + `cad-rlvr` 上线 |
| **第 4 周** | **P2 拿 1 个开源 PR** + 写 1 篇技术长文 + **定稿 A/B 双版简历** + Hot 100 收口 | 完整求职弹药库成型，开投！ |
