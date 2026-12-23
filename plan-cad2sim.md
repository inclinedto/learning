# CAD2Sim 打底、冲刺 sim2real：4 个月学习计划（2026-12-28 至 2027-04-25）

## 总原则

- **主线**：CAD2Sim 资产管线。做完就能投「仿真资产工程师」这类岗位，这是保底。
- **冲刺**：最后五周用 SO-101 机械臂做系统辨识和 sim2real 小闭环。
- **时间**：工作日每天 1 小时，周末 4 小时，每周约 9 小时，4 个月共约 150 小时。1 月和 4 月上旬工作忙，量已经压过；春节那周（2/1～2/7）停一周。
- **设备**：MuJoCo 用自己电脑的 CPU 就能跑。Isaac Sim 需要 RTX 显卡，在 AutoDL 租 4090，预计 20 小时左右。
- **仓库**：全程只用一个仓库 `cad2sim`，每个月末更新一次 README。

| 月份 | 主题 | 月底交付 |
|---|---|---|
| 1 月 | 仿真器和刚体力学 | 一份「刚体参数如何影响仿真」的实验笔记 |
| 2 月 | 单个零件的 CAD2Sim v0 | 命令行工具，批量跑 50 个零件的校验统计 |
| 3 月 | 装配体、关节、USD 和 Isaac | 带关节的 v1，MuJoCo 和 Isaac 的对比表 |
| 4 月 | sim2real 小闭环和求职材料 | 系统辨识误差对比，演示视频，简历 |

---

## 第 1 个月：仿真器和刚体力学（12/28～1/24）

- **第 1 周：MuJoCo 入门**
  - 跑一遍官方教程 [tutorial.ipynb](https://github.com/google-deepmind/mujoco/blob/main/python/tutorial.ipynb)。
  - 加载 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 里的几个模型，其中包括 SO-101（`robotstudio_so101`）。
  - 读 [MJCF 文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html)，搞清楚 body、joint、geom、inertial、actuator 各是什么。
- **第 2 周：刚体力学复习**
  - 质量、质心、惯性张量、平行轴定理、主轴；库仑摩擦和恢复系数。翻理论力学教材的刚体动力学章就行。
  - 手算三个物体的惯性张量：长方体、圆柱、L 形组合体。写成 MJCF，和 MuJoCo 编译出来的 `model.body_inertia` 对照。
- **第 3 周：接触和稳定性**
  - 读 MuJoCo 文档 [Computation](https://mujoco.readthedocs.io/en/stable/computation/index.html) 里讲接触、`solref`/`solimp`、时间步长的部分。
  - 做三个实验：自由落体、静置、穿透。扫一遍时间步长、摩擦和接触参数，画图看物体什么时候会抖、会穿模。
- **第 4 周：URDF**
  - 看 [ROS 2 URDF 教程](https://docs.ros.org/en/rolling/Tutorials/Intermediate/URDF/URDF-Main.html)。
  - 手写一个两连杆机械臂的 URDF，加上关节限位，用 MuJoCo 直接加载测试。

**交付**：一份实验笔记，带 4～5 张图。

**检查点**

- [ ] 能讲清楚物体为什么会抖、会穿模，以及怎么修
- [ ] 手算的惯性张量和 MuJoCo 的结果一致

---

## 第 2 个月：单个零件的 CAD2Sim v0（1/25～2/28，春节停一周）

- **第 1 周：STEP 转网格**
  - 用 OCP（CadQuery 底层）或 pythonocc 的 BRepMesh 做剖分，控制剖分精度。
  - 用 [trimesh](https://github.com/mikedh/trimesh) 检查网格是否水密，不水密就修。
- **第 2 周：物理属性**
  - 用 B-rep 的 `BRepGProp` 算精确的质量、质心和惯性，再用网格算一遍近似值，对比误差。
  - 建一张材料密度表。
- **第 3 周：碰撞体**
  - 用 [CoACD](https://github.com/SarahWeiii/CoACD) 做凸分解，和 V-HACD 对比。
  - 简单形状直接拟合成方块、圆柱这类基本体。
  - 记录凸包数量、耗时和精度之间的取舍。
- **第 4～5 周：导出和自动校验**
  - 导出 MJCF 和 URDF。
  - 在 MuJoCo 里自动跑五项测试：
    - 自由落体；
    - 静置 5 秒，速度低于阈值算不抖；
    - 最大穿透深度；
    - 三个物体堆叠；
    - 能量是否异常。
  - 做成命令行工具：`cad2sim part.step --material steel`，输出模型文件和一份校验报告。
  - 从 [ABC 数据集](https://deep-geometry.github.io/abc-dataset/) 里挑 50 个零件批量跑，统计通过率和失败原因。

**交付**：命令行工具，加上 50 个零件的统计结果。

**检查点**

- [ ] 网格近似算出的惯性参数和 B-rep 精确值的误差有统计
- [ ] 50 个零件的通过率和主要失败原因写进 README

---

## 第 3 个月：装配体、关节、USD 和 Isaac（3/1～3/28）

- **第 1 周：解析装配体**
  - 用 OCC 的 XCAF 读出 STEP 装配体里的零件和位姿。
  - 关节类型和轴向参考 [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset) 装配数据集里的关节标注。
  - 整体流程参考 [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot)。
- **第 2 周：生成带关节的模型**
  - 生成带铰链、滑轨的 URDF 和 MJCF，包括关节限位和父子坐标系。
  - 新增四项校验：关节行程扫一遍、自碰撞、重力下垂、质量合理性。
  - 用 [PartNet-Mobility](https://sapien.ucsd.edu/browse) 里带关节的物体测试，比如柜门、抽屉。
- **第 3 周：OpenUSD**
  - 学 NVIDIA 的 [Learn OpenUSD](https://docs.nvidia.com/learn-openusd/latest/index.html)，重点是 stage、prim，以及 UsdPhysics 里的质量、碰撞和关节。
  - 把资产导出成 USD，对照 SimReady 规范写一份检查清单。
- **第 4 周：Isaac Sim**
  - 在 AutoDL 4090 上导入同一批资产，跑同样的校验，做一张 MuJoCo 和 Isaac 的差异对比表。
  - 云上装不上 Isaac 就只做 MuJoCo，不要卡在环境上。

**交付**：带关节的 v1，加上两个引擎的对比表。

**检查点**

- [ ] 至少 10 个带关节的物体通过全部校验
- [ ] 同一资产在两个引擎里的差异有表格和解释

---

## 第 4 个月：sim2real 小闭环和求职材料（3/29～4/25）

- **第 1 周：读论文，跑参考**
  - [Domain Randomization](https://arxiv.org/abs/1703.06907)（Tobin 2017）和 [Dynamics Randomization](https://arxiv.org/abs/1710.06537)（Peng 2018）。
  - [LeRobot](https://github.com/huggingface/lerobot) 的 SO-101 文档。
  - 跑一遍 MuJoCo Playground 里的 SO-101 系统辨识示例。
- **第 2 周：系统辨识（不用买硬件）**
  - 下载公开的 LeRobot SO-101 真机数据集，把记录的关节目标放进 MuJoCo 回放。
  - 用 `mujoco.minimize.least_squares` 逐个关节拟合增益、阻尼、摩擦和转子惯量。
  - 留一部分数据不参与拟合，对比辨识前后末端位置的误差。
  - 代码自己写，写完再和 [so101-arm-twin](https://github.com/VatoLabs/so101-arm-twin) 的结果对照。
- **第 3 周：真机闭环（需要硬件）**
  - 买一只 SO-101 从动臂，国外套件 199 美元起，国内按淘宝实价。
  - 用自己的机械臂录数据、做辨识。
  - 在 MuJoCo 里加域随机化，用 [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) 的 PPO 训一个「伸手到目标点」的策略，放到真机上跑，记录成功率。
  - 不买硬件的话，这周改做智能体自动修复：校验不通过时，让大模型改碰撞体或参数，重跑直到通过。
- **第 4 周：求职材料**
  - README 配动图，录演示视频，写一篇博客，改简历。

简历示例：

> 搭建 CAD2Sim 资产管线：从 STEP 零件和装配体自动生成 MJCF、URDF、USD，包括凸分解碰撞体、B-rep 精确惯性参数和关节；在 MuJoCo 中自动完成 5 项刚体校验，50 个零件通过率 X%。对 SO-101 机械臂做系统辨识，末端误差从 A 毫米降到 B 毫米。

**检查点**

- [ ] 辨识前后的末端误差对比，用的是留出来的数据
- [ ] 演示视频和博客发出去
- [ ] 简历更新完成

---

## 4 月底怎么决定投哪类

- **做完了真机闭环**（自己的机械臂、有辨识数据、有真机策略成功率）：投仿真算法和 sim2real 的入门岗。
- **只用公开数据做了辨识**：主投仿真资产和 CAD2Sim 方向，sim2real 那部分当作项目亮点写进简历。
- 标着「27 届校招」的岗位投不了，盯社招。

## 搜岗位用的关键词

CAD2Sim 不是招聘里的标准叫法，搜职位名和工具名更准：

- **职位名**：仿真资产工程师、具身仿真工程师、仿真算法工程师、Real2Sim 算法工程师、仿真平台开发工程师、合成数据工程师、机器人仿真工程师、数字孪生工程师、虚拟调试工程师
- **工具和格式**：Isaac Sim、Isaac Lab、Omniverse、MuJoCo、URDF、MJCF、OpenUSD、SimReady、Gazebo、PhysX
- **工作内容**：仿真资产、碰撞体、凸分解、惯量、系统辨识、域随机化、3DGS 场景重建

## 这 4 个月不碰的

CUDA 算子、推理引擎源码、有限元、强化学习理论推导（只学会用 PPO）。ROS2 留一个周末，学到节点和话题这些概念就够了。
