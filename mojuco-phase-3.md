# CAD2Sim 第三阶段（M3）极简记忆笔记：从单零件到“能开能拉”的 OpenUSD 多关节资产

> 不背 API！这一章你只需要记住 **1 条装配体三格式流水线 + 5 个真实踩过的坑/原理锚点 + 1 张跨引擎对比表 + 1 组简历数字**，面试官问到装配体、OpenUSD、惯性主轴四元数或关节排障都能脱口而出。

---

## 一、M3 装配体 × 三格式导出流水线（脑子里只留这一条链）

```text
工业 STEP 装配体 (多零件 + 层级位姿, mm)
  │
  ├─① XCAF 装配树解析 (STEPCAFControl_Reader)
  │     └─ 递归累乘父子 TopLoc_Location ──→ 还原每个具名子零件的全局 B-rep (m)
  │
  ├─② 逐零件物理 & 几何处理（复用 M2）
  │     ├─ BRepGProp 解析微积分 ──→ 精确质量、质心、3×3 惯性张量
  │     ├─ BRepMesh + 焊接修复  ──→ visual.obj（人眼看）
  │     └─ CoACD 凸分解         ──→ collision_XX.obj（把柜体凹腔切通，抽屉才能插进去！）
  │
  ├─③ 关节坐标系对齐（全减 anchor）
  │     └─ 把子零件网格、碰撞体、质心全平移 (-anchor)，原点钉死在铰链/滑轨轴心！
  │
  ├─④ 一键三格式同步导出
  │     ├─ MuJoCo model.xml   (嵌套 <body> + fullinertia + 弧度 rad)
  │     ├─ ROS 2  model.urdf  (平级 <link> + <joint> + 弧度 rad)
  │     └─ OpenUSD model.usda (Stage/Prim/Xform + API Schema + 主惯量/四元数 + 角度 deg)
  │
  └─⑤ 双引擎自动化质检
        ├─ MuJoCo 4 项关节校验：mass_sanity / range_sweep(≥90%) / self_collision(<3.5mm) / gravity_droop
        └─ OpenUSD SimReady 7 项合规检查：米制 / Z-up / defaultPrim / ArticulationRootAPI / 正质量惯量 / 凸包 / 关节双端有效
```

---

## 二、5 个一辈子忘不掉的记忆锚点（面试直接当实战故事讲！）

### 锚点 1：为什么单零件 `STEPControl_Reader` 搞不定装配体？
* M2 的 `STEPControl_Reader.OneShape()` 会把机柜的柜框、门板、抽屉**全部拍扁成一整块无名铁疙瘩**——既丢了零件名，也丢了各自位姿。
* 工业标准用 **OpenCASCADE XDE/XCAF**（`cad2sim/assembly_io.py`）：沿着装配树递归往下钻，**一路把父子 `TopLoc_Location` 位姿矩阵相乘**，就能把“机柜 → 柜门 / 抽屉”精准拆回独立零件。

### 锚点 2：带抽屉的机柜，为什么离开 CoACD 第一帧直接炸飞？
* 机柜外框是一个**带空腔的凹盒子**，抽屉正好插在这个空腔里。
* 没做 CoACD 时，物理引擎给外框裹了一层“实心保鲜膜” → `t=0` 时抽屉和实心机柜剧烈重叠 → 巨大接触排斥力瞬间把抽屉发射上天！
* 用 CoACD 把凹腔四周实心壁切成凸块后，中间空腔畅通无阻；再配合**子零件局部原点钉死在关节轴心 `anchor`**（视觉/碰撞/质心全减 `anchor`），旋转门永不绕错圆心甩飞（`cad2sim/articulation.py`）。

### 锚点 3：用 UE5 + 材料力学，彻底打通 OpenUSD 与“主惯量 + 四元数”
* **OpenUSD 4 个核心词**：
  * **`Stage`** = 整个场景（UE5 Level / MJCF `<mujoco>`），顶头写死 `metersPerUnit = 1`、`upAxis = "Z"`；
  * **`Prim`** = 树路径节点（UE5 Actor），如 `/Asset_01_cabinet_std/door_panel`；
  * **`Xform`** = 带平移旋转的容器（UE5 SceneComponent / MJCF `<body>`）；
  * **`API Schema`** = **UE5 的 Add Component（贴组件标签）**，如 `PhysicsRigidBodyAPI`、`PhysicsMassAPI`、`PhysicsCollisionAPI`、`PhysicsArticulationRootAPI`。
* **为什么 OpenUSD 要对 $3\times 3$ 惯性张量做特征值分解？**
  * 这就是**材料力学“转坐标轴找形心主惯性轴，把惯性积消成 0”的 3D 升级版**！
    $$I = R \begin{bmatrix} I_1 & 0 & 0 \\ 0 & I_2 & 0 \\ 0 & 0 & I_3 \end{bmatrix} R^T$$
  * 3 个特征值 $(I_1, I_2, I_3)$ 存成 **`diagonalInertia`**（主转动惯量），3 个特征向量组成的旋转矩阵 $R$ 压缩成 4 数字的**四元数**存成 **`principalAxes`**（无万向节死锁、每毫秒动力学计算退化成 3 次标量乘，更快更稳）。
  * **四元数几何直觉**：绕单位轴 $\mathbf{u}$ 转 $\theta$ 角 $\Rightarrow q = (\cos\frac{\theta}{2},\; \mathbf{u}\sin\frac{\theta}{2})$。

### 锚点 4：写 OpenUSD 导出器亲手踩爆的 3 个生死坑（`cad2sim/usd_exporter.py`）
1. **🔥 旋转限位单位坑（头号杀手）**：MJCF 和 URDF 旋转关节限位全用**弧度（rad）**，而 OpenUSD `PhysicsRevoluteJoint` 严格用**角度（degree）**！忘调 `np.rad2deg()` 会让 `100°` 的柜门变成只能开 `1.74°` 的死门。
2. **🔥 `Sdf.Path` 严禁数字开头（现场真炸了！）**：工业 STEP 图号习惯以编号开头（`01_cabinet_std`），直接拼路径 `/01_cabinet_std` 会立刻抛 `Ill-formed SdfPath` 异常；必须经 `_usd_ident()` 清洗非法字符并加字母前缀 `Asset_`。
3. **负旋转轴 & 四元数顺序坑**：
   * `UsdPhysics` 的 `physics:axis` 只能写 `"X"` / `"Y"` / `"Z"` 正轴；要表达 `-Z` 轴旋转，需把 `localRot0 / localRot1` 绕正交轴（X 轴）旋 180°，即四元数 `(w=0, x=1, y=0, z=0)`；
   * `scipy` 返回四元数顺序是 `(x, y, z, w)`，OpenUSD `Gf.Quatf` 构造函数顺序是 **`(w, x, y, z)`**，且特征向量矩阵须先检查 $\det(R) > 0$（右手系）！

### 锚点 5：W2 阻尼比理论的现场大破案——“柜门甩门过冲撞框”！
* **事故现场**：首轮 10 装配体批量测试，**OpenUSD SimReady 10/10 全绿**，但 **MuJoCo 只有 8/10**——`01_cabinet_std` 和 `02_cabinet_tall` 报自碰撞 `10.55 mm` / `6.13 mm`！
* **排查过程**：静态检查 `q=0` 和抽屉推拉全是 `0` 碰撞；逐帧回放驱动过程抓出真相——**关门归零瞬间，`door_hinge` 因为 `kp=25, damping=1.2` 欠阻尼（$\zeta < 1$），猛甩过冲到了 `-2.4°`**，宽 370 mm 的门板外缘越过 `6 mm` 门缝狠狠拍进了柜框里！
* **一招根治**：将柜门铰链阻尼从 `1.2` 调到 **`5.0`**（等价于现实里给柜门装**阻尼缓冲铰链**）→ 过冲消失，**自碰撞从 `10.55 mm` 归零到 `0.00 mm`**，全套冲到 **`10/10 (100%)`**；再加 5 进程并行，耗时从 `178.4 s` 压到 **`75.1 s`（`2.4×` 加速）**！

---

## 三、一张表秒杀三大仿真格式差异（面试高频必考！）

| 对比维度 | MuJoCo (`MJCF .xml`) | ROS 2 (`URDF .urdf`) | NVIDIA Isaac Sim (`OpenUSD .usda`) |
|---|---|---|---|
| **节点组织方式** | **树形嵌套**（子 `<body>` 写在父里面） | **平级**（`<link>` 与 `<joint>` 独立写） | **平级 + 路径指针**（`Xform` 独立，`Joints` 用 `rel` 连线） |
| **惯性张量格式** | `fullinertia`: `Ixx Iyy Izz Ixy Ixz Iyz` | `<inertia>`: `ixx ixy ixz iyy iyz izz` | **主轴分解**：`diagonalInertia` (3) + `principalAxes` 四元数 (4) |
| **旋转关节限位单位** | **弧度 (rad)** | **弧度 (rad)** | **⚠️ 角度 (degree)** |
| **底座固定在世界上** | 根 `<body>` 不加 `<freejoint>` | 加 `world` link + `fixed` joint | `PhysicsFixedJoint` 故意留空 `body0`，只填 `body1` |
| **视觉与碰撞分离** | `contype="0"` (视觉) vs `group="3"` (碰撞) | `<visual>` vs `<collision>` | `purpose="render"` vs `purpose="guide"` + `PhysicsCollisionAPI` |

---

## 四、直接能抄进简历的一句话模板

> 扩展 `CAD2Sim` 管线至多零件带关节 STEP 装配体：基于 OpenCASCADE XCAF 解析装配层级与全局变换，自动完成关节坐标系对齐、CoACD 凹腔凸分解及 **`MJCF / URDF / OpenUSD (UsdPhysics)` 三格式同步导出**；构建 MuJoCo 4 项关节物理校验与 NVIDIA SimReady 7 项合规质检（5 进程并行提速 `2.4×`），在 5 大类 10 套工业/家具装配体（机柜、对开门、双抽屉、夹具、直线滑台）上实现**双引擎 `10/10 (100%)` 通过**，并定位修复了 OpenUSD 路径规范、角度单位及欠阻尼甩门过冲自碰撞等真实工程问题。

---

## 五、5 道 M3 面试自测题 + 推荐可视化科普视频

1. **为什么单零件的 `STEPControl_Reader` 读装配体会失效？XCAF 解析装配体的核心步骤是什么？**
2. **如果把一个带抽屉的机柜装配体导出到仿真器，没做 CoACD 会发生什么？导出关节时子刚体原点为什么要设在 `anchor`？**
3. **MJCF、URDF 和 OpenUSD 在“惯性张量表示”和“旋转关节限位单位”上有哪些最容易踩的坑？**
4. **OpenUSD 里的 `diagonalInertia` 和 `principalAxes` 是怎么从 $3\times 3$ 惯性张量算出来的？为什么物理引擎喜欢用主轴 + 四元数？**
5. **你们做装配体关节行程扫描时遇到过哪些真实的自碰撞 bug？怎么定位和修复的？**

> **补画面感 3 支神级短视频（抽空刷一遍，总共不到 45 分钟）**：
> - 四元数与 3D 旋转：B站搜 **`3Blue1Brown 四元数`** + 交互网页 [eater.net/quaternions](https://eater.net/quaternions)
> - 惯性张量与三条主轴：B站搜 **`Veritasium 贾尼别科夫效应`**
> - OpenUSD 组件直观画面：B站搜 **`Isaac Sim 资产 刚体 关节`** + [NVIDIA Learn OpenUSD](https://docs.nvidia.com/learn-openusd/latest/index.html)
