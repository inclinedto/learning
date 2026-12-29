# CAD2Sim × MuJoCo 第一阶段全景复盘笔记（W1～W4）

> 这份笔记把 **W1（MuJoCo 架构）→ W2（刚体动力学与数值稳定性）→ W3（URDF 与机械臂关节）→ W4（STEP 剖分、水密修复与 B-rep 精确惯量）** 的全部底层原理、实测数据与踩坑经验串成一张完整地图，方便随时 5 分钟复习与面试前速刷。

---

## 一、MuJoCo 架构直觉（W1）

### 1. 大一统工程类比：前端 / 结构力学求解器 ↔ MuJoCo
| 你熟悉的领域 | MuJoCo 物理仿真 |
|---|---|
| **HTML + CSS** / 有限元 `.inp` | **MJCF（`.xml`）/ URDF**：声明式描述静态骨骼与物理属性 |
| 编译后的页面模板 / 刚度矩阵模型 | **`MjModel`**：编译后的静态物理常量（不可变蓝图） |
| React State / 节点实时位移向量 | **`MjData`**：每步实时变化的 `qpos` 位姿、`qvel` 速度、接触力 |
| Next.js 业务逻辑 / 求解器时程积分 | **`mj_step()` 主循环**：读状态 → 给 `data.ctrl` → 推演下一帧 |

* **核心架构优势**：正因为**静态蓝图（`MjModel`）与动态状态（`MjData`）彻底分离**，后续做批量校验或 RL 训练时，可以只加载 1 份 `MjModel`、配几百上千份 `MjData` 并发运行。
* **5 个核心骨架标签（其余当字典查 XML Reference，绝不死背）**：
  * `<body>`（树形嵌套坐标系，父动子随）、`<geom>`（几何与碰撞）、`<joint>`（自由度：`hinge / slide / freejoint`）、`<inertial>`（质量/质心/惯量）、`<actuator>`（驱动电机）；
  * `<default class="xxx">` 就像 **CSS 类选择器**，写一次样式全模型继承。
* **高频实用操作**：
  * **热重载调模**：`python -m mujoco.viewer --mjcf=xxx.urdf`，编辑器保存后窗口按 **`Ctrl + L`**（或点 `Reload`）秒更新；
  * **交互拽物体**：双击选中刚体 → 按住 **`Ctrl + 右键`** 直接施加外力拖拽；`Space` 暂停、`Backspace` 重置；
  * **正视相机设置**：`viewer.cam.lookat`、`distance`、`azimuth`（`0 / 90 / -90 / 180` 四方向正视）、`elevation = 0`（水平平视）。

---

## 二、刚体动力学与接触数值稳定性（W2）

### 1. 惯性张量与三维平行轴定理
* **长方体**（全长 $L_x, L_y, L_z$，注意 MuJoCo `size` 填**半长**）：
  $$I_x = \frac{1}{12}m(L_y^2 + L_z^2),\quad I_y = \frac{1}{12}m(L_x^2 + L_z^2),\quad I_z = \frac{1}{12}m(L_x^2 + L_y^2)$$
* **实心圆柱**（半径 $r$、全高 $h$ 沿 Z 轴；MuJoCo `size="r h/2"`）：
  $$I_x = I_y = \frac{1}{12}m(3r^2 + h^2),\quad I_z = \frac{1}{2}mr^2$$
* **三维平行轴定理（组合体必备）**：子块 $i$ 质心相对组合体总质心的偏移 $\mathbf{r}_i = \mathbf{c}_i - \mathbf{c}_{\text{total}}$：
  $$\mathbf{I}_{\text{total}} = \sum_i \Big[\mathbf{I}_i + m_i\big((\mathbf{r}_i \cdot \mathbf{r}_i)\mathbf{E}_3 - \mathbf{r}_i \mathbf{r}_i^T\big)\Big]$$
* **主轴旋转真相**：不对称组合体（如 L 形支架）会产生**非对角惯性积（$I_{xz} \neq 0$）**，说明惯性主轴已发生倾斜；MuJoCo 内部始终对角化存储为 **主惯量 `body_inertia`（3 个特征值）+ 主轴四元数 `body_iquat`**（实测手算与 MuJoCo 误差仅 `6.56e-16`）。

### 2. 接触求解器参数（用结构动力学单自由度弹簧振子秒懂！）
回顾单自由度弹簧振子方程：$\ddot{x} + 2\zeta\omega_n \dot{x} + \omega_n^2 x = 0$。MuJoCo 的接触模型核心参数是 **`solref = [timeconst, dampratio]`**：
* **`timeconst`（时间常数，秒，默认 `0.02`）**：相当于固有周期量级（$k \propto 1/\text{timeconst}^2$，把穿模拉回 0 的特征时间）。
  * **越小 → 接触越硬 → 穿模越浅**；**越大 → 越软（像海绵）→ 穿模越深**（实测 `5ms → 200ms`，100mm 方块穿透深度从 **`1.32 mm` 暴涨到 `208.69 mm`** 穿穿地板！）。
  * **稳定性铁律**：须满足 $\text{timeconst} > 2 \times \text{timestep}$。
* **`dampratio`（阻尼比 $\zeta$，默认 `1.0`）**：
  * `< 1`（欠阻尼，如 `0.1`）：反复弹跳不停（指数衰减正弦波 $e^{-\zeta\omega_n t}\cos(\omega_d t)$）；
  * `= 1`（临界阻尼）：最快停稳且不弹跳；
  * `> 1`（过阻尼）：像陷进泥潭缓慢下沉。
* **摩擦三参数 `friction = [slide, torsion, roll]`**：
  1. `slide`：库仑滑动摩擦 $\mu$（斜面临界 $\mu = \tan\theta$，30° 临界 `0.577` 实测精确对齐）；
  2. `torsion`：扭转摩擦（防止夹爪夹住偏心长杆时原地打转耷拉）；
  3. `roll`：滚动摩擦。
  * **工程必踩坑**：MuJoCo 默认 `condim="3"` **只算滑动摩擦**；想让 `torsion` 生效必须设 **`condim="4"`**，想连 `roll` 一起算设 **`condim="6"`**！

### 3. 为什么从 `Euler` 改成 `implicitfast` 变化天壤之别？
以带强阻尼刹车的物体 $m\dot{v} = -cv$ 为例（设 $m=1, v_t=10, c=250, \Delta t=0.01 \implies c\Delta t = 2.5$）：

* **显式 `Euler`（用当前速度 $v_t$ 算阻力）**：
  $$v_{t+1} = (1 - c\Delta t)\, v_t = (1 - 2.5) v_t = -1.5\, v_t$$
  结果：$10 \to -15 \to +22.5 \to -33.75 \to \infty$ **原地爆炸！**（只要 $c\Delta t > 2$ 必发散！）
* **隐式 `implicitfast`（用下一步未知速度 $v_{t+1}$ 算阻力并移项求解）**：
  $$v_{t+1} = v_t - c\Delta t\, v_{t+1} \implies v_{t+1} = \frac{1}{1 + c\Delta t}\, v_t = \frac{1}{3.5}\, v_t$$
  结果：$10 \to 2.86 \to 0.82 \to 0.23 \to 0$ **稳稳刹停！** 因为 $\frac{1}{1+c\Delta t}$ 永远落在 $(0,1)$，自带防爆刹车（推广到多体矩阵即求解 $(\mathbf{M} + \Delta t\,\mathbf{D})\mathbf{v}_{t+1} = \mathbf{M}\mathbf{v}_t + \Delta t\,\mathbf{f}$）。

* **排障口诀**：物体**微抖 / 炸飞** → 切 `implicitfast`、减小 `timestep`、查过小质量/惯量、查初始穿模；物体**陷地穿模** → 减小 `solref.timeconst`、提高凸分解精度。

---

## 三、URDF vs MJCF 与机械臂关节校验（W3）

| 维度 | **URDF（`.urdf`，ROS 通用交换格式）** | **MJCF（`.xml`，MuJoCo 满配格式）** |
|---|---|---|
| **写法** | 扁平平铺，靠 `<parent>` / `<child>` 名字相连 | 嵌套树形（像 HTML `<div>` 套 `<div>`） |
| **能力** | 只管纯机械结构（无电机、无灯光、不支持闭环连杆） | 全家桶（自带电机、传感器、闭环约束、求解器参数） |

**URDF 导入 MuJoCo 的 4 个真实大坑**：
1. **`fixed` 关节自动合并（`fusestatic`）**：末端固定小零件会被自动用平行轴定理融进父 body（实测 4 个 link 编译后 `nbody` 少 1 个，`link2` 质量从 `1.20` 变成 `1.25 kg`）。
2. **默认丢弃 `<visual>`**：默认 `discardvisual="true"`，只写 visual 没写 collision 会隐身。
3. **单位陷阱（`mm` → `m`）**：工业 CAD 常用毫米，物理引擎严格 SI 米制；忘缩放 1000 倍 → **质量暴涨 $10^9$ 倍、惯量暴涨 $10^{15}$ 倍**！
4. **父子关节初始自碰撞锁死**：若底座与大臂 `<collision>` 重叠几厘米，关节直接被锁死在 `0°` 动弹不得！必须留足装配间隙或配置 `<contact><exclude .../></contact>`。

---

## 四、STEP 实体剖分、水密修复与 B-rep 精确惯量（W4）

### 1. 3D 网格的真身与「水密（Watertight）」原理
任何 3D 网格在计算机里都是**两张表**：`vertices`（顶点坐标 + 身份证号）和 `faces`（三角形 3 个顶点编号）。
* **水密标准**：封闭外壳里，**每一条三角形的边必须被【恰好 2 个三角形】共享**；只连 1 个面就是裂缝（漏水），导致散度定理算出的体积/惯量全错。
* **为什么 OpenCASCADE 剖出来的原始网格 100% 非水密（`raw_watertight = False`）？**
  因为 OpenCASCADE 逐个 `Face` 独立剖分，相邻两面的公共边界点虽然**坐标一模一样**，但发了**两套不同的顶点编号**（如 `#0/#1` 和 `#3/#4`），拓扑上是裂开的两张散纸片！
* **修法**：调用 `trimesh` 的 **`merge_vertices()`（顶点焊接）**，把重合坐标焊成同一个编号，相邻面立刻共享同一条边 → 瞬间水密（`repaired_watertight = True`）！

### 2. 绕序（Winding）、法线（Normal）与 `TopAbs_REVERSED`
* **右手定则**：四指顺着三角形顶点顺序 `n1 → n2 → n3` 弯曲，大拇指即为外表面法线；交换后两点成 `(n1, n3, n2)` 法线立刻反转 180°。
* **为什么会有 `TopAbs_REVERSED`？** 布尔挖孔（`Cut`）形成的孔内壁，底层圆柱数学曲面法线朝外，但实体表面朝孔心；OpenCASCADE 给该 `Face` 贴上 `TopAbs_REVERSED` 标签提示提取时翻转绕序！再用 `fix_winding / fix_normals` 及 `if volume < 0: invert()` 做全局兜底。

### 3. 双重剖分控制：`linear_deflection`（弦高） vs `angular_deflection`（角度）
* **`linear_deflection`** 控制直边与真实圆弧之间的最大**弦高缝隙 $h$**（单位：m）；
* **`angular_deflection`** 控制相邻边最大**转角 $\theta$**（单位：rad）；
* **两者取更严格的那把尺子（同时满足）**！
  * *实测现象*：半径 60mm 法兰盘设 `angular=0.3 rad (17.2°)`，已先切成 21 边形（自带弦高 `~0.67 mm`）；因此 `linear = 5mm` 与 `0.5mm` 面片数完全相同（1024 面），直到收紧到 `0.05 mm` 弦高尺才接管（1376 面）。

### 4. 为什么生产级 `cad2sim` 必须用 `BRepGProp` 算惯量？
* 平面零件（L 支架）用三角形拼合几乎零误差（`0.018%`）；
* **曲面零件（5 孔法兰盘、阶梯轴）误差高达 40 倍（`0.76%`）**！因为内接多边形切丢了最外圈“月牙肉”，而转动惯量 $I = \int r^2\,dm$ 对最外圈最敏感；
* OpenCASCADE 的 `BRepGProp` 直接对 STEP 里的精确解析曲面方程做微积分（记住密度=1 时 `Mass()` 是体积，乘 `density` 得真质量和真惯量），**零离散误差**！
* **黄金铁律**：视觉/碰撞用剖分修复后的网格，`<inertial>` 物理属性永远写 **`BRepGProp` 真值**！

---

## 五、6 道面试高频自测题（遮住上面口答，全过就彻底吃透 M1！）

1. MuJoCo 为什么要把 `MjModel` 和 `MjData` 拆开？URDF 和 MJCF 最核心的 3 个区别是什么？
2. 为什么 L 形组合体不能直接把两块长方体的 $I_x, I_y, I_z$ 相加？MuJoCo 是怎么存一般惯性张量的？
3. 仿真里零件落地后**疯狂微抖/炸飞**，或者**陷进地板穿模**，你分别怎么定位和调参（从 `timestep / solref / integrator` 角度讲）？
4. 机械臂夹爪抓起偏心长杆时，杆子绕指尖原地打转往下掉，该改 MuJoCo 哪两个参数？（提示：`friction` + `condim`）
5. 用一句话加一个小公式说明：为什么隐式积分 `implicitfast` 步长开大也不会像 `Euler` 一样发散爆炸？
6. OpenCASCADE 从 STEP 剖分出来的网格为什么几乎 100% 非水密？为什么不能偷懒直接拿三角网格算曲面零件的惯性张量？
