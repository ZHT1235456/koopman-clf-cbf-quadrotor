# 基于 Koopman-CLF-CBF 的四旋翼无人机竞速模拟软件

> **未知六自由度动力学 · 无状态导数积分辨识 · 四路推力箱式约束 QP · SuperMimic / +CBF 同台对照 · 物理碰撞坠毁机制**
>
> 作者：**朱华天**、**Gemini 4 Carbon**、**Gemini 4 Hydrogen**（基于 **Google Antigravity Orchestrator** 模式协同构建）
>
> 📄 技术文档：[《基于Koopman-CLF-CBF的四旋翼无人机竞速模拟软件开发日志》(PDF)](docs/基于Koopman-CLF-CBF的四旋翼无人机竞速模拟软件开发日志.pdf) ｜ [LaTeX 源码](docs/dev_log.tex) ｜ 📦 [单文件桌面版下载 (Releases)](https://github.com/ZHT1235456/koopman-clf-cbf-quadrotor/releases)

![Grand Prix 混合赛道仿真运行画面](docs/figures/ui_grand_prix.png)

---

## 1. 项目简介与立意

本项目是基于 **Three.js + Vite + TypeScript + Tauri 2** 开发的写实风三维四旋翼无人机竞速物理仿真软件，服务于两项目标：

1. **科研算法闭环验证与前沿基线对比**：将作者研究的 **兼容 Koopman-CLF-CBF（Compatible Koopman Control Lyapunov & Barrier Functions）** 框架落地到 12 维状态、4 路单桨推力输入 $[F_1, F_2, F_3, F_4] \in [0.35, 6.40]^4\,\mathrm{N}$ 的未知六自由度 X 型四旋翼竞速场景，并与 **SuperMimic**（Liao et al., CoRL 2026，可微世界模型 + 短时域模型推演 BPTT 策略）、**SuperMimic + CBF**（神经策略叠加在线硬屏障 QP 滤波）、**Independent CBF** 及 **CLF-Only** 同台闭环对比。
2. **Gemini 4 与 Orchestrator 模式基准实测**：依托 **Google Antigravity** 的 **Orchestrator**（规划–执行双模型编排），由 **Gemini 4 Carbon**（理论建模与架构规划）与 **Gemini 4 Hydrogen**（工程实现、自动化闭环验证与打包分发）协同完成软件全栈研发。

---

## 2. 核心算法与对照基线

- **Proposed（兼容 Koopman-CLF-CBF）**：在偏航对齐、以悬停配平为基准零点的 41 维物理观测空间 $z=\psi(x)$ 上利用梯形积分窗回归共享双线性生成元 $\widehat{K}(u)=\widehat{A}+\sum_{i=1}^4 u_i\widehat{B}_i$（$\mathrm{valNRMSE}=0.82\%$）；基于 $\widehat{K}(u)$ 构造 CARE 追踪 CLF、三阶制动空间 HOCBF 与窄门一阶姿态对齐 HOCBF，借助 Sion 极小极大兼容判据 $\widehat{M}(t,x)\le 0$ 离线联合合成参数，在线 $50\,\mathrm{Hz}$ 求解箱式约束凸 QP 并配备“软 CLF--硬 CBF $\to$ Minimax”安全优先分级回退。
- **SuperMimic（可微世界模型 + BPTT）**：读取同一份无导数黑盒轨迹数据集拟合以悬停配平为基准的残差神经世界模型（2 阶可微中点积分），并从世界模型提取 CARE 标称反馈初始化 `tanh` 硬限幅残差策略，在离线阶段通过 8 步可微模型前向推演与平滑安全存活权重反向传播更新网络；在线以 $7.3\text{--}7.5\,\mu\mathrm{s}$ 纯前向推理运行。
- **SuperMimic + CBF（神经策略 + 硬屏障 QP 滤波）**：将 SuperMimic 神经输出 $u_{\mathrm{sm}}$ 直接送入纯箱式约束 Koopman CBF-QP 安全滤波器（无 CLF 约束，不可行时退回 Minimax），实时对比“神经策略叠加在线安全滤波”与“定理 2 联合兼容合成（Proposed）”的边界差异。

---

## 3. 仿真场景对比：多算法、多视角与碰撞坠落

软件为 X 型无人机建模了 4 个旋转桨盘（横向翼展 $49.8\,\mathrm{cm}$）与中心机身共 5 个物理包络，按 $5\,\mathrm{ms}$ 子步检测地面、圆环门、侧倾矩形窄门（高度仅 $44\,\mathrm{cm}$）及障碍立柱碰撞。

| `Proposed`：刀锋赛道尾随过矩形窄门 | `Proposed`：穿环特写视角 $\varphi=-28^\circ$ 对齐过门 |
| :---: | :---: |
| ![刀锋窄门大倾角穿环](docs/figures/ui_knife_edge.png) | ![穿环特写视角过矩形窄门](docs/figures/ui_rect_closeup.png) |
| **`Proposed`：FPV 第一视角大倾角穿越矩形窄门** | **`Proposed`：自由环绕全景视角与安全着色轨迹** |
| ![FPV 第一视角穿越矩形窄门](docs/figures/ui_fpv_rect.png) | ![自由环绕全景与轨迹](docs/figures/ui_orbit_overview.png) |
| **`SuperMimic + CBF`：8 字窄门主动 CBF 姿态护航** | **`SuperMimic`：立体 8 字神经直推飞控界面** |
| ![SuperMimic + CBF 仿真护航](docs/figures/ui_supermimic_cbf.png) | ![SuperMimic 仿真界面](docs/figures/ui_supermimic.png) |
| **`Proposed`：黄金夕阳立柱避障与矩形窄门** | **`CLF-Only` 对照：姿态不足擦框锁死坠落** |
| ![黄金夕阳障碍与矩形窄门](docs/figures/ui_obstacle_golden.png) | ![撞框电调锁死与坠落物理](docs/figures/ui_crash_physics.png) |

<p align="center">
  <img src="docs/figures/software_flowchart.png" alt="软件运行流程图" width="88%" />
</p>

### 3.1 多视角工程参考图与高精 Three.js 机身建模对照

依托 AI 生成的多视图正交工程三视图与 3/4 透视/底面结构参考图，对 [DroneMesh.ts](src/scene/DroneMesh.ts) 与 [ProceduralTextures.ts](src/scene/ProceduralTextures.ts) 进行了精细化程序重建（镂空 3K 碳纤正交 X 机架、气动前机罩、镂空 CNC 相机笼与 18° 蓝宝石镜头、带凯夫拉绑带与金色条纹的 6S LiPo 电池、外露铜绕组 2207 电机、3D 扭转翼型三叶桨、TPU 护角/起落架、XT60 电源线束及 ELRS/VTX 双天线）：

| 工业级四视图正交工程参考图 | 3/4 透视与底面细节参考图 |
| :---: | :---: |
| ![四旋翼正交三视图参考](docs/figures/drone_multiview_ortho.png) | ![四旋翼 3/4 透视与底面参考](docs/figures/drone_hero_perspective.png) |

<p align="center">
  <img src="docs/figures/drone_model_render.png" alt="升级后 Three.js 四旋翼三维模型多角度近景渲染" width="90%" />
</p>

### 3.2 程序化多树种林地、起伏山丘地貌与三维立体草丛

周边自然环境由 [TerrainSystem.ts](src/scene/TerrainSystem.ts)、[FoliageSystem.ts](src/scene/FoliageSystem.ts) 与 [ProceduralTextures.ts](src/scene/ProceduralTextures.ts) 协同构建：
- **起伏山坡与复合地貌**：基于多八度 FBM 与屋脊型多分支分形（Ridged Multifractal）生成从平坦内场向远山平滑抬升的三维山峦，结合海拔与坡度法线自动混合牧草坡面、裸露岩石边坡及远景深绿/岩灰山脊。
- **精细化草坪与 3,800+ 三维立式草丛**：弱化球场修剪方向感并叠加无条纹野草牧场贴图，同时在赛道路肩与林缘草甸实例化散布 3,800 余簇交叉立式草丛（随日光接收柔和阴影）。
- **三树种自然分枝林地**：涵盖橡/枫阔叶林、云杉针叶林、银白桦林与林下灌木，全林地以 5 次 Draw Call 合并渲染。

<p align="center">
  <img src="docs/figures/foliage_closeup.png" alt="园区周边起伏山丘、三维立体草丛与多树种林地" width="88%" />
</p>

---

## 4. 软件技术栈

| 软件层级 | 核心技术选型 | 说明 |
| :--- | :--- | :--- |
| **黑盒物理与碰撞层** | TypeScript · 四阶 RK4 · 四元数 | 12 维 6-DoF 动力学；5 部件 $5\,\mathrm{ms}$ 碰撞检测与地面翻滚弹跳 |
| **多算法控制内核** | 零依赖 `Float64Array` 引擎 | 41D Koopman QP、SuperMimic 世界模型 BPTT 与 SuperMimic+CBF 滤波 |
| **三维仿真渲染层** | Three.js 0.170 · PBR · PMREM | 大气散射 Sky、高精度四旋翼、起伏山丘/立体草丛与多树种林地、4 视角 |
| **交互仪表与桌面端** | Canvas 2D · Vite 6 · Tauri 2 | 高分屏四路推力与三轴力矩矢量图；默认全屏（`F11` 切换窗口）；`4.23 MB` 单文件 EXE |

---

## 5. 全赛道 15 工况闭环验证结果

运行 `npm run verify` 在全部 4 条赛道连续飞行 `2.35` 圈并逐 $5\,\mathrm{ms}$ 核验五部件碰撞与四路推力箱式约束满足情况（全工况推力 $[0.35, 6.40]\,\mathrm{N}$ 越界次数均为 `0`）：

| 赛道 | 控制策略 | 过门情况 | 最小物理裕度 | 最大滚转角 | 单步耗时 | 5 部件碰撞数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `grand_prix` | **Proposed (Joint)** | `19 / 19` | `+0.019 m` | `42.2°` | `80.7 µs` | **0** |
| `grand_prix` | `SuperMimic + CBF` | `17 / 19` | `-0.262 m` | `46.1°` | `68.2 µs` | `84` |
| `grand_prix` | `SuperMimic` | `19 / 19` | `-0.051 m` | `31.7°` | **7.3 µs** | `122` |
| `knife_edge` | **Proposed (Joint)** | `14 / 14` | `+0.012 m` | `42.8°` | `85.2 µs` | **0** |
| `knife_edge` | `SuperMimic + CBF` | `14 / 14` | `-0.090 m` | `42.3°` | `67.4 µs` | `253` |
| `knife_edge` | `SuperMimic` | `12 / 14` | `-0.195 m` | `35.8°` | **7.5 µs** | `397` |
| `knife_edge` | `Independent CBF` | `14 / 14` | `+0.001 m` | `44.1°` | `87.8 µs` | **0** |
| `knife_edge` | `CLF-Only (对照)` | $t=1.54\,\mathrm{s}$ 撞 1 门 | `-0.215 m` | `16.2°` | `22.8 µs` | `120` |
| `figure_eight` | **Proposed (Joint)** | `14 / 14` | `+0.032 m` | `41.1°` | `66.9 µs` | **0** |
| `figure_eight` | `SuperMimic + CBF` | `14 / 14` | `-0.051 m` | `39.9°` | `56.2 µs` | `10` |
| `figure_eight` | `SuperMimic` | `14 / 14` | `-0.060 m` | `31.9°` | **7.5 µs** | `32` |
| `obstacle_challenge` | **Proposed (Joint)** | `14 / 14` | `+0.026 m` | `42.1°` | `87.1 µs` | **0** |
| `obstacle_challenge` | `SuperMimic + CBF` | `14 / 14` | `-0.086 m` | `54.0°` | `68.6 µs` | `89` |
| `obstacle_challenge` | `SuperMimic` | `14 / 14` | `-0.191 m` | `37.1°` | **7.3 µs** | `494` |
| `obstacle_challenge` | `CLF-Only (对照)` | 撞柱失败 | `-0.206 m` | `26.0°` | `23.4 µs` | `325` |

![刀锋窄门赛道四方案闭环实测对比曲线](docs/figures/closed_loop_telemetry.png)

---

## 6. 快速运行与打包

```bash
npm install          # 安装依赖
npm run dev          # 启动 Three.js 交互仿真界面
npm run verify       # 运行全赛道 15 工况 2.35 圈 + 5ms 碰撞无界面闭环验证
npx tauri build --no-bundle   # 打包 Tauri 2 单文件桌面版 EXE（Windows 需 MSVC x64）
```

常用快捷键：`Space`（暂停/继续）、`R`（重置/坠毁复位）、`I`（重新辨识 Koopman 与训练 SuperMimic 模型）、`1–4`（切换视角）、`F11` / `Alt+Enter`（全屏/窗口切换）。
