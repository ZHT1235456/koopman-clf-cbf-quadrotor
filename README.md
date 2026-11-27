# 基于 Koopman-CLF-CBF 的四旋翼无人机竞速模拟软件

> **未知六自由度动力学 · 无状态导数积分辨识 · 四路电机推力硬盒 QP · 物理碰撞坠毁机制**
>
> 作者：**朱华天**、**Gemini 4 Carbon**、**Gemini 4 Hydrogen**（基于 **Google Antigravity Orchestrator** 模式协同构建）
>
> 📄 技术文档：[《基于Koopman-CLF-CBF的四旋翼无人机竞速模拟软件开发日志》(PDF)](docs/dev_log.pdf) ｜ [LaTeX 源码](docs/dev_log.tex) ｜ 📦 [单文件桌面版下载 (Releases)](https://github.com/ZHT1235456/koopman-clf-cbf-quadrotor/releases)

![Grand Prix 混合赛道实飞画面](docs/figures/ui_grand_prix.png)

---

## 1. 项目简介与立意

本项目是基于 **Three.js + Vite + TypeScript + Tauri 2** 开发的写实风三维四旋翼无人机竞速物理仿真软件，服务于两项目标：

1. **科研算法闭环验证**：将 **兼容 Koopman-CLF-CBF（Compatible Koopman Control Lyapunov & Barrier Functions）** 算法落地到 12 维状态、4 路单桨推力输入 $[F_1, F_2, F_3, F_4] \in [0.15, 6.20]^4\,\mathrm{N}$ 的未知六自由度 X 型四旋翼竞速场景。控制器对物理被控对象完全黑盒隔离，仅依靠离线轨迹辨识 41 维双线性 Koopman 生成元，在线以 $50\,\mathrm{Hz}$ 求解硬盒 CLF-CBF-QP。
2. **Gemini 4 与 Orchestrator 模式基准实测**：依托 **Google Antigravity** 的 **Orchestrator**（规划–执行双模型编排），由 **Gemini 4 Carbon**（理论建模与架构规划）与 **Gemini 4 Hydrogen**（工程实现、无头审计与打包分发）协同完成软件全栈研发。

---

## 2. 核心理论概要

- **偏航对齐无导数积分辨识**：在偏航对齐、悬停锚点归零的 41 维观测空间 $z=\psi(x)$ 上建立双线性代理模型 $\dot{z}=(\widehat{A}+\sum_{i=1}^4 u_i\widehat{B}_i)z+d(x,u)$，通过常值输入区间的梯形积分窗回归消除 $\dot{x}$ 测量需求（留出验证 $\mathrm{valNRMSE}=0.82\%$）。
- **CARE CLF 与抗惯性/姿态耦合 HOCBF**：复用 $\widehat{K}(u)$ 构造 CARE 二次追踪 CLF $V(t,x)$、三阶制动空间 HOCBF 以及针对 $44\,\mathrm{cm}$ 窄门的一阶反步姿态对齐障碍 $h_{\rm att}(x)$，在穿门前强制升力轴 $b_3$ 滚转对准门框法向。
- **Sion 极小极大兼容合成与硬盒 QP**：基于对偶裕度 $\widehat{M}(t,x)=\min_{u\in\mathcal{U}}\max_j\widehat{L}_j(u)\le 0$ 离线联合优选参数组（`Proposed`），在线求解 $50\,\mathrm{Hz}$ 四路推力硬盒 QP，并在极端扰动下按安全优先原则触发优雅回退。

---

## 3. 实机场景对比：矩形窄门侧倾穿行、夕阳避障与碰撞坠落

软件为 X 型无人机建模了 4 个旋转桨盘（横向翼展 $49.8\,\mathrm{cm}$）与中心机身共 5 个物理包络，按 $5\,\mathrm{ms}$ 子步检测地面、圆环门、侧倾矩形窄门（高度仅 $44\,\mathrm{cm}$）及障碍立柱碰撞。

| `Proposed`：刀锋赛道尾随过矩形窄门 | `Proposed`：穿环特写视角 $\varphi=-29^\circ$ 对齐过门 |
| :---: | :---: |
| ![刀锋窄门大倾角穿环](docs/figures/ui_knife_edge.png) | ![穿环特写视角过矩形窄门](docs/figures/ui_rect_closeup.png) |
| **`Proposed`：黄金夕阳立柱避障与矩形窄门** | **`CLF-Only` 对照：姿态不足擦框锁死坠落** |
| ![黄金夕阳障碍与矩形窄门](docs/figures/ui_obstacle_golden.png) | ![撞框电调锁死与坠落物理](docs/figures/ui_crash_physics.png) |

---

## 4. 软件技术栈与运行流程图

| 软件层级 | 核心技术选型 | 说明 |
| :--- | :--- | :--- |
| **黑盒物理与碰撞层** | TypeScript · 四阶 RK4 · 四元数 | 12 维 6-DoF 动力学；5 部件 $5\,\mathrm{ms}$ 碰撞检测与地面翻滚弹跳 |
| **Koopman 控制内核** | 零依赖 `Float64Array` 矩阵引擎 | 41D 积分辨识、CARE LQR/CLF、高阶制动与姿态 HOCBF、$0.3\,\mathrm{ms}$ 级 QP |
| **三维仿真渲染层** | Three.js 0.170 · PBR · PMREM | 大气散射 Sky、三档光照、程序化草坪/赛门贴图、4 视角相机 |
| **交互仪表与桌面端** | Canvas 2D · Vite 6 · Tauri 2 | 高分屏四路推力与三轴力矩矢量图；默认全屏（`F11` 切换窗口）；`4.22 MB` 单文件 EXE |

![四旋翼竞速模拟软件运行流程图](docs/figures/software_flowchart.png)

---

## 5. 全赛道闭环无头验证结果

运行 `npm run verify` 在全部 4 条赛道连续飞行 `2.35` 圈并逐 $5\,\mathrm{ms}$ 核验五部件碰撞与硬盒合规性（全工况输入盒越界均为 `0`）：

| 赛道 | 控制策略 | 过门情况 | 最小物理裕度 | 最大滚转角 | 5 部件碰撞次数 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `grand_prix` | **Proposed (Joint)** | `19 / 19` | `+0.019 m` | `42.2°` | **0** |
| `knife_edge` | **Proposed (Joint)** | `14 / 14` | `+0.012 m` | `42.8°` | **0** |
| `knife_edge` | `Independent CBF` | `14 / 14` | `+0.001 m` | `44.1°` | **0** |
| `knife_edge` | `CLF-Only (对照)` | $t=1.54\,\mathrm{s}$ 撞 1 号门 | `-0.215 m` | `16.2°` | **120**（碰撞并稳定） |
| `figure_eight` | **Proposed (Joint)** | `14 / 14` | `+0.032 m` | `41.1°` | **0** |
| `obstacle_challenge` | **Proposed (Joint)** | `14 / 14` | `+0.026 m` | `42.1°` | **0** |
| `obstacle_challenge` | `CLF-Only (对照)` | 撞柱失败 | `-0.206 m` | `26.0°` | **325**（碰撞并稳定） |

![刀锋窄门赛道闭环实测对比曲线](docs/figures/closed_loop_telemetry.png)

---

## 6. 快速运行与打包

```bash
npm install          # 安装依赖
npm run dev          # 启动 Three.js 交互仿真界面
npm run verify       # 运行全赛道 2.35 圈 + 5ms 碰撞无头验证
npx tauri build --no-bundle   # 打包 Tauri 2 单文件桌面版 EXE（Windows 需 MSVC x64）
```

常用快捷键：`Space`（暂停/继续）、`R`（重置/坠毁复位）、`I`（重新辨识 Koopman 模型）、`1–4`（切换视角）、`F11` / `Alt+Enter`（全屏/窗口切换）。
