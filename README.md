# 基于 Koopman-CLF-CBF 的四旋翼无人机竞速模拟软件

> **未知六自由度非线性动力学 · 无状态导数积分辨识 · 四路电机推力硬盒 QP · 物理碰撞坠毁机制**
>
> 作者：**朱华天**、**Gemini 4 Carbon**、**Gemini 4 Hydrogen**（基于 **Google Antigravity Orchestrator** 模式协同构建）
>
> 📄 开发日志文档：[《基于Koopman-CLF-CBF的四旋翼无人机竞速模拟软件开发日志》(PDF)](docs/dev_log.pdf) ｜ [LaTeX 源码](docs/dev_log.tex) ｜ 📦 [单文件桌面版下载 (Releases)](https://github.com/ZHT1235456/koopman-clf-cbf-quadrotor/releases)

![Grand Prix 混合赛道实飞画面](docs/figures/ui_grand_prix.png)

---

## 1. 项目简介与立意

本项目是一个基于 **Three.js + Vite + TypeScript + Tauri 2** 构建的写实风三维四旋翼无人机竞速物理仿真平台，旨在达成两个核心目标：

1. **科研算法闭环实测与压力验证**：将作者研究的 **兼容 Koopman-CLF-CBF（Compatible Koopman Control Lyapunov & Barrier Functions）** 框架落地到 **12 状态、4 路单桨推力输入** $[F_1, F_2, F_3, F_4] \in [0.15, 6.20]^4\,\mathrm{N}$ 的未知六自由度 X 型四旋翼竞速任务中。控制器对无人机真实动力学方程与物理参数完全黑盒隔离，仅依靠离线轨迹采样辨识共享双线性 Koopman 生成元，在线以 $50\,\mathrm{Hz}$ 求解硬输入盒 CLF-CBF-QP。
2. **Gemini 4 大模型工程能力基准测试**：全程在 **Google Antigravity** 中启用 **Orchestrator**（规划–执行双模型编排）功能，由偏重深度推理与几何/优化诊断的 **Gemini 4 Carbon** 与偏重高并发实现与打包验证的 **Gemini 4 Hydrogen** 分工完成从算法内核、PBR 三维场景、碰撞坠落物理到 Tauri 2 单文件 EXE 的全链路开发。

---

## 2. 实机场景对比：姿态穿狭门 vs. 碰撞坠落物理

软件严格建模了 X 型机架 4 个真实旋转桨盘（横向翼展 $49.8\,\mathrm{cm}$）与中心机身共 5 个物理包络，并以 **$5\,\mathrm{ms}$ 物理子步**实时检测草坪、圆环赛门、侧倾 $\pm 38^\circ\text{--}40^\circ$ 狭长矩形门框（开口高度仅 $44\,\mathrm{cm}$，不侧倾必然擦框）及障碍立柱。

| `Proposed` 联合合成：刀锋矩形窄门大倾角安全穿行 | `CLF-Only` 关闭屏障对照：姿态不足触发 5 部件擦框坠落 |
| :---: | :---: |
| ![刀锋窄门大倾角穿环](docs/figures/ui_knife_edge.png) | ![撞框电调锁死与坠落物理](docs/figures/ui_crash_physics.png) |
| *`knife_edge` 赛道实时以 $\varphi \approx -38^\circ$ 侧倾姿态精准切片穿门，`越界: 0`* | *关闭 CBF 后平飞穿门擦碰 1 号框（冲击速度 $3.16\,\mathrm{m/s}$），电调锁死并四元数翻滚坠地* |

---

## 3. 核心技术栈与研发路程图

| 架构层级 | 技术栈与核心库 | 说明 |
| :--- | :--- | :--- |
| **黑盒物理被控对象** | 纯 TypeScript 6-DoF 四阶 RK4 | 含螺旋桨空气阻尼、力矩耦合与外部风扰；支持实时负载质量与风场扰动注入 |
| **Koopman-CLF-CBF 内核** | 零依赖 `Float64Array` 矩阵运算 | 42 维锚点字典、无导数梯形积分辨识、CARE LQR/CLF、3 阶制动空间 HOCBF、姿态对齐 HOCBF、4 维对偶投影梯度 QP |
| **三维仿真渲染与碰撞** | Three.js 0.170 + PBR + PMREM | 大气散射天空、程序化草坪与门框纹理、三档光照切换、4 视角相机、5 部件 $5\,\mathrm{ms}$ 精确碰撞与翻滚弹跳 |
| **交互 HUD 与桌面打包** | Canvas 2D · Vite 6 · Tauri 2 (Rust) | 高 DPI X 型推力/力矩实时矢量图、$V(t,x)/h_j/\widehat{M}$ 时序图；编译为 `4.22 MB` 默认全屏单文件 `.exe` |

![系统架构与六阶段开发路程图](docs/figures/architecture_roadmap.png)

---

## 4. 闭环无头验证与实测遥测

工程自带完整 7 组自动化无头闭环审计脚本 `npm run verify`，在全部 4 条赛道连续飞行 `2.35` 圈（每 $5\,\mathrm{ms}$ 检验 5 部件碰撞与推力硬框）：

| 赛道 | 控制策略 | 过门成功率 | 最小物理安全裕度 | 最大滚转角 | 点态兼容率 $\Omega_{\rm pt}$ | 回退次数 (T1 / T2) | 5 部件碰撞数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `grand_prix` | **Proposed (Joint)** | `19 / 19` | `+0.019 m` | `42.2°` | `100.0%` | `297 / 2` | **0** |
| `knife_edge` | **Proposed (Joint)** | `14 / 14` | `+0.012 m` | `42.8°` | `97.2%` | `486 / 11` | **0** |
| `knife_edge` | `Independent CBF` | `14 / 14` | `+0.001 m` | `44.1°` | `97.2%` | `501 / 12` | **0** |
| `knife_edge` | `CLF-Only (对照)` | $t=1.54\,\mathrm{s}$ 撞 1 号门 | `-0.215 m` | `16.2°` | `97.2%` | `2 / 0` | **120**（碰撞并稳定） |
| `figure_eight` | **Proposed (Joint)** | `14 / 14` | `+0.032 m` | `41.1°` | `100.0%` | `175 / 8` | **0** |
| `obstacle_challenge` | **Proposed (Joint)** | `14 / 14` | `+0.026 m` | `42.1°` | `100.0%` | `513 / 0` | **0** |
| `obstacle_challenge` | `CLF-Only (对照)` | 撞柱失败 | `-0.206 m` | `26.0°` | `100.0%` | `0 / 0` | **325**（碰撞并稳定） |

> 辨识验证指标：`valNRMSE = 0.0082`（$0.82\%$），辨识悬停单桨推力 `2.450 N`，全工况四路电机推力硬盒违约 `boxViol = 0`。

![刀锋窄门赛道闭环实测对比曲线](docs/figures/closed_loop_telemetry.png)

---

## 5. 本地运行、验证与打包

```bash
# 1. 安装依赖
npm install

# 2. 启动三维竞速交互界面 (Web)
npm run dev

# 3. 运行全赛道 2.35 圈 + 5ms 碰撞无头闭环验证
npm run verify

# 4. 打包 Tauri 2 单文件桌面版 (.exe，Windows 需 MSVC x64 环境)
npx tauri build --no-bundle
```

### 常用交互快捷键
- `Space`：暂停 / 继续仿真
- `R`：重置无人机起飞状态（或从坠毁状态复位重飞）
- `I`：在当前扰动设定下重新执行黑盒轨迹采样与 Koopman 生成元辨识
- `1` / `2` / `3` / `4`：切换 `尾随竞速` / `FPV 第一视角` / `自由环绕` / `穿环特写` 视角
- `F11` / `Alt + Enter` / `Esc`：在默认全屏与窗口模式间无缝切换

---

## 6. 项目结构速览

```text
├── docs/
│   ├── dev_log.tex               # 中文 LaTeX 开发日志（≤4页，XeLaTeX 编译）
│   ├── dev_log.pdf               # 编译生成的开发日志 PDF
│   └── figures/                  # 实时截图、系统架构路线图、闭环实测遥测图
├── scripts/
│   └── verify_headless.ts        # 4 赛道 7 工况 2.35 圈无头闭环审计脚本
├── src/
│   ├── control/                  # 严格黑盒隔离：42D 字典、积分辨识、CLF-CBF-QP
│   ├── sim/                      # 6-DoF 动力学对象、轨迹/双形态赛门、5 部件碰撞物理
│   ├── scene/                    # Three.js PBR 赛场、X 型四旋翼、门框与程序化材质
│   └── ui/                       # 高 DPI 四旋翼推力矢量仪表与交互 HUD
└── src-tauri/                    # Tauri 2 Rust 桌面壳与全屏控制配置
```
