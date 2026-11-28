/**
 * Interactive HUD Controller binding user controls, telemetry readouts,
 * live Koopman generator diagnostics, and Tauri fullscreen/windowed toggle.
 */

import type {
  CameraMode,
  ControllerMode,
  ControllerSettings,
  KoopmanDiagnostics,
  StepTelemetry,
  TrackId,
} from "../sim/types";
import type { LightingMode } from "../scene/RacingScene";
import { TRACKS } from "../sim/trajectory";
import { TelemetryCharts } from "./TelemetryCharts";

export interface HudCallbacks {
  onTogglePause(): void;
  onReset(): void;
  onReidentify(): void;
  onToggleFullscreen(): void;
  onQuit(): void;
  onTrackChange(id: TrackId): void;
  onCameraChange(mode: CameraMode): void;
  onLightingChange(mode: LightingMode): void;
  onSettingsChange(partial: Partial<ControllerSettings>): void;
  onVisualChange(opts: { showRef: boolean; showTrail: boolean; showFunnels: boolean }): void;
  onMassChange(mass: number): void;
  onWindChange(wind: number): void;
  onTriggerFaultCrash(): void;
  onRecoverWithSafety(): void;
}

export class HudController {
  private readonly charts: TelemetryCharts;
  private readonly callbacks: HudCallbacks;

  private isFullscreen = true;
  private leftCollapsed = false;
  private rightCollapsed = false;
  private trimThrust = 2.45;

  // Cached DOM references
  private readonly elGateProgress: HTMLElement;
  private readonly elLapTime: HTMLElement;
  private readonly elSpeed: HTMLElement;
  private readonly elAttitude: HTMLElement;
  private readonly elTrackErr: HTMLElement;
  private readonly elQpBadge: HTMLElement;
  private readonly elBtnPause: HTMLButtonElement;
  private readonly elBtnFullscreen: HTMLButtonElement;

  private readonly elVVal: HTMLElement;
  private readonly elHVal: HTMLElement;
  private readonly elMVal: HTMLElement;
  private readonly elBarrierLabel: HTMLElement;
  private readonly elInterventions: HTMLElement;
  private readonly elViolations: HTMLElement;

  private readonly elCrashBanner: HTMLElement;
  private readonly elCrashDetail: HTMLElement;

  private readonly elDiagLift: HTMLElement;
  private readonly elDiagRidge: HTMLElement;
  private readonly elDiagNrmse: HTMLElement;
  private readonly elDiagTrim: HTMLElement;
  private readonly elDiagCov: HTMLElement;
  private readonly elDiagQpTime: HTMLElement;
  private readonly elDiagSm: HTMLElement;
  private readonly elDiagWinner: HTMLElement;

  constructor(root: HTMLElement, callbacks: HudCallbacks) {
    this.callbacks = callbacks;
    root.innerHTML = this.renderHtml();

    this.elGateProgress = root.querySelector("#hud-gate-progress")!;
    this.elLapTime = root.querySelector("#hud-lap-time")!;
    this.elSpeed = root.querySelector("#hud-speed")!;
    this.elAttitude = root.querySelector("#hud-attitude")!;
    this.elTrackErr = root.querySelector("#hud-track-err")!;
    this.elQpBadge = root.querySelector("#hud-qp-badge")!;
    this.elBtnPause = root.querySelector("#btn-pause")!;
    this.elBtnFullscreen = root.querySelector("#btn-fullscreen")!;

    this.elVVal = root.querySelector("#tel-v")!;
    this.elHVal = root.querySelector("#tel-h")!;
    this.elMVal = root.querySelector("#tel-m")!;
    this.elBarrierLabel = root.querySelector("#tel-barrier-label")!;
    this.elInterventions = root.querySelector("#tel-interventions")!;
    this.elViolations = root.querySelector("#tel-violations")!;

    this.elCrashBanner = root.querySelector("#crash-banner")!;
    this.elCrashDetail = root.querySelector("#crash-detail")!;

    this.elDiagLift = root.querySelector("#diag-lift")!;
    this.elDiagRidge = root.querySelector("#diag-ridge")!;
    this.elDiagNrmse = root.querySelector("#diag-nrmse")!;
    this.elDiagTrim = root.querySelector("#diag-trim")!;
    this.elDiagCov = root.querySelector("#diag-cov")!;
    this.elDiagQpTime = root.querySelector("#diag-qptime")!;
    this.elDiagSm = root.querySelector("#diag-sm")!;
    this.elDiagWinner = root.querySelector("#diag-winner")!;

    this.charts = new TelemetryCharts(
      root.querySelector("#chart-xquad") as HTMLCanvasElement,
      root.querySelector("#chart-clf-cbf") as HTMLCanvasElement,
      root.querySelector("#chart-thrusts") as HTMLCanvasElement
    );

    this.bindEvents(root);
  }

  public setPaused(paused: boolean) {
    this.elBtnPause.textContent = paused ? "▶ 继续 (Space)" : "⏸ 暂停 (Space)";
    this.elBtnPause.classList.toggle("active-accent", paused);
  }

  public setFullscreenState(fs: boolean) {
    this.isFullscreen = fs;
    this.elBtnFullscreen.textContent = fs ? "🗗 窗口模式 (F11)" : "⛶ 全屏模式 (F11)";
  }

  public clearCharts() {
    this.charts.clear();
  }

  public updateDiagnostics(diag: KoopmanDiagnostics) {
    this.trimThrust = diag.trimThrustPerMotor;
    this.elDiagLift.textContent = `${diag.stateDim}D → ${diag.liftDim}D`;
    this.elDiagRidge.textContent = diag.selectedRidge.toExponential(0);
    this.elDiagNrmse.textContent = `${(diag.valNrmse * 100).toFixed(2)}%`;
    this.elDiagTrim.textContent = `${diag.trimThrustPerMotor.toFixed(3)} N`;
    this.elDiagCov.textContent = `${(diag.ptCompatibilityCoverage * 100).toFixed(1)}%`;
    this.elDiagSm.textContent =
      diag.superMimicTrainMs > 0
        ? `${(diag.superMimicValRmse * 100).toFixed(1)}% · ${diag.superMimicTrainMs.toFixed(0)}ms`
        : "-";
    this.elDiagWinner.textContent = diag.synthesisWinner;
  }

  public selectControllerMode(mode: ControllerMode) {
    document.querySelectorAll("[data-ctrl]").forEach((b) => {
      b.classList.toggle("selected", (b as HTMLElement).dataset.ctrl === mode);
    });
  }

  public updateTelemetry(tel: StepTelemetry, totalGatesInLap: number, fMin: number, fMax: number) {
    const gateNum = tel.nextGateIndex + 1;
    this.elGateProgress.textContent = `L${tel.lap} · G${gateNum}/${totalGatesInLap} (通过 ${tel.totalGatesPassed}/${tel.totalGateChecks})`;
    this.elLapTime.textContent = `${tel.lapTime.toFixed(2)} s`;
    this.elSpeed.textContent = `${tel.speed.toFixed(2)} m/s`;
    const rollDeg = (tel.state[6] * 180) / Math.PI;
    const pitchDeg = (tel.state[7] * 180) / Math.PI;
    this.elAttitude.textContent = `φ${rollDeg >= 0 ? "+" : ""}${rollDeg.toFixed(0)}° θ${pitchDeg >= 0 ? "+" : ""}${pitchDeg.toFixed(0)}°`;
    this.elTrackErr.textContent = `${tel.trackingError.toFixed(3)} m`;

    if (tel.crashed) {
      this.elQpBadge.textContent = "💥 碰撞坠毁·已锁死";
      this.elQpBadge.className = "status-pill warn";
      this.elCrashBanner.classList.add("visible");
      this.elCrashDetail.textContent = `${tel.crashReason} · 冲击速度 ${tel.crashImpactSpeed.toFixed(2)} m/s`;
    } else {
      this.elCrashBanner.classList.remove("visible");
      if (tel.mode === "super_mimic") {
        this.elQpBadge.textContent = "SuperMimic 神经直推";
        this.elQpBadge.className = "status-pill ok";
      } else if (tel.mode === "super_mimic_cbf") {
        if (tel.qpFallbackTier === 2) {
          this.elQpBadge.textContent = "SM+CBF Minimax";
          this.elQpBadge.className = "status-pill warn";
        } else if (tel.qpChanged) {
          this.elQpBadge.textContent = "SM+CBF 屏障护航中";
          this.elQpBadge.className = "status-pill amber";
        } else {
          this.elQpBadge.textContent = "SM+CBF 神经直通";
          this.elQpBadge.className = "status-pill ok";
        }
      } else if (tel.qpFallbackTier === 2) {
        this.elQpBadge.textContent = "T2 Minimax CBF";
        this.elQpBadge.className = "status-pill warn";
      } else if (tel.qpFallbackTier === 1) {
        this.elQpBadge.textContent = "T1 软CLF·硬CBF";
        this.elQpBadge.className = "status-pill amber";
      } else if (tel.qpChanged) {
        this.elQpBadge.textContent = "CBF 主动护航中";
        this.elQpBadge.className = "status-pill amber";
      } else {
        this.elQpBadge.textContent = "Hard QP 兼容";
        this.elQpBadge.className = "status-pill ok";
      }
    }

    this.elVVal.textContent = tel.vClf.toFixed(3);
    this.elHVal.textContent = tel.minBarrier.toFixed(3);
    this.elHVal.className = tel.minBarrier >= 0 ? "metric-val ok-text" : "metric-val bad-text";
    this.elMVal.textContent = tel.compatibilityMargin.toFixed(3);
    this.elMVal.className = tel.compatibilityMargin <= 0 ? "metric-val ok-text" : "metric-val warn-text";
    this.elBarrierLabel.textContent = tel.crashed ? tel.crashReason : tel.activeBarrierLabel;
    this.elInterventions.textContent = `${tel.cbfInterventions}`;
    this.elViolations.textContent = `${tel.safetyViolations}`;
    this.elViolations.className = tel.safetyViolations === 0 ? "metric-val ok-text" : "metric-val bad-text";
    this.elDiagQpTime.textContent =
      tel.qpTimeMs < 0.04
        ? "< 20 µs"
        : tel.qpTimeMs < 0.09
          ? `${(tel.qpTimeMs * 1000).toFixed(0)} µs`
          : `${tel.qpTimeMs.toFixed(3)} ms`;

    this.charts.push(tel, fMin, fMax, this.trimThrust);
  }

  private bindEvents(root: HTMLElement) {
    const leftPanel = root.querySelector("#panel-left") as HTMLElement;
    const rightPanel = root.querySelector("#panel-right") as HTMLElement;

    root.querySelector("#toggle-left")!.addEventListener("click", () => {
      this.leftCollapsed = !this.leftCollapsed;
      leftPanel.classList.toggle("collapsed", this.leftCollapsed);
    });

    root.querySelector("#toggle-right")!.addEventListener("click", () => {
      this.rightCollapsed = !this.rightCollapsed;
      rightPanel.classList.toggle("collapsed", this.rightCollapsed);
    });

    this.elBtnPause.addEventListener("click", () => this.callbacks.onTogglePause());
    root.querySelector("#btn-reset")!.addEventListener("click", () => this.callbacks.onReset());
    root.querySelector("#btn-reid")!.addEventListener("click", () => this.callbacks.onReidentify());
    this.elBtnFullscreen.addEventListener("click", () => this.callbacks.onToggleFullscreen());
    root.querySelector("#btn-quit")!.addEventListener("click", () => this.callbacks.onQuit());

    // Track buttons
    root.querySelectorAll<HTMLButtonElement>("[data-track]").forEach((btn) => {
      btn.addEventListener("click", () => {
        root.querySelectorAll("[data-track]").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        this.callbacks.onTrackChange(btn.dataset.track as TrackId);
      });
    });

    // Camera buttons
    root.querySelectorAll<HTMLButtonElement>("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        root.querySelectorAll("[data-cam]").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        this.callbacks.onCameraChange(btn.dataset.cam as CameraMode);
      });
    });

    // Lighting buttons
    root.querySelectorAll<HTMLButtonElement>("[data-light]").forEach((btn) => {
      btn.addEventListener("click", () => {
        root.querySelectorAll("[data-light]").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        this.callbacks.onLightingChange(btn.dataset.light as LightingMode);
      });
    });

    // Controller mode buttons
    root.querySelectorAll<HTMLButtonElement>("[data-ctrl]").forEach((btn) => {
      btn.addEventListener("click", () => {
        root.querySelectorAll("[data-ctrl]").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        this.callbacks.onSettingsChange({ mode: btn.dataset.ctrl as ControllerMode });
      });
    });

    const bindSlider = (id: string, valId: string, fmt: (v: number) => string, onChange: (v: number) => void) => {
      const input = root.querySelector(`#${id}`) as HTMLInputElement;
      const valSpan = root.querySelector(`#${valId}`)!;
      input.addEventListener("input", () => {
        const v = parseFloat(input.value);
        valSpan.textContent = fmt(v);
        onChange(v);
      });
    };

    bindSlider("sl-speed", "val-speed", (v) => `${v.toFixed(2)}×`, (v) =>
      this.callbacks.onSettingsChange({ speedScale: v })
    );
    bindSlider("sl-lambda", "val-lambda", (v) => `${v.toFixed(2)}×`, (v) =>
      this.callbacks.onSettingsChange({ lambdaScale: v })
    );
    bindSlider("sl-gamma", "val-gamma", (v) => `${v.toFixed(2)}×`, (v) =>
      this.callbacks.onSettingsChange({ gammaScale: v })
    );
    bindSlider("sl-box", "val-box", (v) => `${Math.round(v * 100)}%`, (v) =>
      this.callbacks.onSettingsChange({ thrustLimitScale: v })
    );
    bindSlider("sl-mass", "val-mass", (v) => `${v.toFixed(2)} kg`, (v) => this.callbacks.onMassChange(v));
    bindSlider("sl-wind", "val-wind", (v) => `${v.toFixed(2)} m/s²`, (v) => this.callbacks.onWindChange(v));

    const chkObs = root.querySelector("#chk-obstacles") as HTMLInputElement;
    chkObs.addEventListener("change", () => {
      this.callbacks.onSettingsChange({ enableObstacles: chkObs.checked });
    });

    const syncVisuals = () => {
      this.callbacks.onVisualChange({
        showRef: (root.querySelector("#chk-ref") as HTMLInputElement).checked,
        showTrail: (root.querySelector("#chk-trail") as HTMLInputElement).checked,
        showFunnels: (root.querySelector("#chk-funnels") as HTMLInputElement).checked,
      });
    };
    ["#chk-ref", "#chk-trail", "#chk-funnels"].forEach((sel) => {
      root.querySelector(sel)!.addEventListener("change", syncVisuals);
    });

    root.querySelector("#btn-fault-crash")!.addEventListener("click", () => this.callbacks.onTriggerFaultCrash());
    root.querySelector("#btn-crash-reset")!.addEventListener("click", () => this.callbacks.onReset());
    root.querySelector("#btn-crash-safe")!.addEventListener("click", () => this.callbacks.onRecoverWithSafety());
  }

  private renderHtml(): string {
    const trackButtons = Object.values(TRACKS)
      .map(
        (t, idx) =>
          `<button class="chip-btn ${idx === 0 ? "selected" : ""}" data-track="${t.id}" title="${t.subtitle}">${t.name}</button>`
      )
      .join("");

    return `
      <header class="top-bar glass-panel">
        <div class="brand-block">
          <span class="brand-dot"></span>
          <div>
            <div class="brand-title">Koopman–CLF–CBF 四旋翼竞速模拟</div>
            <div class="brand-sub">未知 6-DoF 动力学 · 无导数积分辨识 · 四路推力硬盒 QP</div>
          </div>
        </div>

        <div class="top-stats">
          <div class="stat-item"><span class="stat-lbl">赛段进度</span><span id="hud-gate-progress" class="stat-val">L1 · G1/8</span></div>
          <div class="stat-item"><span class="stat-lbl">圈时</span><span id="hud-lap-time" class="stat-val">0.00 s</span></div>
          <div class="stat-item"><span class="stat-lbl">空速</span><span id="hud-speed" class="stat-val">0.00 m/s</span></div>
          <div class="stat-item"><span class="stat-lbl">姿态角</span><span id="hud-attitude" class="stat-val">φ+0° θ+0°</span></div>
          <div class="stat-item"><span class="stat-lbl">跟踪误差</span><span id="hud-track-err" class="stat-val">0.000 m</span></div>
          <div class="stat-item"><span class="stat-lbl">QP 状态</span><span id="hud-qp-badge" class="status-pill ok">Hard QP 兼容</span></div>
        </div>

        <div class="top-actions">
          <button id="btn-pause" class="action-btn">⏸ 暂停 (Space)</button>
          <button id="btn-reset" class="action-btn">↺ 重置 (R)</button>
          <button id="btn-reid" class="action-btn accent">⚡ 重辨识 (I)</button>
          <button id="btn-fullscreen" class="action-btn">${this.isFullscreen ? "🗗 窗口模式 (F11)" : "⛶ 全屏模式 (F11)"}</button>
          <button id="btn-quit" class="action-btn danger" title="退出模拟">✕</button>
        </div>
      </header>

      <aside id="panel-left" class="side-panel left glass-panel">
        <button id="toggle-left" class="collapse-btn left-collapse" title="折叠/展开控制面板">◀</button>
        <div class="panel-scroll">
          <section class="panel-section">
            <div class="sec-title">赛道选择 (Track)</div>
            <div class="chip-col">${trackButtons}</div>
          </section>

          <section class="panel-section">
            <div class="sec-title">控制架构 (Control Law)</div>
            <div class="chip-col">
              <button class="chip-btn selected" data-ctrl="proposed_joint">Proposed · 联合合成 CLF-CBF-QP</button>
              <button class="chip-btn" data-ctrl="super_mimic_cbf">SuperMimic + CBF · 神经策略+硬屏障滤波</button>
              <button class="chip-btn" data-ctrl="super_mimic">SuperMimic · 可微世界模型策略</button>
              <button class="chip-btn" data-ctrl="independent_cbf">Independent · 独立合成基准</button>
              <button class="chip-btn" data-ctrl="clf_only">仅 Koopman-CLF (关闭安全屏障对比)</button>
            </div>
          </section>

          <section class="panel-section">
            <div class="sec-title">视角切换 (1-4 快捷键)</div>
            <div class="chip-grid-2">
              <button class="chip-btn selected" data-cam="chase">1 尾随竞速</button>
              <button class="chip-btn" data-cam="fpv">2 FPV 第一视角</button>
              <button class="chip-btn" data-cam="orbit">3 自由环绕</button>
              <button class="chip-btn" data-cam="gate_cinematic">4 穿环特写</button>
            </div>
          </section>

          <section class="panel-section">
            <div class="sec-title">真实环境光照 (Lighting)</div>
            <div class="chip-grid-3">
              <button class="chip-btn selected" data-light="sunny_day">☀ 晴朗日光</button>
              <button class="chip-btn" data-light="golden_hour">🌅 黄金夕阳</button>
              <button class="chip-btn" data-light="overcast_bright">☁ 柔和阴天</button>
            </div>
          </section>

          <section class="panel-section">
            <div class="sec-title">动力学与证书在线调参</div>
            <div class="slider-row"><span>参考速度倍率</span><span id="val-speed">1.00×</span></div>
            <input id="sl-speed" type="range" min="0.60" max="1.35" step="0.05" value="1.00" />

            <div class="slider-row"><span>CLF 收敛率 λ</span><span id="val-lambda">1.00×</span></div>
            <input id="sl-lambda" type="range" min="0.50" max="1.60" step="0.05" value="1.00" />

            <div class="slider-row"><span>CBF 护航裕度 γ</span><span id="val-gamma">1.00×</span></div>
            <input id="sl-gamma" type="range" min="0.50" max="1.60" step="0.05" value="1.00" />

            <div class="slider-row"><span>推力盒容量 U</span><span id="val-box">100%</span></div>
            <input id="sl-box" type="range" min="0.65" max="1.20" step="0.05" value="1.00" />

            <div class="slider-row"><span>真实负载质量 (未知扰动)</span><span id="val-mass">1.00 kg</span></div>
            <input id="sl-mass" type="range" min="0.85" max="1.20" step="0.01" value="1.00" />

            <div class="slider-row"><span>未知阵风干扰</span><span id="val-wind">0.00 m/s²</span></div>
            <input id="sl-wind" type="range" min="0.00" max="1.60" step="0.05" value="0.00" />
          </section>

          <section class="panel-section">
            <div class="sec-title">三维图层与安全障碍</div>
            <label class="chk-row"><input id="chk-obstacles" type="checkbox" checked /> 启用障碍立柱 CBF 约束</label>
            <label class="chk-row"><input id="chk-funnels" type="checkbox" checked /> 显示门环 CBF 安全漏斗</label>
            <label class="chk-row"><input id="chk-ref" type="checkbox" checked /> 显示参考轨迹与目标幽灵</label>
            <label class="chk-row"><input id="chk-trail" type="checkbox" checked /> 显示飞行安全着色尾迹</label>
            <button id="btn-fault-crash" class="crash-test-btn">💥 模拟突发碰撞 / 失控坠落测试</button>
          </section>
        </div>
      </aside>

      <aside id="panel-right" class="side-panel right glass-panel">
        <button id="toggle-right" class="collapse-btn right-collapse" title="折叠/展开遥测面板">▶</button>
        <div class="panel-scroll">
          <section class="panel-section">
            <div class="sec-title">X 型四旋翼推力与力矩分配 (u = [F₁..F₄])</div>
            <canvas id="chart-xquad" class="xquad-canvas"></canvas>
            <canvas id="chart-thrusts" class="scope-canvas"></canvas>
          </section>

          <section class="panel-section">
            <div class="sec-title">CLF / CBF / 定理 2 兼容裕度 M̂</div>
            <div class="metrics-grid">
              <div class="metric-box"><span>CLF V(t,x)</span><strong id="tel-v" class="metric-val">0.000</strong></div>
              <div class="metric-box"><span>min h_j</span><strong id="tel-h" class="metric-val ok-text">0.000</strong></div>
              <div class="metric-box"><span>裕度 M̂</span><strong id="tel-m" class="metric-val ok-text">0.000</strong></div>
            </div>
            <div class="barrier-meta">
              <span>主导约束：<strong id="tel-barrier-label">安全包络正常</strong></span>
              <span>QP干预: <strong id="tel-interventions">0</strong> · 越界: <strong id="tel-violations" class="ok-text">0</strong></span>
            </div>
            <canvas id="chart-clf-cbf" class="scope-canvas"></canvas>
            <div class="legend-row">
              <span class="leg c-cyan">━ V(t,x)</span>
              <span class="leg c-green">━ min h_j</span>
              <span class="leg c-amber">┄ M̂(t,x) ≤ 0</span>
            </div>
          </section>

          <section class="panel-section">
            <div class="sec-title">Koopman 无导数生成元辨识诊断</div>
            <div class="diag-table">
              <div><span>升维观测空间</span><strong id="diag-lift">12D → 41D</strong></div>
              <div><span>验证岭正则</span><strong id="diag-ridge">1e-5</strong></div>
              <div><span>验证 NRMSE</span><strong id="diag-nrmse">1.2%</strong></div>
              <div><span>辨识悬停推力</span><strong id="diag-trim">2.450 N</strong></div>
              <div><span>点态兼容率 Ω_pt</span><strong id="diag-cov">94.4%</strong></div>
              <div><span>控制单步耗时</span><strong id="diag-qptime">0.030 ms</strong></div>
              <div><span>SuperMimic 模型</span><strong id="diag-sm">-</strong></div>
            </div>
            <div class="winner-banner">联合最优：<span id="diag-winner">-</span></div>
          </section>
        </div>
      </aside>

      <div id="crash-banner" class="crash-banner glass-panel">
        <div class="crash-title">💥 发生碰撞摔落 · 电调已紧急锁死</div>
        <div id="crash-detail" class="crash-detail">撞击障碍立柱 · 冲击速度 0.00 m/s</div>
        <div class="crash-actions">
          <button id="btn-crash-reset" class="action-btn">↺ 重新起飞 (R)</button>
          <button id="btn-crash-safe" class="action-btn active-accent">🛡 启用 Proposed 安全屏障重飞</button>
        </div>
      </div>
    `;
  }
}
