/**
 * High-DPI real-time right-panel visualizers:
 *  1) Interactive Top-Down X-Quadrotor Thrust, Pre/Post-QP Intervention & Net Wrench Diagram
 *  2) 4-Motor Thrusts F1..F4 [N] rolling waveform
 *  3) CLF V(t,x), Safety Barrier min h_j(t,x), and Theorem 2 Margin M(t,x) rolling waveform
 */

import type { StepTelemetry } from "../sim/types";

interface SamplePoint {
  v: number;
  h: number;
  m: number;
  f: [number, number, number, number];
}

export class TelemetryCharts {
  private readonly history: SamplePoint[] = [];
  private readonly maxHistory = 220;

  private readonly xQuadCanvas: HTMLCanvasElement;
  private readonly clfCbfCanvas: HTMLCanvasElement;
  private readonly thrustCanvas: HTMLCanvasElement;
  private rotorSpinAngles = [0, 0, 0, 0];
  private lastDrawMs = performance.now();

  constructor(
    xQuadCanvas: HTMLCanvasElement,
    clfCbfCanvas: HTMLCanvasElement,
    thrustCanvas: HTMLCanvasElement
  ) {
    this.xQuadCanvas = xQuadCanvas;
    this.clfCbfCanvas = clfCbfCanvas;
    this.thrustCanvas = thrustCanvas;
  }

  public clear() {
    this.history.length = 0;
  }

  public push(tel: StepTelemetry, fMin: number, fMax: number, trimThrust: number) {
    this.history.push({
      v: tel.vClf,
      h: tel.minBarrier,
      m: tel.compatibilityMargin,
      f: [...tel.thrusts] as [number, number, number, number],
    });
    if (this.history.length > this.maxHistory) this.history.shift();
    this.drawXQuadDiagram(tel, fMin, fMax, trimThrust);
    this.drawClfCbfChart();
    this.drawThrustChart(fMin, fMax);
  }

  private setupCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } | null {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  private drawXQuadDiagram(tel: StepTelemetry, fMin: number, fMax: number, trimThrust: number) {
    const setup = this.setupCanvas(this.xQuadCanvas);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);

    const now = performance.now();
    const dt = Math.min((now - this.lastDrawMs) / 1000, 0.06);
    this.lastDrawMs = now;

    const cx = w * 0.5;
    const cy = h * 0.42 - 2;
    const armDx = Math.min(w * 0.23, 64);
    const armDy = Math.min(h * 0.25, 44);

    // Nose heading indicator at top center
    ctx.fillStyle = tel.crashed ? "#fb7185" : "#38bdf8";
    ctx.font = "bold 9.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(tel.crashed ? "✕ 电调已锁死 (CRASH)" : "▲ 机头 NOSE", cx, 12);

    // Draw X-frame diagonal carbon arms
    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx - armDx, cy - armDy);
    ctx.lineTo(cx + armDx, cy + armDy);
    ctx.moveTo(cx + armDx, cy - armDy);
    ctx.lineTo(cx - armDx, cy + armDy);
    ctx.stroke();

    // Inner carbon centerline highlight
    ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Center Hub + Attitude Tilt Bubble (roll/pitch)
    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.5)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Crosshair + rotated artificial horizon bar inside center hub
    ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy);
    ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12);
    ctx.lineTo(cx, cy + 12);
    ctx.stroke();

    // Attitude dot & artificial horizon roll bar: roll (+right) -> bank visual
    const roll = tel.state[6];
    const pitch = tel.state[7];
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(roll);
    ctx.strokeStyle = tel.crashed ? "rgba(251, 113, 133, 0.8)" : "rgba(56, 189, 248, 0.78)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-13, 0);
    ctx.lineTo(13, 0);
    ctx.stroke();
    ctx.restore();

    const dotX = cx + Math.max(-11, Math.min(11, roll * 14));
    const dotY = cy - Math.max(-11, Math.min(11, pitch * 14));
    ctx.fillStyle = tel.crashed ? "#fb7185" : "#34d399";
    ctx.beginPath();
    ctx.arc(dotX, dotY, 4, 0, Math.PI * 2);
    ctx.fill();

    // Compact numeric roll/pitch badge below hub
    ctx.fillStyle = Math.abs(roll) > 0.45 ? "#fbbf24" : "#94a3b8";
    ctx.font = "600 8.5px monospace";
    ctx.textAlign = "center";
    ctx.fillText(
      `φ${((roll * 180) / Math.PI).toFixed(0)}° θ${((pitch * 180) / Math.PI).toFixed(0)}°`,
      cx,
      cy + 26
    );

    // 4 Motor Pods:
    //   M2 (idx 1, FL): top-left,  CW (+1 visual)
    //   M1 (idx 0, FR): top-right, CCW (-1 visual)
    //   M3 (idx 2, RL): bot-left,  CCW (-1 visual)
    //   M4 (idx 3, RR): bot-right, CW (+1 visual)
    const pods: {
      idx: number;
      label: string;
      spinLabel: string;
      x: number;
      y: number;
      sideAlign: "left" | "right";
      spinSign: 1 | -1;
    }[] = [
      { idx: 1, label: "M2 前左", spinLabel: "CW ↻", x: cx - armDx, y: cy - armDy, sideAlign: "left", spinSign: 1 },
      { idx: 0, label: "M1 前右", spinLabel: "CCW ↺", x: cx + armDx, y: cy - armDy, sideAlign: "right", spinSign: -1 },
      { idx: 2, label: "M3 后左", spinLabel: "CCW ↺", x: cx - armDx, y: cy + armDy, sideAlign: "left", spinSign: -1 },
      { idx: 3, label: "M4 后右", spinLabel: "CW ↻", x: cx + armDx, y: cy + armDy, sideAlign: "right", spinSign: 1 },
    ];

    const span = Math.max(fMax - fMin, 0.1);
    const trimNorm = Math.max(0, Math.min(1, (trimThrust - fMin) / span));
    const startAngle = Math.PI * 0.75;
    const sweepTotal = Math.PI * 1.5;

    for (const pod of pods) {
      const f = tel.crashed ? 0 : tel.thrusts[pod.idx];
      const fRef = tel.crashed ? 0 : tel.uRef[pod.idx];
      const norm = tel.crashed ? 0 : Math.max(0, Math.min(1, (f - fMin) / span));
      const normRef = tel.crashed ? 0 : Math.max(0, Math.min(1, (fRef - fMin) / span));
      const rGauge = 20;

      // Motor pod dark circular backdrop
      ctx.fillStyle = "rgba(8, 15, 28, 0.9)";
      ctx.beginPath();
      ctx.arc(pod.x, pod.y, rGauge, 0, Math.PI * 2);
      ctx.fill();

      // Background arc track
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = 4.2;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(pod.x, pod.y, rGauge - 2, startAngle, startAngle + sweepTotal);
      ctx.stroke();

      // Color by load ratio
      const col = tel.crashed
        ? "#64748b"
        : norm > 0.86
          ? "#fb7185"
          : norm > 0.68
            ? "#fbbf24"
            : pod.idx < 2
              ? "#38bdf8"
              : "#34d399";

      // Active thrust arc
      if (norm > 0.01) {
        ctx.strokeStyle = col;
        ctx.lineWidth = 4.2;
        ctx.beginPath();
        ctx.arc(pod.x, pod.y, rGauge - 2, startAngle, startAngle + sweepTotal * norm);
        ctx.stroke();
      }

      // Hover trim reference tick
      const trimAng = startAngle + sweepTotal * trimNorm;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pod.x + Math.cos(trimAng) * (rGauge - 6), pod.y + Math.sin(trimAng) * (rGauge - 6));
      ctx.lineTo(pod.x + Math.cos(trimAng) * (rGauge + 1), pod.y + Math.sin(trimAng) * (rGauge + 1));
      ctx.stroke();

      // Pre-QP u_ref marker if QP modified thrust
      if (!tel.crashed && Math.abs(f - fRef) > 0.08) {
        const refAng = startAngle + sweepTotal * normRef;
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(pod.x + Math.cos(refAng) * (rGauge - 2), pod.y + Math.sin(refAng) * (rGauge - 2), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Spinning 3-blade rotor inside gauge
      if (!tel.crashed) {
        this.rotorSpinAngles[pod.idx] += pod.spinSign * (8 + 26 * Math.sqrt(norm)) * dt;
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.0;
        for (let b = 0; b < 3; b++) {
          const a = this.rotorSpinAngles[pod.idx] + (b * Math.PI * 2) / 3;
          ctx.beginPath();
          ctx.moveTo(pod.x, pod.y);
          ctx.lineTo(pod.x + Math.cos(a) * 10, pod.y + Math.sin(a) * 10);
          ctx.stroke();
        }
      } else {
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pod.x - 5, pod.y - 5);
        ctx.lineTo(pod.x + 5, pod.y + 5);
        ctx.moveTo(pod.x + 5, pod.y - 5);
        ctx.lineTo(pod.x - 5, pod.y + 5);
        ctx.stroke();
      }

      // Motor text & live Newton readout + QP delta badge
      const tx = pod.sideAlign === "left" ? pod.x - rGauge - 6 : pod.x + rGauge + 6;
      ctx.textAlign = pod.sideAlign === "left" ? "right" : "left";
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "600 9.5px sans-serif";
      ctx.fillText(`${pod.label}`, tx, pod.y - 7);

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 11px monospace";
      ctx.fillText(`${f.toFixed(2)} N`, tx, pod.y + 5);

      const delta = f - fRef;
      ctx.font = "600 9px monospace";
      if (!tel.crashed && Math.abs(delta) > 0.08) {
        ctx.fillStyle = "#fbbf24";
        ctx.fillText(`QP ${delta > 0 ? "+" : ""}${delta.toFixed(2)}`, tx, pod.y + 16);
      } else {
        ctx.fillStyle = "#64748b";
        ctx.fillText(pod.spinLabel, tx, pod.y + 16);
      }
    }

    // --- Bottom Net Wrench Strip (Total Lift + Roll/Pitch/Yaw Torque Balance) ---
    const f1 = tel.crashed ? 0 : tel.thrusts[0];
    const f2 = tel.crashed ? 0 : tel.thrusts[1];
    const f3 = tel.crashed ? 0 : tel.thrusts[2];
    const f4 = tel.crashed ? 0 : tel.thrusts[3];
    const fTot = f1 + f2 + f3 + f4;
    const rollMix = (-f1 + f2 + f3 - f4) / (2 * span); // normalized [-1, 1]
    const pitchMix = (-f1 - f2 + f3 + f4) / (2 * span);
    const yawMix = (-f1 + f2 - f3 + f4) / (2 * span);

    const barY = h - 22;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(4, h - 34);
    ctx.lineTo(w - 4, h - 34);
    ctx.stroke();

    ctx.textAlign = "left";
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 9.5px monospace";
    ctx.fillText(`ΣF ${fTot.toFixed(1)}N`, 4, barY + 4);

    const torques: { label: string; val: number; x0: number }[] = [
      { label: "滚转τx", val: rollMix, x0: w * 0.31 },
      { label: "俯仰τy", val: pitchMix, x0: w * 0.56 },
      { label: "偏航τz", val: yawMix, x0: w * 0.81 },
    ];
    const barW = w * 0.19;
    for (const tq of torques) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "9px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(tq.label, tq.x0, barY - 2);

      // Track
      ctx.fillStyle = "rgba(148, 163, 184, 0.18)";
      ctx.fillRect(tq.x0 - barW * 0.5, barY + 2, barW, 5);
      // Center tick
      ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
      ctx.fillRect(tq.x0 - 0.5, barY + 1, 1, 7);
      // Bidirectional fill
      const clamped = Math.max(-1, Math.min(1, tq.val));
      const fillLen = clamped * (barW * 0.5);
      ctx.fillStyle = clamped >= 0 ? "#38bdf8" : "#fbbf24";
      ctx.fillRect(fillLen >= 0 ? tq.x0 : tq.x0 + fillLen, barY + 2, Math.abs(fillLen), 5);
    }
  }

  private drawClfCbfChart() {
    const setup = this.setupCanvas(this.clfCbfCanvas);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(148, 197, 255, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const n = this.history.length;
    if (n < 2) return;

    const plotLine = (
      getter: (p: SamplePoint) => number,
      yMin: number,
      yMax: number,
      color: string,
      dashed = false
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.75;
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = (i / (this.maxHistory - 1)) * w;
        const val = getter(this.history[i]);
        const norm = (val - yMin) / Math.max(yMax - yMin, 1e-6);
        const y = h - 4 - Math.max(0, Math.min(1, norm)) * (h - 8);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };

    const zeroY = h - 4 - ((0 - -0.6) / (1.8 - -0.6)) * (h - 8);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, zeroY);
    ctx.lineTo(w, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);

    plotLine((p) => Math.min(p.v, 1.8), -0.6, 1.8, "#38bdf8");
    plotLine((p) => p.h, -0.6, 1.8, "#34d399");
    plotLine((p) => p.m, -0.6, 1.8, "#fbbf24", true);
  }

  private drawThrustChart(fMin: number, fMax: number) {
    const setup = this.setupCanvas(this.thrustCanvas);
    if (!setup) return;
    const { ctx, w, h } = setup;
    ctx.clearRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(251, 113, 133, 0.35)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(0, 5);
    ctx.lineTo(w, 5);
    ctx.moveTo(0, h - 5);
    ctx.lineTo(w, h - 5);
    ctx.stroke();
    ctx.setLineDash([]);

    const n = this.history.length;
    if (n < 2) return;

    const colors = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24"];
    for (let m = 0; m < 4; m++) {
      ctx.strokeStyle = colors[m];
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = (i / (this.maxHistory - 1)) * w;
        const norm = (this.history[i].f[m] - fMin) / Math.max(fMax - fMin, 0.1);
        const y = h - 5 - Math.max(0, Math.min(1, norm)) * (h - 10);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }
}
