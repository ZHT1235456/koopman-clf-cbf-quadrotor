/**
 * Main entry point wiring the unknown 6-DOF X-quadrotor plant,
 * derivative-free Koopman generator identification, CLF-CBF-QP control loop,
 * Three.js racing visualization, interactive HUD, and Tauri 2 window controls.
 */

import "./style.css";
import { fitKoopmanGenerator } from "./control/generator";
import { KoopmanRacingPolicy } from "./control/policy";
import { RacingScene } from "./scene/RacingScene";
import {
  type CrashPhysicsState,
  detectCollision,
  initCrashPhysics,
  physQuatToThreeQuat,
  stepCrashPhysics,
} from "./sim/collision";
import { collectBlackBoxDataset, DEFAULT_PLANT_PARAMS, stepPlantZOH } from "./sim/plant";
import { getTrack, isInsideGateAperture } from "./sim/trajectory";
import type { ControllerSettings, PlantParams, StepTelemetry, TrackSpec } from "./sim/types";
import { getFullscreenWindow, quitApplication, setFullscreenWindow, toggleFullscreenWindow } from "./tauriBridge";
import { HudController } from "./ui/HudController";

const CONTROL_DT = 0.02;

class SimulationApp {
  private readonly scene: RacingScene;
  private readonly hud: HudController;

  private plantParams: PlantParams = { ...DEFAULT_PLANT_PARAMS };
  private settings: ControllerSettings = {
    mode: "proposed_joint",
    lambdaScale: 1.0,
    gammaScale: 1.0,
    thrustLimitScale: 1.0,
    speedScale: 1.0,
    enableObstacles: true,
  };

  private track: TrackSpec = getTrack("grand_prix");
  private policy!: KoopmanRacingPolicy;

  private state: Float64Array = new Float64Array(12);
  private simTime = 0;
  private accumulator = 0;
  private lastFrameMs = performance.now();
  private paused = false;

  private lap = 1;
  private nextGateIdx = 0;
  private prevAxial = 0;
  private totalGatesPassed = 0;
  private totalGateChecks = 0;
  private cbfInterventions = 0;
  private fallbackCount = 0;
  private safetyViolations = 0;
  private crashState: CrashPhysicsState | null = null;

  private lastTelemetry!: StepTelemetry;

  constructor() {
    const canvas = document.getElementById("webgl-canvas") as HTMLCanvasElement;
    const hudRoot = document.getElementById("hud-root")!;

    this.scene = new RacingScene(canvas);
    this.hud = new HudController(hudRoot, {
      onTogglePause: () => {
        this.paused = !this.paused;
        this.hud.setPaused(this.paused);
      },
      onReset: () => this.resetFlight(),
      onReidentify: () => this.reidentifyAndReset(),
      onToggleFullscreen: async () => {
        const nextFs = await toggleFullscreenWindow();
        this.hud.setFullscreenState(nextFs);
      },
      onQuit: () => {
        void quitApplication();
      },
      onTrackChange: (id) => {
        this.track = getTrack(id);
        this.reidentifyAndReset();
      },
      onCameraChange: (cam) => this.scene.setCameraMode(cam),
      onLightingChange: (light) => this.scene.setLightingMode(light),
      onSettingsChange: (partial) => {
        this.settings = { ...this.settings, ...partial };
        this.scene.gates.setShowObstacles(this.settings.enableObstacles);
      },
      onVisualChange: (opts) => {
        this.scene.setShowReference(opts.showRef);
        this.scene.setShowTrail(opts.showTrail);
        this.scene.gates.setShowFunnels(opts.showFunnels);
      },
      onMassChange: (mass) => {
        this.plantParams.mass = mass;
      },
      onWindChange: (wind) => {
        this.plantParams.windIntensity = wind;
      },
      onTriggerFaultCrash: () => this.triggerFaultCrash(),
      onRecoverWithSafety: () => {
        this.settings = { ...this.settings, mode: "proposed_joint", enableObstacles: true };
        this.hud.selectControllerMode("proposed_joint");
        const obsChk = document.querySelector("#chk-obstacles") as HTMLInputElement | null;
        if (obsChk) obsChk.checked = true;
        this.scene.gates.setShowObstacles(true);
        this.resetFlight();
      },
    });

    this.bindKeyboardShortcuts();
    (window as unknown as Record<string, unknown>).__droneStudio = {
      setPaused: (p: boolean) => {
        this.paused = p;
        this.hud.setPaused(p);
      },
      renderShot: (azDeg: number, elDeg: number, dist?: number) => {
        this.scene.renderDroneStudioShot(azDeg, elDeg, dist);
      },
      setCamera: (px: number, py: number, pz: number, tx: number, ty: number, tz: number, fov?: number) => {
        this.scene.setStudioCamera(px, py, pz, tx, ty, tz, fov);
      },
    };
    void getFullscreenWindow().then((fs) => this.hud.setFullscreenState(fs));

    this.reidentifyAndReset();
    requestAnimationFrame(this.loop);
  }

  private reidentifyAndReset() {
    // Identify from nominal black-box trajectories without accessing plant derivatives
    const dataset = collectBlackBoxDataset(DEFAULT_PLANT_PARAMS, 220, 16, CONTROL_DT, 20261127);
    const generator = fitKoopmanGenerator(dataset);
    this.policy = new KoopmanRacingPolicy(generator, this.plantParams.fMin, this.plantParams.fMax, this.track, dataset);
    this.hud.updateDiagnostics(this.policy.diagnostics);

    this.scene.loadTrack(this.track);
    this.scene.gates.setShowObstacles(this.settings.enableObstacles);
    this.resetFlight();
  }

  private resetFlight() {
    this.simTime = 0;
    this.accumulator = 0;
    this.lap = 1;
    this.nextGateIdx = 0;
    this.totalGatesPassed = 0;
    this.totalGateChecks = 0;
    this.cbfInterventions = 0;
    this.fallbackCount = 0;
    this.safetyViolations = 0;
    this.crashState = null;

    const ref0 = this.track.evaluateReference(0);
    this.state = new Float64Array([
      ref0.pos[0] + 0.18,
      ref0.pos[1] - 0.15,
      ref0.pos[2] + 0.1,
      ref0.vel[0] * 0.85,
      ref0.vel[1] * 0.85,
      ref0.vel[2] * 0.85,
      0,
      0.04,
      ref0.yaw,
      0,
      0,
      ref0.yawRate,
    ]);

    this.prevAxial = this.computeGateAxial(this.state, 0);
    this.scene.clearTrail();
    this.hud.clearCharts();

    // Prime initial telemetry
    const refScaled = this.evaluateScaledRef(0);
    const out = this.policy.computeControl(this.state, refScaled, this.track, this.nextGateIdx, this.settings);
    this.lastTelemetry = this.buildTelemetry(out, refScaled);
    this.hud.updateTelemetry(
      this.lastTelemetry,
      this.track.gates.length,
      this.plantParams.fMin,
      this.plantParams.fMax
    );
  }

  private evaluateScaledRef(t: number) {
    const s = this.settings.speedScale;
    const raw = this.track.evaluateReference(t * s);
    return {
      pos: raw.pos,
      vel: [raw.vel[0] * s, raw.vel[1] * s, raw.vel[2] * s] as [number, number, number],
      acc: [raw.acc[0] * s * s, raw.acc[1] * s * s, raw.acc[2] * s * s] as [number, number, number],
      jerk: [raw.jerk[0] * s * s * s, raw.jerk[1] * s * s * s, raw.jerk[2] * s * s * s] as [
        number,
        number,
        number
      ],
      yaw: raw.yaw,
      yawRate: raw.yawRate * s,
    };
  }

  private computeGateAxial(x: Float64Array, gIdx: number): number {
    const g = this.track.gates[gIdx];
    return (
      (x[0] - g.center[0]) * g.normal[0] +
      (x[1] - g.center[1]) * g.normal[1] +
      (x[2] - g.center[2]) * g.normal[2]
    );
  }

  private triggerFaultCrash() {
    if (this.crashState) return;
    this.paused = false;
    this.hud.setPaused(false);
    this.crashState = initCrashPhysics(
      this.state,
      {
        collided: true,
        reason: "突发电机失速 / 强侧向冲击测试",
        normal: [0.35, -0.35, 0.87],
        penetration: 0,
      },
      [9.5, -7.2, 6.0]
    );
    this.scene.gates.triggerCrashBurst(this.crashState.pos, Math.max(this.crashState.impactSpeed, 4.5));
  }

  private stepSimulation() {
    const ref = this.evaluateScaledRef(this.simTime);

    if (this.crashState) {
      this.state = stepCrashPhysics(this.crashState, CONTROL_DT);
      this.simTime += CONTROL_DT;
      const threeQuat = physQuatToThreeQuat(this.crashState.quatPhys);
      const speed = Math.hypot(this.state[3], this.state[4], this.state[5]);
      const err = Math.hypot(
        this.state[0] - ref.pos[0],
        this.state[1] - ref.pos[1],
        this.state[2] - ref.pos[2]
      );
      this.lastTelemetry = {
        ...this.lastTelemetry,
        time: this.simTime,
        state: this.state,
        refPos: ref.pos,
        refVel: ref.vel,
        thrusts: [0, 0, 0, 0],
        uRef: [0, 0, 0, 0],
        qpChanged: false,
        trackingError: err,
        speed,
        crashed: true,
        crashReason: this.crashState.reason,
        crashImpactSpeed: this.crashState.impactSpeed,
        crashThreeQuat: threeQuat,
      };
      return;
    }

    const out = this.policy.computeControl(this.state, ref, this.track, this.nextGateIdx, this.settings);

    if (out.qpChanged) this.cbfInterventions++;
    if (out.qpFallbackTier > 0) this.fallbackCount++;
    if (out.minPhysicalMargin < 0) this.safetyViolations++;

    // Advance nonlinear 6-DOF plant in 4x 5ms substeps with per-substep 5-part collision detection
    const substeps = 4;
    const subDt = CONTROL_DT / substeps;
    let hit = { collided: false, reason: "", normal: [0, 0, 1] as [number, number, number], penetration: 0 };
    for (let s = 0; s < substeps; s++) {
      this.state = stepPlantZOH(this.state, out.thrusts, this.plantParams, subDt, 1, this.simTime + s * subDt);
      const subHit = detectCollision(this.state, this.track, this.settings.enableObstacles);
      if (subHit.collided) {
        hit = subHit;
        this.simTime += (s + 1) * subDt;
        break;
      }
    }
    if (!hit.collided) {
      this.simTime += CONTROL_DT;
    }

    if (hit.collided) {
      this.crashState = initCrashPhysics(this.state, hit);
      this.scene.gates.triggerCrashBurst(this.crashState.pos, this.crashState.impactSpeed);
      this.state = stepCrashPhysics(this.crashState, 0);
      this.lastTelemetry = {
        ...this.buildTelemetry(out, ref),
        thrusts: [0, 0, 0, 0],
        uRef: [0, 0, 0, 0],
        crashed: true,
        crashReason: hit.reason,
        crashImpactSpeed: this.crashState.impactSpeed,
        crashThreeQuat: physQuatToThreeQuat(this.crashState.quatPhys),
      };
      return;
    }

    // Gate passage detection
    const curAxial = this.computeGateAxial(this.state, this.nextGateIdx);
    if (this.prevAxial < 0 && curAxial >= 0) {
      const g = this.track.gates[this.nextGateIdx];
      this.totalGateChecks++;
      if (isInsideGateAperture(this.state, g)) {
        this.totalGatesPassed++;
        this.scene.gates.triggerGatePass(this.nextGateIdx);
      }
      this.nextGateIdx = (this.nextGateIdx + 1) % this.track.gates.length;
      if (this.nextGateIdx === 0) this.lap++;
      this.prevAxial = this.computeGateAxial(this.state, this.nextGateIdx);
    } else {
      this.prevAxial = curAxial;
    }

    this.lastTelemetry = this.buildTelemetry(out, ref);
  }

  private buildTelemetry(
    out: ReturnType<KoopmanRacingPolicy["computeControl"]>,
    ref: ReturnType<SimulationApp["evaluateScaledRef"]>
  ): StepTelemetry {
    const lapPeriod = this.track.lapDuration / this.settings.speedScale;
    const err = Math.hypot(
      this.state[0] - ref.pos[0],
      this.state[1] - ref.pos[1],
      this.state[2] - ref.pos[2]
    );
    const speed = Math.hypot(this.state[3], this.state[4], this.state[5]);

    return {
      mode: this.settings.mode,
      time: this.simTime,
      lapTime: this.simTime % lapPeriod,
      lap: this.lap,
      nextGateIndex: this.nextGateIdx,
      totalGatesPassed: this.totalGatesPassed,
      totalGateChecks: this.totalGateChecks,
      state: this.state,
      refPos: ref.pos,
      refVel: ref.vel,
      thrusts: out.thrusts,
      uRef: out.uRefThrusts,
      vClf: out.vClf,
      minBarrier: out.minBarrier,
      minPhysicalMargin: out.minPhysicalMargin,
      compatibilityMargin: out.compatibilityMargin,
      qpChanged: out.qpChanged,
      qpFallbackTier: out.qpFallbackTier,
      cbfOk: out.cbfOk,
      qpTimeMs: out.qpTimeMs,
      trackingError: err,
      speed,
      activeBarrierLabel: out.activeBarrierLabel,
      cbfInterventions: this.cbfInterventions,
      fallbackCount: this.fallbackCount,
      safetyViolations: this.safetyViolations,
      crashed: false,
      crashReason: "",
      crashImpactSpeed: 0,
    };
  }

  private loop = (nowMs: number) => {
    const dt = Math.min((nowMs - this.lastFrameMs) / 1000, 0.05);
    this.lastFrameMs = nowMs;

    if (!this.paused) {
      this.accumulator += dt;
      let stepped = false;
      while (this.accumulator >= CONTROL_DT) {
        this.stepSimulation();
        this.accumulator -= CONTROL_DT;
        stepped = true;
      }
      if (stepped) {
        this.hud.updateTelemetry(
          this.lastTelemetry,
          this.track.gates.length,
          this.plantParams.fMin,
          this.plantParams.fMax
        );
      }
    }

    this.scene.update(dt, this.lastTelemetry, this.plantParams.fMin, this.plantParams.fMax);
    requestAnimationFrame(this.loop);
  };

  private bindKeyboardShortcuts() {
    window.addEventListener("keydown", async (e) => {
      if (e.code === "Space") {
        e.preventDefault();
        this.paused = !this.paused;
        this.hud.setPaused(this.paused);
      } else if (e.key === "r" || e.key === "R") {
        this.resetFlight();
      } else if (e.key === "i" || e.key === "I") {
        this.reidentifyAndReset();
      } else if (e.key === "1") {
        this.selectCamera("chase");
      } else if (e.key === "2") {
        this.selectCamera("fpv");
      } else if (e.key === "3") {
        this.selectCamera("orbit");
      } else if (e.key === "4") {
        this.selectCamera("gate_cinematic");
      } else if (e.key === "F11" || (e.altKey && e.key === "Enter")) {
        e.preventDefault();
        const fs = await toggleFullscreenWindow();
        this.hud.setFullscreenState(fs);
      } else if (e.key === "Escape") {
        const fs = await setFullscreenWindow(false);
        this.hud.setFullscreenState(fs);
      }
    });
  }

  private selectCamera(mode: "chase" | "fpv" | "orbit" | "gate_cinematic") {
    this.scene.setCameraMode(mode);
    document.querySelectorAll("[data-cam]").forEach((el) => {
      el.classList.toggle("selected", (el as HTMLElement).dataset.cam === mode);
    });
  }
}

new SimulationApp();
