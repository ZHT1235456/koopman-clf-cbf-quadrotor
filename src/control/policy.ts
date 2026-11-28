/**
 * Compatible Koopman-CLF-CBF controller for 6-DOF racing quadrotor.
 * - Synthesizes CARE CLF and nominal feedback directly from the learned Koopman generator.
 * - Constructs braking-augmented HOCBFs for arena bounds, racing gate funnels, obstacle pylons, and attitude limits.
 * - Evaluates Theorem 2 compatibility margin across candidate (lambda, gamma, braking) pairs
 *   for Proposed (Joint Synthesis) vs Independent Synthesis vs CLF-Only.
 */

import { attitudeMatrix, clamp, eye, matMul, matTranspose, solveCARE, solveLinearMulti, wrapAngle, zeros } from "../math/linalg";
import type { BlackBoxDataset } from "../sim/plant";
import type { ControllerSettings, KoopmanDiagnostics, ReferenceSample, TrackSpec } from "../sim/types";
import { evaluateLearnedWorldDynamics, type KoopmanGenerator } from "./generator";
import { INPUT_DIM, STATE_DIM } from "./lift";
import { solveBoundedCbfFilterQP, solveBoundedClfCbfQP, solveMinimaxBox } from "./qpSolver";
import {
  fitSuperMimicWorldModel,
  SuperMimicRacingActor,
  type SuperMimicWorldModel,
} from "./superMimic";

export interface PolicyEvaluation {
  thrusts: [number, number, number, number];
  uRefThrusts: [number, number, number, number];
  vClf: number;
  minBarrier: number;
  minPhysicalMargin: number;
  compatibilityMargin: number;
  qpChanged: boolean;
  qpFallbackTier: 0 | 1 | 2;
  cbfOk: boolean;
  qpTimeMs: number;
  activeBarrierLabel: string;
}

interface CandidateParams {
  clfRate: number;
  gamma: number;
  kVel: number;
  kTilt: number;
}

export class KoopmanRacingPolicy {
  public readonly generator: KoopmanGenerator;
  public readonly diagnostics: KoopmanDiagnostics;

  private readonly P: Float64Array[]; // 12 x 12 normalized CARE Lyapunov matrix
  private readonly K: Float64Array[]; // 4 x 12 LQR gain
  private readonly BhoverPinV: Float64Array[]; // 4 x 12 pseudoinverse for learned feedforward
  private readonly baseParams: CandidateParams;
  private readonly indParams: CandidateParams;
  private readonly superMimicActor: SuperMimicRacingActor | null = null;
  private readonly fMinBase: number;
  private readonly fMaxBase: number;
  private readonly hScale = 1.0;

  constructor(
    generator: KoopmanGenerator,
    fMin: number,
    fMax: number,
    track: TrackSpec,
    superMimicSource?: BlackBoxDataset | SuperMimicWorldModel
  ) {
    this.generator = generator;
    this.fMinBase = fMin;
    this.fMaxBase = fMax;

    const A = generator.linearDrift;
    const B = generator.linearInput;

    // Learned pseudoinverse (B^T B + eps I)^{-1} B^T for feedforward without plant parameters
    const BT = matTranspose(B);
    const BTB = matMul(BT, B);
    for (let i = 0; i < INPUT_DIM; i++) BTB[i][i] += 1e-7;
    this.BhoverPinV = solveLinearMulti(BTB, BT);

    // State weights Q and input weights R tailored for agile gate tracking
    const Q = zeros(STATE_DIM, STATE_DIM);
    const qDiag = [16.0, 16.0, 22.0, 5.5, 5.5, 7.5, 11.0, 11.0, 5.0, 1.4, 1.4, 1.0];
    for (let i = 0; i < STATE_DIM; i++) Q[i][i] = qDiag[i];

    const halfCap = Math.min(fMax - generator.trimThrust, generator.trimThrust - fMin);
    const R = eye(INPUT_DIM, 1.2 / (halfCap * halfCap));

    const Pcare = solveCARE(A, B, Q, R);
    const RinvBT = solveLinearMulti(R, BT);
    this.K = matMul(RinvBT, Pcare);

    // Normalize P using its mean diagonal scale so V(t,x) stays O(0.1..1.5) during racing
    let traceP = 0;
    for (let i = 0; i < STATE_DIM; i++) traceP += Math.max(Pcare[i][i], 0);
    const normFactor = Math.max(traceP / STATE_DIM, 1.0);
    this.P = Pcare.map((row) => row.map((v) => v / normFactor));

    // Offline candidate search (Section 4.2): evaluate Theorem 2 compatibility margin
    // over representative initial/racing states near gates & pylons
    const candidates: CandidateParams[] = [];
    for (const clfRate of [0.65, 0.85, 1.1]) {
      for (const gamma of [2.8, 3.6, 4.4]) {
        for (const kVel of [0.38, 0.48, 0.58]) {
          for (const kTilt of [0.075, 0.105]) {
            candidates.push({ clfRate, gamma, kVel, kTilt });
          }
        }
      }
    }

    const sampleStates = this.buildDesignSamples(track);
    const halfBox = Math.min(fMax - generator.trimThrust, generator.trimThrust - fMin);
    const lo = new Float64Array(INPUT_DIM).fill(-halfBox);
    const hi = new Float64Array(INPUT_DIM).fill(halfBox);

    let bestJointScore = -Infinity;
    let bestJointCov = 0;
    let bestJoint: CandidateParams = { clfRate: 1.55, gamma: 3.1, kVel: 0.24, kTilt: 0.14 };

    let bestIndScore = -Infinity;
    let bestInd: CandidateParams = { clfRate: 1.9, gamma: 3.8, kVel: 0.16, kTilt: 0.10 };

    for (const cand of candidates) {
      let compatCount = 0;
      let marginSum = 0;
      let cbfScoreSum = 0;

      for (const sample of sampleStates) {
        const { a, b } = this.assembleConstraints(
          sample.x,
          sample.ref,
          track,
          sample.gateIdx,
          true,
          cand,
          true
        );
        const mm = solveMinimaxBox(a, b, lo, hi, 30);
        if (mm.value <= 1e-3) compatCount++;
        marginSum += -clamp(mm.value, -2.0, 2.0);
        cbfScoreSum += -Math.max(mm.value, 0);
      }

      const cov = compatCount / sampleStates.length;
      const jointScore = cov * 10.0 + marginSum / sampleStates.length;
      if (jointScore > bestJointScore) {
        bestJointScore = jointScore;
        bestJointCov = cov;
        bestJoint = cand;
      }

      // Independent synthesis favors aggressive nominal CLF/CBF rates independently of joint margin
      const indScore = cand.clfRate * 0.4 + cand.gamma * 0.3 + cbfScoreSum / sampleStates.length;
      if (indScore > bestIndScore) {
        bestIndScore = indScore;
        bestInd = cand;
      }
    }

    this.baseParams = bestJoint;
    this.indParams = bestInd;

    let smValRmse = 0;
    let smTrainMs = 0;
    if (superMimicSource) {
      const wm =
        "trajectories" in superMimicSource
          ? fitSuperMimicWorldModel(superMimicSource, fMin, fMax)
          : superMimicSource;
      this.superMimicActor = new SuperMimicRacingActor(wm, fMin, fMax, track);
      smValRmse = wm.valRmse;
      smTrainMs = ("trajectories" in superMimicSource ? wm.fitMs : 0) + this.superMimicActor.trainMs;
    }

    this.diagnostics = {
      liftDim: generator.liftDim,
      stateDim: generator.stateDim,
      inputDim: generator.inputDim,
      selectedRidge: generator.selectedRidge,
      trainWindows: generator.trainWindows,
      valWindows: generator.valWindows,
      valNrmse: generator.valNrmse,
      trimThrustPerMotor: generator.trimThrust,
      identifyMs: generator.identifyMs,
      ptCompatibilityCoverage: bestJointCov,
      clfDecayRate: bestJoint.clfRate,
      synthesisWinner: `λ=${bestJoint.clfRate.toFixed(2)}, γ=${bestJoint.gamma.toFixed(2)}, κv=${bestJoint.kVel.toFixed(2)}`,
      superMimicValRmse: smValRmse,
      superMimicTrainMs: smTrainMs,
    };
  }

  private buildDesignSamples(
    track: TrackSpec
  ): { x: Float64Array; ref: ReferenceSample; gateIdx: number }[] {
    const samples: { x: Float64Array; ref: ReferenceSample; gateIdx: number }[] = [];
    const nSamples = 36;
    for (let i = 0; i < nSamples; i++) {
      const t = (i / nSamples) * track.lapDuration;
      const ref = track.evaluateReference(t);
      const gateIdx = Math.floor((i / nSamples) * track.gates.length) % track.gates.length;
      const g = track.gates[gateIdx];

      const dx = ref.pos[0] - g.center[0];
      const dy = ref.pos[1] - g.center[1];
      const dz = ref.pos[2] - g.center[2];
      const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
      const sgn = i % 2 === 0 ? 1 : -1;

      if (g.shape === "rect" && Math.abs(dPara) < 1.8) {
        const px = ref.pos[0] + 0.16 * sgn * g.right[0] + 0.035 * sgn * g.up[0];
        const py = ref.pos[1] + 0.16 * sgn * g.right[1] + 0.035 * sgn * g.up[1];
        const pz = clamp(
          ref.pos[2] + 0.16 * sgn * g.right[2] + 0.035 * sgn * g.up[2],
          track.arena.zMin + 0.25,
          track.arena.zMax - 0.25
        );
        const x = new Float64Array([
          px,
          py,
          pz,
          ref.vel[0] + 0.18 * sgn,
          ref.vel[1] - 0.15 * sgn,
          ref.vel[2],
          g.rollAngle * 0.85,
          0.1,
          ref.yaw,
          0,
          0,
          ref.yawRate,
        ]);
        samples.push({ x, ref, gateIdx });
      } else {
        // Perturb slightly off-track and toward gate rim / obstacle to test nontrivial conflict states
        const x = new Float64Array([
          ref.pos[0] + 0.22 * sgn,
          ref.pos[1] - 0.18 * sgn,
          clamp(ref.pos[2] + 0.12 * Math.sin(i), track.arena.zMin + 0.25, track.arena.zMax - 0.25),
          ref.vel[0] + 0.25 * sgn,
          ref.vel[1] - 0.2 * sgn,
          ref.vel[2],
          0.06 * sgn,
          0.12,
          ref.yaw,
          0,
          0,
          ref.yawRate,
        ]);
        samples.push({ x, ref, gateIdx });
      }
    }
    return samples;
  }

  /**
   * Compute large-angle ZYX flat-output desired state & feedforward thrust deviation
   * using ONLY the learned Koopman hover matrices (linearDrift/linearInput) and trimThrust.
   * When approaching a tilted rectangular gate under CBF-enabled modes, applies smooth C^2
   * roll-bank guidance so CLF nominal control cooperates with the attitude-alignment CBF.
   */
  private computeDesiredTrajectoryState(
    ref: ReferenceSample,
    yawNow: number,
    rectGate?: {
      rollAngle: number;
      dPara: number;
      normal: readonly [number, number, number];
    } | null
  ): { xDes: Float64Array; xDesDot: Float64Array; uFf: Float64Array; rectBlend: number } {
    const gX = Math.max(Math.abs(this.generator.linearDrift[3][7]), 5.0);
    const gY = Math.max(Math.abs(this.generator.linearDrift[4][6]), 5.0);
    const gAvg = 0.5 * (gX + gY);
    const dLearn = clamp(-this.generator.linearDrift[3][3], 0.0, 0.35);

    const cy = Math.cos(ref.yaw);
    const sy = Math.sin(ref.yaw);
    const fxW = ref.acc[0] + dLearn * ref.vel[0];
    const fyW = ref.acc[1] + dLearn * ref.vel[1];
    const fzW = Math.max(gAvg + ref.acc[2], 2.5);

    const fxH = cy * fxW + sy * fyW;
    const fyH = -sy * fxW + cy * fyW;
    const fNorm = Math.hypot(fxH, fyH, fzW);

    // Exact large-angle ZYX Euler inversion matching b3 = Rz(yaw) * Ry(pitch) * Rx(roll) * e3
    const bxH = fxH / fNorm;
    const byH = fyH / fNorm;
    const bzH = fzW / fNorm;
    const rollDesCurve = clamp(Math.atan2(-byH, Math.hypot(bxH, bzH)), -0.95, 0.95);
    const pitchDes = clamp(Math.atan2(bxH, Math.max(bzH, 0.25)), -0.75, 0.75);

    // Gentle smooth C^2 roll lead across short slit window [-1.05, 0.22] so lateral drift stays tiny
    let rectBlend = 0;
    let dRollRateFeed = 0;
    let rollDes = rollDesCurve;
    if (rectGate) {
      const dp = rectGate.dPara;
      let dwDd = 0;
      if (dp >= -1.05 && dp <= -0.22) {
        const u = (dp + 1.05) / 0.83;
        rectBlend = 0.65 * u * u * (3 - 2 * u);
        dwDd = (0.65 * 6 * u * (1 - u)) / 0.83;
      } else if (dp > -0.22 && dp <= 0.14) {
        rectBlend = 0.65;
        dwDd = 0.0;
      } else if (dp > 0.14 && dp <= 0.34) {
        const u = (0.34 - dp) / 0.2;
        rectBlend = 0.65 * u * u * (3 - 2 * u);
        dwDd = -(0.65 * 6 * u * (1 - u)) / 0.2;
      }
      if (rectBlend > 0) {
        const deltaRoll = wrapAngle(rectGate.rollAngle - rollDesCurve);
        rollDes = clamp(rollDesCurve + rectBlend * deltaRoll, -0.95, 0.95);
        const vPara =
          ref.vel[0] * rectGate.normal[0] +
          ref.vel[1] * rectGate.normal[1] +
          ref.vel[2] * rectGate.normal[2];
        dRollRateFeed = dwDd * vPara * deltaRoll;
      }
    }

    // Exact SO(3) desired body angular rates from jerk + cooperative rect roll rate
    const Rdes = attitudeMatrix(rollDes, pitchDes, ref.yaw);
    const b3DesX = Rdes[2];
    const b3DesY = Rdes[5];
    const b3DesZ = Rdes[8];
    const jProj = b3DesX * ref.jerk[0] + b3DesY * ref.jerk[1] + b3DesZ * ref.jerk[2];
    const b3DotX = (ref.jerk[0] - jProj * b3DesX) / fNorm;
    const b3DotY = (ref.jerk[1] - jProj * b3DesY) / fNorm;
    const b3DotZ = (ref.jerk[2] - jProj * b3DesZ) / fNorm;

    const wxDesCurve = -(Rdes[1] * b3DotX + Rdes[4] * b3DotY + Rdes[7] * b3DotZ);
    const wxDes = clamp(wxDesCurve + dRollRateFeed, -3.8, 3.8);
    const wyDes = clamp(Rdes[0] * b3DotX + Rdes[3] * b3DotY + Rdes[6] * b3DotZ, -3.5, 3.5);
    const wzDes = clamp(ref.yawRate * Rdes[8], -2.8, 2.8);

    const xDes = new Float64Array([
      ref.pos[0],
      ref.pos[1],
      ref.pos[2],
      ref.vel[0],
      ref.vel[1],
      ref.vel[2],
      rollDes,
      pitchDes,
      ref.yaw,
      wxDes,
      wyDes,
      wzDes,
    ]);

    const xDesDot = new Float64Array([
      ref.vel[0],
      ref.vel[1],
      ref.vel[2],
      ref.acc[0],
      ref.acc[1],
      ref.acc[2],
      wxDes,
      wyDes,
      ref.yawRate,
      0,
      0,
      0,
    ]);

    // Non-double-counted learned collective feedforward (orthogonal projection onto b3Des) + rotational residual
    const { drift } = evaluateLearnedWorldDynamics(this.generator, xDes);
    const res = new Float64Array(STATE_DIM);
    const cyNow = Math.cos(yawNow);
    const syNow = Math.sin(yawNow);
    const dxDot = xDesDot[3] - drift[3];
    const dyDot = xDesDot[4] - drift[4];
    res[3] = cyNow * dxDot + syNow * dyDot;
    res[4] = -syNow * dxDot + cyNow * dyDot;
    res[5] = 0;
    res[9] = xDesDot[9] - drift[9];
    res[10] = xDesDot[10] - drift[10];
    res[11] = xDesDot[11] - drift[11];

    // Altitude-preserving vertical lift feedforward: T * b3_z = m * fzW  =>  T = m * fzW / b3_z
    const fLift = fzW / Math.max(b3DesZ, 0.58);
    const colFf = clamp(this.generator.trimThrust * (fLift / gAvg - 1.0), -1.6, 1.8);
    const uFf = new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) {
      let s = 0;
      const row = this.BhoverPinV[m];
      for (let k = 9; k < STATE_DIM; k++) s += row[k] * res[k];
      uFf[m] = clamp(colFf + s, -1.8, 2.0);
    }

    return { xDes, xDesDot, uFf, rectBlend };
  }

  /**
   * Assemble CLF row (index 0) and braking-augmented CBF rows (indices 1..q)
   * using the shared learned Koopman generator dynamics.
   */
  private assembleConstraints(
    x: Float64Array,
    ref: ReferenceSample,
    track: TrackSpec,
    nextGateIdx: number,
    enableObstacles: boolean,
    cand: CandidateParams,
    enableGateGuidance = true
  ): {
    a: Float64Array;
    b: Float64Array[];
    uRef: Float64Array;
    vClf: number;
    minBarrier: number;
    minPhysMargin: number;
    activeLabel: string;
  } {
    const { drift, inputCols } = evaluateLearnedWorldDynamics(this.generator, x);

    let activeRectGate: { rollAngle: number; dPara: number; normal: readonly [number, number, number] } | null = null;
    if (enableGateGuidance) {
      for (const offset of [0, -1]) {
        const idx = (nextGateIdx + offset + track.gates.length) % track.gates.length;
        const g = track.gates[idx];
        if (g.shape !== "rect") continue;
        const dx = x[0] - g.center[0];
        const dy = x[1] - g.center[1];
        const dz = x[2] - g.center[2];
        const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
        const qR = dx * g.right[0] + dy * g.right[1] + dz * g.right[2];
        if (dPara >= -1.05 && dPara <= 0.34 && Math.abs(qR) < g.halfWidth + 1.4) {
          activeRectGate = { rollAngle: g.rollAngle, dPara, normal: g.normal };
          break;
        }
      }
    }

    const { xDes, xDesDot, uFf, rectBlend } = this.computeDesiredTrajectoryState(ref, x[8], activeRectGate);

    // Error vector rotated into drone's horizontal yaw frame for P & K evaluation
    const yaw = x[8];
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const exW = x[0] - xDes[0];
    const eyW = x[1] - xDes[1];
    const evxW = x[3] - xDes[3];
    const evyW = x[4] - xDes[4];

    const eLocal = new Float64Array([
      cy * exW + sy * eyW,
      -sy * exW + cy * eyW,
      x[2] - xDes[2],
      cy * evxW + sy * evyW,
      -sy * evxW + cy * evyW,
      x[5] - xDes[5],
      x[6] - xDes[6],
      x[7] - xDes[7],
      wrapAngle(x[8] - xDes[8]),
      x[9] - xDes[9],
      x[10] - xDes[10],
      x[11] - xDes[11],
    ]);

    // Nominal LQR + Feedforward + residual tilt-lift compensation (fades out during banked slit transit)
    const cosNow = Math.max(Math.cos(x[6]) * Math.cos(x[7]), 0.55);
    const cosDes = Math.max(Math.cos(xDes[6]) * Math.cos(xDes[7]), 0.55);
    const tiltComp = this.generator.trimThrust * clamp(1 / cosNow - 1 / cosDes, -0.35, 0.55) * (1 - rectBlend);
    const uRef = new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) {
      let fb = 0;
      const km = this.K[m];
      for (let i = 0; i < STATE_DIM; i++) fb -= km[i] * eLocal[i];
      uRef[m] = uFf[m] + fb + tiltComp;
    }

    // Transform error back to world-aligned coordinates for CLF time derivative dV/dt = 2 e^T P (f + B u - xDesDot)
    // Since P is block-diagonal in horizontal x/y symmetry, we compute P*e in local frame and rotate pos/vel back to world
    const PeLocal = new Float64Array(STATE_DIM);
    for (let i = 0; i < STATE_DIM; i++) {
      let s = 0;
      const pi = this.P[i];
      for (let j = 0; j < STATE_DIM; j++) s += pi[j] * eLocal[j];
      PeLocal[i] = s;
    }
    let vClf = 0;
    for (let i = 0; i < STATE_DIM; i++) vClf += eLocal[i] * PeLocal[i];

    const PeWorld = new Float64Array(PeLocal);
    PeWorld[0] = cy * PeLocal[0] - sy * PeLocal[1];
    PeWorld[1] = sy * PeLocal[0] + cy * PeLocal[1];
    PeWorld[3] = cy * PeLocal[3] - sy * PeLocal[4];
    PeWorld[4] = sy * PeLocal[3] + cy * PeLocal[4];

    let av = cand.clfRate * vClf - 0.035;
    for (let i = 0; i < STATE_DIM; i++) av += 2 * PeWorld[i] * (drift[i] - xDesDot[i]);
    const bv = new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) {
      let s = 0;
      const col = inputCols[m];
      for (let i = 0; i < STATE_DIM; i++) s += 2 * PeWorld[i] * col[i];
      bv[m] = s;
    }

    // --- Assemble Braking + Tilt-Rate HOCBF constraints (Eq. 111 & Section 6.5) ---
    const aRows: number[] = [av];
    const bRows: Float64Array[] = [bv];
    let minBarrier = Infinity;
    let minPhysMargin = Infinity;
    let activeLabel = "安全包络正常";

    const R = attitudeMatrix(x[6], x[7], x[8]);
    // Thrust axis b3 = R * e3, and its time derivative approx b3_dot = R * (omega x e3)
    const b3x = R[2];
    const b3y = R[5];
    const b3z = R[8];
    const ox = x[9];
    const oy = x[10];
    // omega x e3 = [wy, -wx, 0]
    const b3dotX = R[0] * oy - R[1] * ox;
    const b3dotY = R[3] * oy - R[4] * ox;
    const b3dotZ = R[6] * oy - R[7] * ox;

    // Smooth 3rd-order backstepping HOCBF for 6-DOF quadrotor spatial safety:
    //   h(x) = s(p) + c1*(nIn . v) + c2*(nIn . g_learn*(b3 - e3)) + c3*(nIn . g_learn*b3_dot)
    // Provides full direct control authority on all 4 motor thrusts (via thrust magnitude & roll/pitch torque)
    // with zero deadzone, while remaining inactive away from boundaries.
    const gLearn = Math.max(Math.abs(this.generator.linearDrift[3][7]), 9.0);
    const addSpatialCbf = (
      label: string,
      sMargin: number,
      nxIn: number,
      nyIn: number,
      nzIn: number,
      gradPx: number,
      gradPy: number,
      gradPz: number,
      c1Scale = 1.0,
      c2Scale = 1.0,
      gammaScaleLocal = 1.0,
      zohBuffer = 0.0
    ) => {
      if (sMargin < minPhysMargin) minPhysMargin = sMargin;

      const c1 = cand.kVel * c1Scale;
      const c2 = cand.kTilt * c2Scale;
      const c3 = c2 * 0.16;

      const vIn = nxIn * x[3] + nyIn * x[4] + nzIn * x[5];
      const vCap = 0.16;
      const vInEff = vIn <= 0 ? vIn : vCap * Math.tanh(vIn / vCap);
      const dvIn = vIn <= 0 ? 1.0 : 1.0 / (Math.cosh(vIn / vCap) ** 2);

      const tiltIn = gLearn * (nxIn * b3x + nyIn * b3y + nzIn * (b3z - 1.0));
      const tiltRateIn = gLearn * (nxIn * b3dotX + nyIn * b3dotY + nzIn * b3dotZ);

      // Include ZOH safety tightening margin on physical barrier (Theorem 3, Eq. 218)
      const hVal = sMargin - zohBuffer + c1 * vInEff + c2 * tiltIn + c3 * tiltRateIn;
      if (hVal < minBarrier) {
        minBarrier = hVal;
        activeLabel = label;
      }

      // Exact spatial, velocity, attitude, and body-rate gradients of h(x) (full torque authority)
      const gradX = new Float64Array(STATE_DIM);
      gradX[0] = gradPx;
      gradX[1] = gradPy;
      gradX[2] = gradPz;
      gradX[3] = c1 * dvIn * nxIn;
      gradX[4] = c1 * dvIn * nyIn;
      gradX[5] = c1 * dvIn * nzIn;

      // d(b3)/d(roll) = -R[:,1], d(b3)/d(pitch) ≈ R[:,0]
      const dB3dRoll = -(nxIn * R[1] + nyIn * R[4] + nzIn * R[7]);
      const dB3dPitch = nxIn * R[0] + nyIn * R[3] + nzIn * R[6];
      gradX[6] = c2 * gLearn * dB3dRoll;
      gradX[7] = c2 * gLearn * dB3dPitch;
      gradX[9] = c3 * gLearn * dB3dRoll;
      gradX[10] = c3 * gLearn * dB3dPitch;

      // CBF constraint: -(grad_x(h)^T f_hat + gamma * h) - (grad_x(h)^T g_hat) u <= 0
      let lfh = 0;
      for (let i = 0; i < STATE_DIM; i++) lfh += gradX[i] * drift[i];
      const ah = -(lfh + cand.gamma * gammaScaleLocal * hVal) / this.hScale;
      const bh = new Float64Array(INPUT_DIM);
      for (let m = 0; m < INPUT_DIM; m++) {
        let lgh = 0;
        const col = inputCols[m];
        for (let i = 0; i < STATE_DIM; i++) lgh += gradX[i] * col[i];
        bh[m] = -lgh / this.hScale;
      }

      aRows.push(ah);
      bRows.push(bh);
    };

    // 1. Arena floor & ceiling & perimeter walls
    const { arena } = track;
    addSpatialCbf("地面高度限位", x[2] - arena.zMin, 0, 0, 1, 0, 0, 1);
    addSpatialCbf("顶棚高度限位", arena.zMax - x[2], 0, 0, -1, 0, 0, -1);
    addSpatialCbf("X 边界限位", arena.xMax - x[0], -1, 0, 0, -1, 0, 0);
    addSpatialCbf("X 负边界限位", x[0] - arena.xMin, 1, 0, 0, 1, 0, 0);
    addSpatialCbf("Y 边界限位", arena.yMax - x[1], 0, -1, 0, 0, -1, 0);
    addSpatialCbf("Y 负边界限位", x[1] - arena.yMin, 0, 1, 0, 0, 1, 0);

    // 2. Active, just-exited rect (-1), & upcoming Racing Gate Aperture Funnel CBFs
    for (let offset = -1; offset < 2; offset++) {
      const idx = (nextGateIdx + offset + track.gates.length) % track.gates.length;
      const g = track.gates[idx];
      if (offset < 0 && g.shape !== "rect") continue;
      const dx = x[0] - g.center[0];
      const dy = x[1] - g.center[1];
      const dz = x[2] - g.center[2];
      const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];

      if (g.shape === "rect") {
        // Hold exit attitude alignment until dPara > 0.19m so rear rotor tips clear bars cleanly
        if (dPara < -1.35 || dPara > 0.19) continue;
        const qR = dx * g.right[0] + dy * g.right[1] + dz * g.right[2];
        const qU = dx * g.up[0] + dy * g.up[1] + dz * g.up[2];
        if (Math.abs(qR) > g.halfWidth + 1.5 || Math.abs(qU) > g.halfHeight + 1.5) continue;

        // Target full alignment by dPara = -0.26m (ahead of physical bar slab) and hold flat across exit
        const dEff = Math.min(0, dPara + 0.26);

        // A. Coupled Attitude-Alignment 1st-Order Backstepping HOCBF (includes ZOH backstepping safety buffer):
        //    sAtt = b3 . ug - cos(0.68 * maxMisalignRad) + kAtt * dEff^2,   hAtt = sAtt + cOmega * d/dt(b3 . ug)
        const ug = g.up;
        const b1u = R[0] * ug[0] + R[3] * ug[1] + R[6] * ug[2];
        const b2u = R[1] * ug[0] + R[4] * ug[1] + R[7] * ug[2];
        const cAlign = b3x * ug[0] + b3y * ug[1] + b3z * ug[2];
        const sAttPhys = cAlign - Math.cos(g.maxMisalignRad);
        const kAtt = 0.26;
        const sAtt = cAlign - Math.cos(g.maxMisalignRad * 0.68) + kAtt * dEff * dEff;
        const wx = x[9];
        const wy = x[10];
        const cAlignRate = b1u * wy - b2u * wx;
        const cOmega = 0.06;
        const hAtt = sAtt + cOmega * cAlignRate;
        if (hAtt < minBarrier) {
          minBarrier = hAtt;
          activeLabel = `#${g.id} 矩形窄门姿态对齐`;
        }
        if (Math.abs(dPara) <= 0.1 && sAttPhys < minPhysMargin) {
          minPhysMargin = sAttPhys;
        }

        // Exact 12D analytical gradients of hAtt
        const crA = Math.cos(x[6]);
        const srA = Math.sin(x[6]);
        const cpA = Math.cos(x[7]);
        const spA = Math.sin(x[7]);
        const cyA = Math.cos(x[8]);
        const syA = Math.sin(x[8]);

        const db1uDP = -cyA * spA * ug[0] - syA * spA * ug[1] - cpA * ug[2];
        const db2uDP = cyA * cpA * srA * ug[0] + syA * cpA * srA * ug[1] - spA * srA * ug[2];
        const db3uDP = cyA * cpA * crA * ug[0] + syA * cpA * crA * ug[1] - spA * crA * ug[2];

        const db1uDY = -R[3] * ug[0] + R[0] * ug[1];
        const db2uDY = -R[4] * ug[0] + R[1] * ug[1];
        const db3uDY = -R[5] * ug[0] + R[2] * ug[1];

        const gradAtt = new Float64Array(STATE_DIM);
        gradAtt[0] = 2 * kAtt * dEff * g.normal[0];
        gradAtt[1] = 2 * kAtt * dEff * g.normal[1];
        gradAtt[2] = 2 * kAtt * dEff * g.normal[2];
        gradAtt[6] = -b2u - cOmega * cAlign * wx;
        gradAtt[7] = db3uDP + cOmega * (db1uDP * wy - db2uDP * wx);
        gradAtt[8] = db3uDY + cOmega * (db1uDY * wy - db2uDY * wx);
        gradAtt[9] = -cOmega * b2u;
        gradAtt[10] = cOmega * b1u;

        let lfhAtt = 0;
        for (let i = 0; i < STATE_DIM; i++) lfhAtt += gradAtt[i] * drift[i];
        const ahAtt = -(lfhAtt + cand.gamma * 1.45 * hAtt) / this.hScale;
        const bhAtt = new Float64Array(INPUT_DIM);
        for (let m = 0; m < INPUT_DIM; m++) {
          let lgh = 0;
          const col = inputCols[m];
          for (let i = 0; i < STATE_DIM; i++) lgh += gradAtt[i] * col[i];
          bhAtt[m] = -lgh / this.hScale;
        }
        aRows.push(ahAtt);
        bRows.push(bhAtt);

        // Linear bilateral funnel CBFs with gentle funnel slope so opposite walls NEVER pinch
        const addLinearWallCbf = (
          label: string,
          sMargin: number,
          nInX: number,
          nInY: number,
          nInZ: number,
          gradPx: number,
          gradPy: number,
          gradPz: number,
          c1Val: number,
          c2Val: number,
          gammaScaleLocal: number
        ) => {
          if (sMargin < minPhysMargin) minPhysMargin = sMargin;
          const vIn = nInX * x[3] + nInY * x[4] + nInZ * x[5];
          const c3Val = c2Val * 0.16;
          const tiltIn = c2Val > 0 ? gLearn * (nInX * b3x + nInY * b3y + nInZ * (b3z - 1.0)) : 0;
          const tiltRateIn = c3Val > 0 ? gLearn * (nInX * b3dotX + nInY * b3dotY + nInZ * b3dotZ) : 0;
          const hWall = sMargin + c1Val * vIn + c2Val * tiltIn + c3Val * tiltRateIn;
          if (hWall < minBarrier) {
            minBarrier = hWall;
            activeLabel = label;
          }
          const gradX = new Float64Array(STATE_DIM);
          gradX[0] = gradPx;
          gradX[1] = gradPy;
          gradX[2] = gradPz;
          gradX[3] = c1Val * nInX;
          gradX[4] = c1Val * nInY;
          gradX[5] = c1Val * nInZ;
          if (c2Val > 0) {
            const dB3dRoll = -(nInX * R[1] + nInY * R[4] + nInZ * R[7]);
            const dB3dPitch = nInX * R[0] + nInY * R[3] + nInZ * R[6];
            gradX[6] = c2Val * gLearn * dB3dRoll;
            gradX[7] = c2Val * gLearn * dB3dPitch;
            gradX[9] = c3Val * gLearn * dB3dRoll;
            gradX[10] = c3Val * gLearn * dB3dPitch;
          }
          let lfh = 0;
          for (let i = 0; i < STATE_DIM; i++) lfh += gradX[i] * drift[i];
          const ah = -(lfh + cand.gamma * gammaScaleLocal * hWall) / this.hScale;
          const bh = new Float64Array(INPUT_DIM);
          for (let m = 0; m < INPUT_DIM; m++) {
            let lgh = 0;
            const col = inputCols[m];
            for (let i = 0; i < STATE_DIM; i++) lgh += gradX[i] * col[i];
            bh[m] = -lgh / this.hScale;
          }
          aRows.push(ah);
          bRows.push(bh);
        };

        // B. Narrow-Slot Upper & Lower Spatial CBFs inside core crossing throat (dPara in [-0.58, 0.19])
        if (dPara >= -0.58 && dPara <= 0.19) {
          const dEffU = Math.min(0, dPara + 0.14);
          const kFunnelU = 0.11;
          const uAllow = g.safeHalfHeight + kFunnelU * dEffU * dEffU;
          const uSlope = 2 * kFunnelU * dEffU;
          addLinearWallCbf(
            `#${g.id} 矩形窄门上限位`,
            uAllow - qU,
            -ug[0],
            -ug[1],
            -ug[2],
            uSlope * g.normal[0] - ug[0],
            uSlope * g.normal[1] - ug[1],
            uSlope * g.normal[2] - ug[2],
            0.24,
            0.0,
            1.3
          );
          addLinearWallCbf(
            `#${g.id} 矩形窄门下限位`,
            uAllow + qU,
            ug[0],
            ug[1],
            ug[2],
            uSlope * g.normal[0] + ug[0],
            uSlope * g.normal[1] + ug[1],
            uSlope * g.normal[2] + ug[2],
            0.24,
            0.0,
            1.3
          );
        }

        // C. Emergency Lateral Guard along g.right (gentle c1=0.15 prevents collective-thrust clash with h_U)
        if (dPara >= -1.15 && dPara <= 0.19 && Math.abs(qR) > g.safeHalfWidth - 0.18) {
          const rg = g.right;
          const signR = qR >= 0 ? 1 : -1;
          addLinearWallCbf(
            `#${g.id} 矩形窄门侧壁护栏`,
            g.safeHalfWidth - signR * qR,
            -signR * rg[0],
            -signR * rg[1],
            -signR * rg[2],
            -signR * rg[0],
            -signR * rg[1],
            -signR * rg[2],
            0.15,
            0.0,
            1.2
          );
        }

        // D. Exact 4-rotor physical clearance metric inside gate crossing slab
        if (Math.abs(dPara) <= 0.1) {
          const droneExtU = 0.249 * Math.sqrt(Math.max(0, 1 - cAlign * cAlign)) + 0.058 * Math.abs(cAlign);
          const physClearU = g.halfHeight - Math.abs(qU) - droneExtU;
          const physClearR = g.halfWidth - Math.abs(qR) - 0.249;
          minPhysMargin = Math.min(minPhysMargin, physClearU, physClearR);
        }
        continue;
      }

      if (dPara < -1.25 || dPara > 0.15) continue;

      const rx = dx - dPara * g.normal[0];
      const ry = dy - dPara * g.normal[1];
      const rz = dz - dPara * g.normal[2];
      const dPerp = Math.hypot(rx, ry, rz);
      if (dPerp > g.radius + 1.25) continue;

      // Funnel radius: tight at gate plane (safeRadius), flares smoothly along curved approach
      const kFunnel = 1.25;
      const rAllow = g.safeRadius + kFunnel * dPara * dPara;
      const sGate = rAllow - dPerp;

      // Radial inward normal toward gate centerline
      const invPerp = dPerp > 1e-4 ? 1 / dPerp : 0;
      const nInX = -rx * invPerp;
      const nInY = -ry * invPerp;
      const nInZ = -rz * invPerp;

      // Spatial gradient of sGate = rAllow(dPara) - dPerp:
      // grad(sGate) = 2 * kFunnel * dPara * n_gate - (r_vec / dPerp)
      const gradPx = 2 * kFunnel * dPara * g.normal[0] + nInX;
      const gradPy = 2 * kFunnel * dPara * g.normal[1] + nInY;
      const gradPz = 2 * kFunnel * dPara * g.normal[2] + nInZ;

      addSpatialCbf(`#${g.id} 竞速门通道漏斗`, sGate, nInX, nInY, nInZ, gradPx, gradPy, gradPz, 1.0, 1.0, 1.0, 0.0);
    }

    // 3. Obstacle Pylon CBFs (cylinder in XY up to pylon height)
    if (enableObstacles) {
      for (const obs of track.obstacles) {
        if (x[2] > obs.height + 0.5) continue;
        const dx = x[0] - obs.position[0];
        const dy = x[1] - obs.position[1];
        const dist = Math.hypot(dx, dy);
        if (dist > obs.safeRadius + 2.2) continue;

        const sObs = dist - obs.safeRadius;
        const invDist = dist > 1e-4 ? 1 / dist : 1;
        const nInX = dx * invDist;
        const nInY = dy * invDist;
        addSpatialCbf(`#${obs.id} 障碍立柱安全屏障`, sObs, nInX, nInY, 0, nInX, nInY, 0, 0.48, 0.38, 1.2, 0.21);
      }
    }

    // 4. Attitude envelope CBFs (|roll|, |pitch| <= 1.18 rad, ~67.6 deg knife-edge envelope)
    const maxAtt = 1.18;
    const addAttCbf = (label: string, angle: number, angleIdx: 6 | 7, rateIdx: 9 | 10, sign: 1 | -1) => {
      const sAng = maxAtt - sign * angle;
      if (sAng < minPhysMargin) minPhysMargin = sAng;
      const rateOut = sign * x[rateIdx];
      const ratePos = Math.max(rateOut, 0);
      const hVal = sAng - 0.055 * ratePos * ratePos;
      if (hVal < minBarrier) {
        minBarrier = hVal;
        activeLabel = label;
      }
      const gradX = new Float64Array(STATE_DIM);
      gradX[angleIdx] = -sign;
      if (rateOut > 0) gradX[rateIdx] = -2 * 0.055 * ratePos * sign;
      let lfh = 0;
      for (let i = 0; i < STATE_DIM; i++) lfh += gradX[i] * drift[i];
      const ah = -(lfh + cand.gamma * hVal) / this.hScale;
      const bh = new Float64Array(INPUT_DIM);
      for (let m = 0; m < INPUT_DIM; m++) {
        let lgh = 0;
        const col = inputCols[m];
        for (let i = 0; i < STATE_DIM; i++) lgh += gradX[i] * col[i];
        bh[m] = -lgh / this.hScale;
      }
      aRows.push(ah);
      bRows.push(bh);
    };

    addAttCbf("滚转角安全域", x[6], 6, 9, 1);
    addAttCbf("滚转角安全域", x[6], 6, 9, -1);
    addAttCbf("俯仰角安全域", x[7], 7, 10, 1);
    addAttCbf("俯仰角安全域", x[7], 7, 10, -1);

    return {
      a: new Float64Array(aRows),
      b: bRows,
      uRef,
      vClf,
      minBarrier,
      minPhysMargin,
      activeLabel,
    };
  }

  public computeControl(
    x: Float64Array,
    ref: ReferenceSample,
    track: TrackSpec,
    nextGateIdx: number,
    settings: ControllerSettings
  ): PolicyEvaluation {
    const t0 = performance.now();

    const baseCand = settings.mode === "independent_cbf" ? this.indParams : this.baseParams;
    const cand: CandidateParams = {
      clfRate: baseCand.clfRate * settings.lambdaScale,
      gamma: baseCand.gamma * settings.gammaScale,
      kVel: baseCand.kVel,
      kTilt: baseCand.kTilt,
    };

    if (settings.mode === "super_mimic" && this.superMimicActor) {
      const smOut = this.superMimicActor.computeThrusts(x, ref, track, nextGateIdx, settings);
      const { a, b, vClf, minBarrier, minPhysMargin, activeLabel } = this.assembleConstraints(
        x,
        ref,
        track,
        nextGateIdx,
        settings.enableObstacles,
        cand,
        true
      );
      const trimSm = this.superMimicActor.worldModel.trimThrust;
      const loSm = (this.fMinBase - trimSm) * settings.thrustLimitScale;
      const hiSm = (this.fMaxBase - trimSm) * settings.thrustLimitScale;
      const compatMargin = solveMinimaxBox(a, b, new Float64Array(INPUT_DIM).fill(loSm), new Float64Array(INPUT_DIM).fill(hiSm), 20).value;
      return {
        thrusts: smOut.thrusts,
        uRefThrusts: smOut.uNomThrusts,
        vClf,
        minBarrier,
        minPhysicalMargin: minPhysMargin,
        compatibilityMargin: compatMargin,
        qpChanged: false,
        qpFallbackTier: 0,
        cbfOk: minPhysMargin >= 0,
        qpTimeMs: smOut.computeMs,
        activeBarrierLabel: activeLabel,
      };
    }

    if (settings.mode === "super_mimic_cbf" && this.superMimicActor) {
      const smOut = this.superMimicActor.computeThrusts(x, ref, track, nextGateIdx, settings);
      const { a, b, vClf, minBarrier, minPhysMargin, activeLabel } = this.assembleConstraints(
        x,
        ref,
        track,
        nextGateIdx,
        settings.enableObstacles,
        cand,
        false
      );
      const trim = this.generator.trimThrust;
      const loBase = (this.fMinBase - trim) * settings.thrustLimitScale;
      const hiBase = (this.fMaxBase - trim) * settings.thrustLimitScale;
      const lo = new Float64Array(INPUT_DIM).fill(loBase);
      const hi = new Float64Array(INPUT_DIM).fill(hiBase);

      const uSmDev = new Float64Array([
        smOut.thrusts[0] - trim,
        smOut.thrusts[1] - trim,
        smOut.thrusts[2] - trim,
        smOut.thrusts[3] - trim,
      ]);
      const cbfA = a.slice(1);
      const cbfB = b.slice(1);
      const qp = solveBoundedCbfFilterQP(uSmDev, cbfA, cbfB, lo, hi);
      const compatMargin = solveMinimaxBox(cbfA, cbfB, lo, hi, 24).value;

      const thrusts: [number, number, number, number] = [
        trim + qp.u[0],
        trim + qp.u[1],
        trim + qp.u[2],
        trim + qp.u[3],
      ];

      return {
        thrusts,
        uRefThrusts: smOut.thrusts,
        vClf,
        minBarrier,
        minPhysicalMargin: minPhysMargin,
        compatibilityMargin: compatMargin,
        qpChanged: qp.changed,
        qpFallbackTier: qp.fallbackTier,
        cbfOk: qp.cbfOk,
        qpTimeMs: performance.now() - t0,
        activeBarrierLabel: activeLabel,
      };
    }

    const cbfOnlyMode = settings.mode === "clf_only";
    const { a, b, uRef, vClf, minBarrier, minPhysMargin, activeLabel } = this.assembleConstraints(
      x,
      ref,
      track,
      nextGateIdx,
      settings.enableObstacles,
      cand,
      !cbfOnlyMode
    );

    const trim = this.generator.trimThrust;
    const loBase = (this.fMinBase - trim) * settings.thrustLimitScale;
    const hiBase = (this.fMaxBase - trim) * settings.thrustLimitScale;
    const lo = new Float64Array(INPUT_DIM).fill(loBase);
    const hi = new Float64Array(INPUT_DIM).fill(hiBase);

    const qp = solveBoundedClfCbfQP(uRef, a, b, lo, hi, cbfOnlyMode);

    // Compute Theorem 2 compatibility margin M(t,x) on active constraints
    let compatMargin = 0;
    if (cbfOnlyMode) {
      compatMargin = solveMinimaxBox([a[0]], [b[0]], lo, hi, 24).value;
    } else {
      compatMargin = solveMinimaxBox(a, b, lo, hi, 24).value;
    }

    const thrusts: [number, number, number, number] = [
      trim + qp.u[0],
      trim + qp.u[1],
      trim + qp.u[2],
      trim + qp.u[3],
    ];
    const uRefThrusts: [number, number, number, number] = [
      clamp(trim + uRef[0], trim + loBase, trim + hiBase),
      clamp(trim + uRef[1], trim + loBase, trim + hiBase),
      clamp(trim + uRef[2], trim + loBase, trim + hiBase),
      clamp(trim + uRef[3], trim + loBase, trim + hiBase),
    ];

    return {
      thrusts,
      uRefThrusts,
      vClf,
      minBarrier,
      minPhysicalMargin: minPhysMargin,
      compatibilityMargin: compatMargin,
      qpChanged: qp.changed,
      qpFallbackTier: qp.fallbackTier,
      cbfOk: qp.cbfOk,
      qpTimeMs: performance.now() - t0,
      activeBarrierLabel: activeLabel,
    };
  }
}
