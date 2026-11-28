/**
 * SuperMimic-Quad baseline adapted for the unknown 12-state, 4-thrust 6-DOF racing quadrotor.
 * Follows Liao et al. (CoRL 2026, arXiv:2610.28480v3):
 *  1) Fits a trim-anchored differentiable neural residual world model via 2nd-order midpoint
 *     integration over multi-step black-box trajectory windows (zero plant derivative access).
 *  2) Extracts nominal CARE feedback from the world model's hover linearization and trains a
 *     tanh-bounded residual policy offline via short-horizon imagined BPTT with analytic
 *     tracking rewards and soft survival continuation weights.
 *  3) Executes online in microseconds via direct neural forward inference (no online barrier QP).
 */

import { attitudeMatrix, clamp, eye, matMul, matTranspose, solveCARE, solveLinearMulti, solveSPDMulti, wrapAngle, zeros } from "../math/linalg";
import type { BlackBoxDataset } from "../sim/plant";
import type { ControllerSettings, ReferenceSample, TrackSpec } from "../sim/types";
import { HOVER_Z_ANCHOR, INPUT_DIM, STATE_DIM, worldToLocalState } from "./lift";

const WORLD_STEPS = 4;
const IMAGINE_STEPS = 8;
const WORLD_HIDDEN = 32;
const ACTOR_IN_DIM = 20;
const ACTOR_HIDDEN = 32;
const DISCOUNT = 0.98;

const STATE_SCALE = new Float64Array([2.2, 2.2, 1.5, 4.2, 4.2, 2.6, 0.78, 0.65, 1.2, 3.8, 3.8, 2.6]);
const INV_SCALE = new Float64Array(STATE_DIM);
for (let i = 0; i < STATE_DIM; i++) INV_SCALE[i] = 1 / STATE_SCALE[i];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function silu(x: number): number {
  return x / (1 + Math.exp(-clamp(x, -25, 25)));
}

function dSilu(x: number): number {
  const s = 1 / (1 + Math.exp(-clamp(x, -25, 25)));
  return s * (1 + x * (1 - s));
}

interface WorldSample {
  x0: Float64Array; // [WORLD_STEPS+1][STATE_DIM] normalized local coords around xk0
  u: Float64Array; // [WORLD_STEPS][INPUT_DIM] normalized thrust deviations
}

interface AdamBuffer {
  m: Float64Array;
  v: Float64Array;
}

function createAdamBuffer(len: number): AdamBuffer {
  return { m: new Float64Array(len), v: new Float64Array(len) };
}

function adamStep(
  param: Float64Array,
  grad: Float64Array,
  buf: AdamBuffer,
  lr: number,
  step: number,
  gradScale: number,
  weightDecay = 1e-6
) {
  const b1 = 0.9;
  const b2 = 0.999;
  const inv1 = 1 / (1 - b1 ** step);
  const inv2 = 1 / (1 - b2 ** step);
  for (let i = 0; i < param.length; i++) {
    const g = grad[i] * gradScale + weightDecay * param[i];
    buf.m[i] = b1 * buf.m[i] + (1 - b1) * g;
    buf.v[i] = b2 * buf.v[i] + (1 - b2) * g * g;
    const mHat = buf.m[i] * inv1;
    const vHat = buf.v[i] * inv2;
    param[i] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
    grad[i] = 0;
  }
}

export interface SuperMimicWorldModel {
  trimThrust: number;
  uCap: number;
  dt: number;
  valRmse: number;
  fitMs: number;
  /** Physical hover matrices (unscaled state/input) extracted from W_lin */
  A_lin: Float64Array[]; // 12 x 12
  B_lin: Float64Array[]; // 12 x 4
  /** Flat trainable world model parameters */
  Wlin: Float64Array; // 12 * 16
  W1: Float64Array; // WORLD_HIDDEN * 16
  b1: Float64Array; // WORLD_HIDDEN
  W2: Float64Array; // 12 * WORLD_HIDDEN
  b2: Float64Array; // 12
}

interface RateCache {
  feat: Float64Array;
  hPre: Float64Array;
  h: Float64Array;
  mlpOut: Float64Array;
  gate: number;
  featSq: number;
}

function evalRate(
  wm: SuperMimicWorldModel,
  xNorm: Float64Array,
  uNorm: Float64Array,
  outRate: Float64Array,
  cache?: RateCache
) {
  const feat = cache ? cache.feat : new Float64Array(16);
  for (let i = 0; i < STATE_DIM; i++) feat[i] = xNorm[i];
  for (let m = 0; m < INPUT_DIM; m++) feat[STATE_DIM + m] = uNorm[m];

  let featSq = 0;
  for (let j = 0; j < 16; j++) featSq += feat[j] * feat[j];
  const gate = featSq / (1 + featSq);

  const h = cache ? cache.h : new Float64Array(WORLD_HIDDEN);
  const hPre = cache ? cache.hPre : new Float64Array(WORLD_HIDDEN);
  for (let i = 0; i < WORLD_HIDDEN; i++) {
    let s = wm.b1[i];
    const rowOff = i * 16;
    for (let j = 0; j < 16; j++) s += wm.W1[rowOff + j] * feat[j];
    hPre[i] = s;
    h[i] = silu(s);
  }

  const mlpOut = cache ? cache.mlpOut : new Float64Array(STATE_DIM);
  for (let r = 0; r < STATE_DIM; r++) {
    const linOff = r * 16;
    let lin = 0;
    for (let j = 0; j < 16; j++) lin += wm.Wlin[linOff + j] * feat[j];

    const w2Off = r * WORLD_HIDDEN;
    let res = wm.b2[r];
    for (let i = 0; i < WORLD_HIDDEN; i++) res += wm.W2[w2Off + i] * h[i];
    mlpOut[r] = res;
    outRate[r] = lin + gate * res;
  }

  if (cache) {
    cache.gate = gate;
    cache.featSq = featSq;
  }
}

function backpropRate(
  wm: SuperMimicWorldModel,
  cache: RateCache,
  dOutRate: Float64Array,
  dXNormOut: Float64Array,
  dUNormOut: Float64Array,
  gWlin?: Float64Array,
  gW1?: Float64Array,
  gb1?: Float64Array,
  gW2?: Float64Array,
  gb2?: Float64Array
) {
  const gate = cache.gate;
  const feat = cache.feat;
  const dGateCoeff = (2 * 1) / ((1 + cache.featSq) * (1 + cache.featSq));
  let dGate = 0;

  const dH = new Float64Array(WORLD_HIDDEN);
  const dFeat = new Float64Array(16);

  for (let r = 0; r < STATE_DIM; r++) {
    const dr = dOutRate[r];
    const linOff = r * 16;
    for (let j = 0; j < 16; j++) {
      dFeat[j] += wm.Wlin[linOff + j] * dr;
      if (gWlin) gWlin[linOff + j] += dr * feat[j];
    }

    const dMlp = gate * dr;
    dGate += cache.mlpOut[r] * dr;
    if (gb2) gb2[r] += dMlp;
    const w2Off = r * WORLD_HIDDEN;
    for (let i = 0; i < WORLD_HIDDEN; i++) {
      dH[i] += wm.W2[w2Off + i] * dMlp;
      if (gW2) gW2[w2Off + i] += dMlp * cache.h[i];
    }
  }

  const dFeatFromGate = dGate * dGateCoeff;
  for (let j = 0; j < 16; j++) {
    dFeat[j] += dFeatFromGate * feat[j];
  }

  for (let i = 0; i < WORLD_HIDDEN; i++) {
    const dhPre = dH[i] * dSilu(cache.hPre[i]);
    if (gb1) gb1[i] += dhPre;
    const rowOff = i * 16;
    for (let j = 0; j < 16; j++) {
      dFeat[j] += wm.W1[rowOff + j] * dhPre;
      if (gW1) gW1[rowOff + j] += dhPre * feat[j];
    }
  }

  for (let i = 0; i < STATE_DIM; i++) dXNormOut[i] += dFeat[i];
  for (let m = 0; m < INPUT_DIM; m++) dUNormOut[m] += dFeat[STATE_DIM + m];
}

function buildMultiStepSamples(
  trajectories: Float64Array[][],
  thrusts: Float64Array[][],
  trimThrust: number,
  uCap: number
): WorldSample[] {
  const samples: WorldSample[] = [];
  for (let tr = 0; tr < trajectories.length; tr++) {
    const seqX = trajectories[tr];
    const seqU = thrusts[tr];
    for (let k = 0; k + WORLD_STEPS <= seqU.length; k += 2) {
      const xAnchor = seqX[k];
      const ax = xAnchor[0];
      const ay = xAnchor[1];
      const ayaw = xAnchor[8];

      const x0 = new Float64Array((WORLD_STEPS + 1) * STATE_DIM);
      for (let s = 0; s <= WORLD_STEPS; s++) {
        const xi = worldToLocalState(seqX[k + s], ax, ay, HOVER_Z_ANCHOR, ayaw);
        for (let d = 0; d < STATE_DIM; d++) {
          x0[s * STATE_DIM + d] = xi[d] * INV_SCALE[d];
        }
      }

      const u = new Float64Array(WORLD_STEPS * INPUT_DIM);
      for (let s = 0; s < WORLD_STEPS; s++) {
        const uk = seqU[k + s];
        for (let m = 0; m < INPUT_DIM; m++) {
          u[s * INPUT_DIM + m] = (uk[m] - trimThrust) / uCap;
        }
      }
      samples.push({ x0, u });
    }
  }
  return samples;
}

/**
 * Fit differentiable trim-anchored neural world model from black-box dataset (Liao et al., 2026).
 */
export function fitSuperMimicWorldModel(
  dataset: BlackBoxDataset,
  fMin: number,
  fMax: number
): SuperMimicWorldModel {
  const tStart = performance.now();
  const rng = mulberry32(20261128);
  const trimThrust = dataset.trimThrust;
  const uCap = Math.max(Math.min(fMax - trimThrust, trimThrust - fMin), 1.0);
  const dt = dataset.dt;

  const totalTraj = dataset.trajectories.length;
  const nonAnchorCount = totalTraj - 1;
  const splitIdx = Math.floor(nonAnchorCount * 0.82);

  const trainTraj = [...dataset.trajectories.slice(0, splitIdx), dataset.trajectories[totalTraj - 1]];
  const trainU = [...dataset.thrusts.slice(0, splitIdx), dataset.thrusts[totalTraj - 1]];
  const valTraj = dataset.trajectories.slice(splitIdx, nonAnchorCount);
  const valU = dataset.thrusts.slice(splitIdx, nonAnchorCount);

  const trainSamples = buildMultiStepSamples(trainTraj, trainU, trimThrust, uCap);
  const valSamples = buildMultiStepSamples(valTraj, valU, trimThrust, uCap);

  // 1. Hover-weighted linear ridge initialization (exclude translational pos x,y & yaw from forcing dynamics)
  const activeCols = [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15];
  const pAct = activeCols.length;
  const gram = zeros(pAct, pAct);
  const rhs = zeros(pAct, STATE_DIM);

  for (const smp of trainSamples) {
    for (let s = 0; s < WORLD_STEPS; s++) {
      const off0 = s * STATE_DIM;
      const off1 = (s + 1) * STATE_DIM;
      const feat = new Float64Array(16);
      let sq = 0;
      for (let i = 0; i < STATE_DIM; i++) {
        const mid = 0.5 * (smp.x0[off0 + i] + smp.x0[off1 + i]);
        feat[i] = mid;
        if (i !== 0 && i !== 1 && i !== 8) sq += mid * mid;
      }
      for (let m = 0; m < INPUT_DIM; m++) feat[STATE_DIM + m] = smp.u[s * INPUT_DIM + m];
      const w = Math.exp(-0.45 * sq);

      for (let a = 0; a < pAct; a++) {
        const fa = feat[activeCols[a]] * w;
        for (let r = 0; r < STATE_DIM; r++) {
          const dy = (smp.x0[off1 + r] - smp.x0[off0 + r]) / dt;
          rhs[a][r] += fa * dy;
        }
        const ga = gram[a];
        for (let b = a; b < pAct; b++) {
          ga[b] += fa * feat[activeCols[b]];
        }
      }
    }
  }
  for (let a = 0; a < pAct; a++) {
    gram[a][a] += 1e-4;
    for (let b = 0; b < a; b++) gram[a][b] = gram[b][a];
  }
  const Wsub = solveSPDMulti(gram, rhs); // pAct x 12

  const Wlin = new Float64Array(STATE_DIM * 16);
  for (let r = 0; r < STATE_DIM; r++) {
    for (let a = 0; a < pAct; a++) {
      Wlin[r * 16 + activeCols[a]] = Wsub[a][r];
    }
  }

  // Initialize residual SiLU MLP with tiny symmetry-breaking weights (trim-anchored)
  const W1 = new Float64Array(WORLD_HIDDEN * 16);
  const b1 = new Float64Array(WORLD_HIDDEN);
  const W2 = new Float64Array(STATE_DIM * WORLD_HIDDEN);
  const b2 = new Float64Array(STATE_DIM);
  const std1 = Math.sqrt(2 / 16) * 0.45;
  for (let i = 0; i < W1.length; i++) W1[i] = (rng() * 2 - 1) * std1;
  for (let i = 0; i < W2.length; i++) W2[i] = (rng() * 2 - 1) * 0.004;

  const wm: SuperMimicWorldModel = {
    trimThrust,
    uCap,
    dt,
    valRmse: 0,
    fitMs: 0,
    A_lin: zeros(STATE_DIM, STATE_DIM),
    B_lin: zeros(STATE_DIM, INPUT_DIM),
    Wlin,
    W1,
    b1,
    W2,
    b2,
  };

  const evalValidationRmse = (): number => {
    let sqSum = 0;
    let cnt = 0;
    const xCur = new Float64Array(STATE_DIM);
    const uCur = new Float64Array(INPUT_DIM);
    const k1 = new Float64Array(STATE_DIM);
    const mid = new Float64Array(STATE_DIM);
    const k2 = new Float64Array(STATE_DIM);

    for (const smp of valSamples) {
      for (let d = 0; d < STATE_DIM; d++) xCur[d] = smp.x0[d];
      for (let s = 0; s < WORLD_STEPS; s++) {
        for (let m = 0; m < INPUT_DIM; m++) uCur[m] = smp.u[s * INPUT_DIM + m];
        evalRate(wm, xCur, uCur, k1);
        for (let d = 0; d < STATE_DIM; d++) mid[d] = xCur[d] + 0.5 * dt * k1[d];
        evalRate(wm, mid, uCur, k2);
        for (let d = 0; d < STATE_DIM; d++) {
          xCur[d] += dt * k2[d];
          const err = xCur[d] - smp.x0[(s + 1) * STATE_DIM + d];
          sqSum += err * err;
          cnt++;
        }
      }
    }
    return Math.sqrt(sqSum / Math.max(cnt, 1));
  };

  // 2. Differentiable multi-step midpoint optimization via analytical BPTT
  const gWlin = new Float64Array(Wlin.length);
  const gW1 = new Float64Array(W1.length);
  const gb1 = new Float64Array(b1.length);
  const gW2 = new Float64Array(W2.length);
  const gb2 = new Float64Array(b2.length);

  const aWlin = createAdamBuffer(Wlin.length);
  const aW1 = createAdamBuffer(W1.length);
  const ab1 = createAdamBuffer(b1.length);
  const aW2 = createAdamBuffer(W2.length);
  const ab2 = createAdamBuffer(b2.length);

  let bestVal = evalValidationRmse();
  let bestSnap = {
    Wlin: new Float64Array(Wlin),
    W1: new Float64Array(W1),
    b1: new Float64Array(b1),
    W2: new Float64Array(W2),
    b2: new Float64Array(b2),
  };

  const batch = 32;
  const maxSteps = 120;
  const c1s: RateCache[] = Array.from({ length: WORLD_STEPS }, () => ({
    feat: new Float64Array(16),
    hPre: new Float64Array(WORLD_HIDDEN),
    h: new Float64Array(WORLD_HIDDEN),
    mlpOut: new Float64Array(STATE_DIM),
    gate: 0,
    featSq: 0,
  }));
  const c2s: RateCache[] = Array.from({ length: WORLD_STEPS }, () => ({
    feat: new Float64Array(16),
    hPre: new Float64Array(WORLD_HIDDEN),
    h: new Float64Array(WORLD_HIDDEN),
    mlpOut: new Float64Array(STATE_DIM),
    gate: 0,
    featSq: 0,
  }));
  const xHist = Array.from({ length: WORLD_STEPS + 1 }, () => new Float64Array(STATE_DIM));
  const k1Buf = new Float64Array(STATE_DIM);
  const midBuf = new Float64Array(STATE_DIM);
  const k2Buf = new Float64Array(STATE_DIM);
  const uStep = new Float64Array(INPUT_DIM);

  for (let step = 1; step <= maxSteps; step++) {
    for (let bi = 0; bi < batch; bi++) {
      const smp = trainSamples[Math.floor(rng() * trainSamples.length)];
      for (let d = 0; d < STATE_DIM; d++) xHist[0][d] = smp.x0[d];

      for (let s = 0; s < WORLD_STEPS; s++) {
        for (let m = 0; m < INPUT_DIM; m++) uStep[m] = smp.u[s * INPUT_DIM + m];
        evalRate(wm, xHist[s], uStep, k1Buf, c1s[s]);
        for (let d = 0; d < STATE_DIM; d++) midBuf[d] = xHist[s][d] + 0.5 * dt * k1Buf[d];
        evalRate(wm, midBuf, uStep, k2Buf, c2s[s]);
        for (let d = 0; d < STATE_DIM; d++) {
          xHist[s + 1][d] = clamp(xHist[s][d] + dt * k2Buf[d], -8, 8);
        }
      }

      const dXNext = new Float64Array(STATE_DIM);
      const dMid = new Float64Array(STATE_DIM);
      const dK2 = new Float64Array(STATE_DIM);
      const dK1 = new Float64Array(STATE_DIM);
      const dU = new Float64Array(INPUT_DIM);

      for (let s = WORLD_STEPS - 1; s >= 0; s--) {
        for (let d = 0; d < STATE_DIM; d++) {
          const err = xHist[s + 1][d] - smp.x0[(s + 1) * STATE_DIM + d];
          dXNext[d] += (2 * err) / (WORLD_STEPS * STATE_DIM);
          dK2[d] = dt * dXNext[d];
        }
        dMid.fill(0);
        backpropRate(wm, c2s[s], dK2, dMid, dU, gWlin, gW1, gb1, gW2, gb2);

        for (let d = 0; d < STATE_DIM; d++) {
          dK1[d] = 0.5 * dt * dMid[d];
          dXNext[d] += dMid[d];
        }
        backpropRate(wm, c1s[s], dK1, dXNext, dU, gWlin, gW1, gb1, gW2, gb2);
      }
    }

    // Zero translational/yaw linear columns for shift/heading invariance
    for (let r = 0; r < STATE_DIM; r++) {
      gWlin[r * 16 + 0] = 0;
      gWlin[r * 16 + 1] = 0;
      gWlin[r * 16 + 8] = 0;
    }

    const invB = 1 / batch;
    let gNormSq = 0;
    for (let i = 0; i < gWlin.length; i++) gNormSq += (gWlin[i] * invB) ** 2;
    for (let i = 0; i < gW1.length; i++) gNormSq += (gW1[i] * invB) ** 2;
    for (let i = 0; i < gb1.length; i++) gNormSq += (gb1[i] * invB) ** 2;
    for (let i = 0; i < gW2.length; i++) gNormSq += (gW2[i] * invB) ** 2;
    for (let i = 0; i < gb2.length; i++) gNormSq += (gb2[i] * invB) ** 2;
    const gNorm = Math.sqrt(gNormSq);
    const clip = gNorm > 4.0 ? invB * (4.0 / gNorm) : invB;

    adamStep(Wlin, gWlin, aWlin, 1.5e-3, step, clip, 1e-6);
    adamStep(W1, gW1, aW1, 2.2e-3, step, clip, 1e-6);
    adamStep(b1, gb1, ab1, 2.2e-3, step, clip, 0);
    adamStep(W2, gW2, aW2, 2.2e-3, step, clip, 1e-6);
    adamStep(b2, gb2, ab2, 2.2e-3, step, clip, 0);

    if (step % 30 === 0 || step === maxSteps) {
      const vr = evalValidationRmse();
      if (vr < bestVal) {
        bestVal = vr;
        bestSnap = {
          Wlin: new Float64Array(Wlin),
          W1: new Float64Array(W1),
          b1: new Float64Array(b1),
          W2: new Float64Array(W2),
          b2: new Float64Array(b2),
        };
      }
    }
  }

  wm.Wlin.set(bestSnap.Wlin);
  wm.W1.set(bestSnap.W1);
  wm.b1.set(bestSnap.b1);
  wm.W2.set(bestSnap.W2);
  wm.b2.set(bestSnap.b2);
  wm.valRmse = bestVal;

  // Convert unscaled hover linearization (d x_phys / dt = A_lin x_phys + B_lin du_phys)
  for (let r = 0; r < STATE_DIM; r++) {
    const sOut = STATE_SCALE[r];
    for (let c = 0; c < STATE_DIM; c++) {
      wm.A_lin[r][c] = wm.Wlin[r * 16 + c] * (sOut / STATE_SCALE[c]);
    }
    for (let m = 0; m < INPUT_DIM; m++) {
      wm.B_lin[r][m] = wm.Wlin[r * 16 + STATE_DIM + m] * (sOut / uCap);
    }
  }

  wm.fitMs = performance.now() - tStart;
  return wm;
}

export class SuperMimicRacingActor {
  public readonly worldModel: SuperMimicWorldModel;
  public readonly trainMs: number;
  public readonly fMinBase: number;
  public readonly fMaxBase: number;

  private readonly K: Float64Array[]; // 4 x 12 CARE gain on physical error
  private readonly BhoverPinV: Float64Array[]; // 4 x 12
  private readonly W1: Float64Array; // ACTOR_HIDDEN * ACTOR_IN_DIM
  private readonly b1: Float64Array; // ACTOR_HIDDEN
  private readonly W2: Float64Array; // INPUT_DIM * ACTOR_HIDDEN
  private readonly b2: Float64Array; // INPUT_DIM

  constructor(worldModel: SuperMimicWorldModel, fMin: number, fMax: number, track: TrackSpec) {
    const t0 = performance.now();
    this.worldModel = worldModel;
    this.fMinBase = fMin;
    this.fMaxBase = fMax;

    const A = worldModel.A_lin;
    const B = worldModel.B_lin;
    const BT = matTranspose(B);
    const BTB = matMul(BT, B);
    for (let i = 0; i < INPUT_DIM; i++) BTB[i][i] += 1e-7;
    this.BhoverPinV = solveLinearMulti(BTB, BT);

    const Q = zeros(STATE_DIM, STATE_DIM);
    const qDiag = [16.0, 16.0, 22.0, 5.5, 5.5, 7.5, 11.0, 11.0, 5.0, 1.4, 1.4, 1.0];
    for (let i = 0; i < STATE_DIM; i++) Q[i][i] = qDiag[i];
    const halfCap = Math.min(fMax - worldModel.trimThrust, worldModel.trimThrust - fMin);
    const R = eye(INPUT_DIM, 1.2 / (halfCap * halfCap));
    const Pcare = solveCARE(A, B, Q, R);
    this.K = matMul(solveLinearMulti(R, BT), Pcare);

    // Initialize gated Tanh residual actor weights (output zero -> pure nominal LQR+FF warm start)
    const rng = mulberry32(20261129 + track.gates.length * 17);
    this.W1 = new Float64Array(ACTOR_HIDDEN * ACTOR_IN_DIM);
    this.b1 = new Float64Array(ACTOR_HIDDEN);
    this.W2 = new Float64Array(INPUT_DIM * ACTOR_HIDDEN);
    this.b2 = new Float64Array(INPUT_DIM);
    const s1 = Math.sqrt(1 / ACTOR_IN_DIM) * 0.9;
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = (rng() * 2 - 1) * s1;

    this.trainOfflineBPTT(track, rng);
    this.trainMs = performance.now() - t0;
  }

  private evalWorldHoverRate(xPhys: Float64Array, uDev: Float64Array, outDot: Float64Array) {
    const xNorm = new Float64Array(STATE_DIM);
    for (let i = 0; i < STATE_DIM; i++) {
      xNorm[i] = i === 2 ? (xPhys[2] - HOVER_Z_ANCHOR) * INV_SCALE[2] : xPhys[i] * INV_SCALE[i];
    }
    xNorm[0] = 0;
    xNorm[1] = 0;
    xNorm[8] = 0;
    const uNorm = new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) uNorm[m] = uDev[m] / this.worldModel.uCap;
    const rNorm = new Float64Array(STATE_DIM);
    evalRate(this.worldModel, xNorm, uNorm, rNorm);
    for (let i = 0; i < STATE_DIM; i++) outDot[i] = rNorm[i] * STATE_SCALE[i];
  }

  private computeDesiredNominal(
    x: ArrayLike<number>,
    ref: ReferenceSample,
    track: TrackSpec,
    nextGateIdx: number,
    uCap: number
  ): {
    eLocal: Float64Array;
    uNomNorm: Float64Array;
    feat: Float64Array;
    rollDes: number;
    pitchDes: number;
  } {
    const gX = Math.max(Math.abs(this.worldModel.A_lin[3][7]), 5.0);
    const gY = Math.max(Math.abs(this.worldModel.A_lin[4][6]), 5.0);
    const gAvg = 0.5 * (gX + gY);
    const dLearn = clamp(-this.worldModel.A_lin[3][3], 0.0, 0.35);

    const cyRef = Math.cos(ref.yaw);
    const syRef = Math.sin(ref.yaw);
    const fxW = ref.acc[0] + dLearn * ref.vel[0];
    const fyW = ref.acc[1] + dLearn * ref.vel[1];
    const fzW = Math.max(gAvg + ref.acc[2], 2.5);
    const fxH = cyRef * fxW + syRef * fyW;
    const fyH = -syRef * fxW + cyRef * fyW;
    const fNorm = Math.hypot(fxH, fyH, fzW);

    const bxH = fxH / fNorm;
    const byH = fyH / fNorm;
    const bzH = fzW / fNorm;
    const rollCurve = clamp(Math.atan2(-byH, Math.hypot(bxH, bzH)), -0.95, 0.95);
    const pitchDes = clamp(Math.atan2(bxH, Math.max(bzH, 0.25)), -0.75, 0.75);

    // Check active/just-exited rectangular gate for cooperative roll reference (same task awareness)
    let gActive = track.gates[nextGateIdx];
    let gdx = x[0] - gActive.center[0];
    let gdy = x[1] - gActive.center[1];
    let gdz = x[2] - gActive.center[2];
    let dPara = gdx * gActive.normal[0] + gdy * gActive.normal[1] + gdz * gActive.normal[2];
    let qR = gdx * gActive.right[0] + gdy * gActive.right[1] + gdz * gActive.right[2];
    let qU = gdx * gActive.up[0] + gdy * gActive.up[1] + gdz * gActive.up[2];

    let rollDes = rollCurve;
    let dRollRateFeed = 0;
    for (const offset of [0, -1]) {
      const idx = (nextGateIdx + offset + track.gates.length) % track.gates.length;
      const gCand = track.gates[idx];
      if (gCand.shape !== "rect") continue;
      const cdx = x[0] - gCand.center[0];
      const cdy = x[1] - gCand.center[1];
      const cdz = x[2] - gCand.center[2];
      const cPara = cdx * gCand.normal[0] + cdy * gCand.normal[1] + cdz * gCand.normal[2];
      const cR = cdx * gCand.right[0] + cdy * gCand.right[1] + cdz * gCand.right[2];
      if (cPara >= -1.05 && cPara <= 0.34 && Math.abs(cR) < gCand.halfWidth + 1.4) {
        gActive = gCand;
        gdx = cdx;
        gdy = cdy;
        gdz = cdz;
        dPara = cPara;
        qR = cR;
        qU = cdx * gCand.up[0] + cdy * gCand.up[1] + cdz * gCand.up[2];
        let blend = 0;
        let dwDd = 0;
        if (cPara <= -0.22) {
          const u = (cPara + 1.05) / 0.83;
          blend = 0.65 * u * u * (3 - 2 * u);
          dwDd = (0.65 * 6 * u * (1 - u)) / 0.83;
        } else if (cPara <= 0.14) {
          blend = 0.65;
        } else {
          const u = (0.34 - cPara) / 0.2;
          blend = 0.65 * u * u * (3 - 2 * u);
          dwDd = -(0.65 * 6 * u * (1 - u)) / 0.2;
        }
        const deltaRoll = wrapAngle(gCand.rollAngle - rollCurve);
        rollDes = clamp(rollCurve + blend * deltaRoll, -0.95, 0.95);
        const vPara = ref.vel[0] * gCand.normal[0] + ref.vel[1] * gCand.normal[1] + ref.vel[2] * gCand.normal[2];
        dRollRateFeed = dwDd * vPara * deltaRoll;
        break;
      }
    }

    const Rdes = attitudeMatrix(rollDes, pitchDes, ref.yaw);
    const jProj = Rdes[2] * ref.jerk[0] + Rdes[5] * ref.jerk[1] + Rdes[8] * ref.jerk[2];
    const b3DotX = (ref.jerk[0] - jProj * Rdes[2]) / fNorm;
    const b3DotY = (ref.jerk[1] - jProj * Rdes[5]) / fNorm;
    const b3DotZ = (ref.jerk[2] - jProj * Rdes[8]) / fNorm;
    const wxDes = clamp(-(Rdes[1] * b3DotX + Rdes[4] * b3DotY + Rdes[7] * b3DotZ) + dRollRateFeed, -3.8, 3.8);
    const wyDes = clamp(Rdes[0] * b3DotX + Rdes[3] * b3DotY + Rdes[6] * b3DotZ, -3.5, 3.5);
    const wzDes = clamp(ref.yawRate * Rdes[8], -2.8, 2.8);

    const xDes = new Float64Array([
      ref.pos[0], ref.pos[1], ref.pos[2],
      ref.vel[0], ref.vel[1], ref.vel[2],
      rollDes, pitchDes, ref.yaw,
      wxDes, wyDes, wzDes,
    ]);

    const cy = Math.cos(x[8]);
    const sy = Math.sin(x[8]);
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

    const drift = new Float64Array(STATE_DIM);
    this.evalWorldHoverRate(
      new Float64Array([0, 0, xDes[2], cy * xDes[3] + sy * xDes[4], -sy * xDes[3] + cy * xDes[4], xDes[5], rollDes, pitchDes, 0, wxDes, wyDes, wzDes]),
      new Float64Array(INPUT_DIM),
      drift
    );
    const resRot = new Float64Array(STATE_DIM);
    resRot[9] = -drift[9];
    resRot[10] = -drift[10];
    resRot[11] = -drift[11];
    const colFf = clamp(this.worldModel.trimThrust * (fzW / Math.max(Rdes[8], 0.58) / gAvg - 1.0), -1.6, 1.8);

    const uNomNorm = new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) {
      let s = colFf;
      const row = this.BhoverPinV[m];
      for (let k = 9; k < STATE_DIM; k++) s += row[k] * resRot[k];
      let fb = 0;
      const km = this.K[m];
      for (let i = 0; i < STATE_DIM; i++) fb -= km[i] * eLocal[i];
      uNomNorm[m] = clamp((s + fb) / uCap, -1.35, 1.35);
    }

    // Nearest obstacle pylon geometry feature
    let minObsMargin = 2.0;
    let obsNxh = 0;
    let obsNyh = 0;
    for (const obs of track.obstacles) {
      if (x[2] > obs.height + 0.5) continue;
      const odx = x[0] - obs.position[0];
      const ody = x[1] - obs.position[1];
      const dist = Math.hypot(odx, ody);
      const m = dist - obs.safeRadius;
      if (m < minObsMargin) {
        minObsMargin = m;
        const inv = dist > 1e-4 ? 1 / dist : 1;
        const nxW = odx * inv;
        const nyW = ody * inv;
        obsNxh = cy * nxW + sy * nyW;
        obsNyh = -sy * nxW + cy * nyW;
      }
    }

    const R = attitudeMatrix(x[6], x[7], x[8]);
    const cAlign = R[2] * gActive.up[0] + R[5] * gActive.up[1] + R[8] * gActive.up[2];

    const feat = new Float64Array(ACTOR_IN_DIM);
    for (let i = 0; i < STATE_DIM; i++) feat[i] = clamp(eLocal[i] * INV_SCALE[i], -2.5, 2.5);
    feat[12] = clamp(dPara / 2.0, -1.5, 1.5);
    feat[13] = clamp(qR / 1.2, -1.5, 1.5);
    feat[14] = clamp(qU / 0.5, -2.0, 2.0);
    feat[15] = gActive.shape === "rect" ? clamp(1 - cAlign, -0.5, 1.5) : 0;
    feat[16] = gActive.shape === "rect" ? clamp(wrapAngle(x[6] - gActive.rollAngle) / 0.7, -1.5, 1.5) : 0;
    feat[17] = clamp(minObsMargin / 1.5, -1.0, 1.5);
    feat[18] = obsNxh * clamp(1 - minObsMargin / 1.2, 0, 1);
    feat[19] = obsNyh * clamp(1 - minObsMargin / 1.2, 0, 1);

    return { eLocal, uNomNorm, feat, rollDes, pitchDes };
  }

  /**
   * Forward pass through bounded residual SuperMimic actor:
   *   a = tanh(uNomNorm + gate(feat) * tanh(W2 * tanh(W1 * feat + b1) + b2)) in [-1, 1]^4
   */
  public forwardActor(
    feat: Float64Array,
    uNomNorm: Float64Array,
    aOut: Float64Array,
    cache?: {
      hPre: Float64Array;
      h: Float64Array;
      zOut: Float64Array;
      resTanh: Float64Array;
      preAct: Float64Array;
      gate: number;
      featSq: number;
    }
  ) {
    let fSq = 0;
    for (let j = 0; j < ACTOR_IN_DIM; j++) fSq += feat[j] * feat[j];
    const gate = (0.35 * fSq) / (0.25 + fSq);

    const hPre = cache ? cache.hPre : new Float64Array(ACTOR_HIDDEN);
    const h = cache ? cache.h : new Float64Array(ACTOR_HIDDEN);
    for (let i = 0; i < ACTOR_HIDDEN; i++) {
      let s = this.b1[i];
      const off = i * ACTOR_IN_DIM;
      for (let j = 0; j < ACTOR_IN_DIM; j++) s += this.W1[off + j] * feat[j];
      hPre[i] = s;
      h[i] = Math.tanh(s);
    }

    const zOut = cache ? cache.zOut : new Float64Array(INPUT_DIM);
    const resTanh = cache ? cache.resTanh : new Float64Array(INPUT_DIM);
    const preAct = cache ? cache.preAct : new Float64Array(INPUT_DIM);
    for (let m = 0; m < INPUT_DIM; m++) {
      let s = this.b2[m];
      const off = m * ACTOR_HIDDEN;
      for (let i = 0; i < ACTOR_HIDDEN; i++) s += this.W2[off + i] * h[i];
      zOut[m] = s;
      const rt = Math.tanh(s);
      resTanh[m] = rt;
      const pa = uNomNorm[m] + gate * rt;
      preAct[m] = pa;
      aOut[m] = Math.tanh(pa);
    }
    if (cache) {
      cache.gate = gate;
      cache.featSq = fSq;
    }
  }

  /** Smooth physical clearance margin and its analytical gradient wrt state x[0..11] for imagined BPTT */
  private smoothMarginAndGrad(
    x: Float64Array,
    track: TrackSpec,
    nextGateIdx: number,
    dMarginDx: Float64Array
  ): number {
    dMarginDx.fill(0);
    const { arena } = track;
    const candidates: { val: number; gx: number; gy: number; gz: number; gRoll: number; gPitch: number; gYaw: number }[] = [
      { val: x[2] - arena.zMin, gx: 0, gy: 0, gz: 1, gRoll: 0, gPitch: 0, gYaw: 0 },
      { val: arena.zMax - x[2], gx: 0, gy: 0, gz: -1, gRoll: 0, gPitch: 0, gYaw: 0 },
      { val: arena.xMax - x[0], gx: -1, gy: 0, gz: 0, gRoll: 0, gPitch: 0, gYaw: 0 },
      { val: x[0] - arena.xMin, gx: 1, gy: 0, gz: 0, gRoll: 0, gPitch: 0, gYaw: 0 },
      { val: arena.yMax - x[1], gx: 0, gy: -1, gz: 0, gRoll: 0, gPitch: 0, gYaw: 0 },
      { val: x[1] - arena.yMin, gx: 0, gy: 1, gz: 0, gRoll: 0, gPitch: 0, gYaw: 0 },
    ];

    const g = track.gates[nextGateIdx];
    const dx = x[0] - g.center[0];
    const dy = x[1] - g.center[1];
    const dz = x[2] - g.center[2];
    const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
    if (g.shape === "rect" && dPara >= -0.8 && dPara <= 0.25) {
      const qU = dx * g.up[0] + dy * g.up[1] + dz * g.up[2];
      const uAllow = g.safeHalfHeight + 0.11 * Math.min(0, dPara + 0.14) ** 2;
      candidates.push({ val: uAllow - qU, gx: -g.up[0], gy: -g.up[1], gz: -g.up[2], gRoll: 0, gPitch: 0, gYaw: 0 });
      candidates.push({ val: uAllow + qU, gx: g.up[0], gy: g.up[1], gz: g.up[2], gRoll: 0, gPitch: 0, gYaw: 0 });

      const R = attitudeMatrix(x[6], x[7], x[8]);
      const cAlign = R[2] * g.up[0] + R[5] * g.up[1] + R[8] * g.up[2];
      const b2u = R[1] * g.up[0] + R[4] * g.up[1] + R[7] * g.up[2];
      const sAtt = (cAlign - Math.cos(g.maxMisalignRad)) * 2.2;
      candidates.push({ val: sAtt, gx: 0, gy: 0, gz: 0, gRoll: -2.2 * b2u, gPitch: 0, gYaw: 0 });
    } else if (g.shape === "circle" && dPara >= -1.0 && dPara <= 0.2) {
      const rx = dx - dPara * g.normal[0];
      const ry = dy - dPara * g.normal[1];
      const rz = dz - dPara * g.normal[2];
      const dPerp = Math.hypot(rx, ry, rz);
      const rAllow = g.safeRadius + 1.25 * dPara * dPara;
      const inv = dPerp > 1e-3 ? 1 / dPerp : 0;
      candidates.push({ val: rAllow - dPerp, gx: -rx * inv, gy: -ry * inv, gz: -rz * inv, gRoll: 0, gPitch: 0, gYaw: 0 });
    }

    for (const obs of track.obstacles) {
      if (x[2] > obs.height + 0.5) continue;
      const odx = x[0] - obs.position[0];
      const ody = x[1] - obs.position[1];
      const dist = Math.hypot(odx, ody);
      if (dist > obs.safeRadius + 2.0) continue;
      const inv = dist > 1e-4 ? 1 / dist : 1;
      candidates.push({ val: dist - obs.safeRadius, gx: odx * inv, gy: ody * inv, gz: 0, gRoll: 0, gPitch: 0, gYaw: 0 });
    }

    // Smooth soft-minimum with sharpness beta = 18
    const beta = 18.0;
    let mMin = Infinity;
    for (const c of candidates) if (c.val < mMin) mMin = c.val;
    let wSum = 0;
    const weights = new Float64Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      const w = Math.exp(-beta * (candidates[i].val - mMin));
      weights[i] = w;
      wSum += w;
    }
    const softMin = mMin - Math.log(wSum) / beta;
    const invW = 1 / wSum;
    for (let i = 0; i < candidates.length; i++) {
      const wi = weights[i] * invW;
      const c = candidates[i];
      dMarginDx[0] += wi * c.gx;
      dMarginDx[1] += wi * c.gy;
      dMarginDx[2] += wi * c.gz;
      dMarginDx[6] += wi * c.gRoll;
      dMarginDx[7] += wi * c.gPitch;
      dMarginDx[8] += wi * c.gYaw;
    }
    return softMin;
  }

  /**
   * Step imagined world state xNext = step(x, u) in world coordinates with cached local world step
   * so analytical BPTT can backpropagate dL/dx and dL/du exact to zero machine bias.
   */
  private imaginedStepAndBackward(
    xWorld: Float64Array,
    uNormAction: Float64Array,
    dt: number
  ): {
    xNext: Float64Array;
    backward: (
      dXNext: Float64Array,
      dXOut: Float64Array,
      dUActionOut: Float64Array
    ) => void;
  } {
    const yaw = xWorld[8];
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const xNorm = new Float64Array(STATE_DIM);
    xNorm[2] = (xWorld[2] - HOVER_Z_ANCHOR) * INV_SCALE[2];
    xNorm[3] = (cy * xWorld[3] + sy * xWorld[4]) * INV_SCALE[3];
    xNorm[4] = (-sy * xWorld[3] + cy * xWorld[4]) * INV_SCALE[4];
    xNorm[5] = xWorld[5] * INV_SCALE[5];
    xNorm[6] = xWorld[6] * INV_SCALE[6];
    xNorm[7] = xWorld[7] * INV_SCALE[7];
    xNorm[9] = xWorld[9] * INV_SCALE[9];
    xNorm[10] = xWorld[10] * INV_SCALE[10];
    xNorm[11] = xWorld[11] * INV_SCALE[11];

    const c1: RateCache = {
      feat: new Float64Array(16),
      hPre: new Float64Array(WORLD_HIDDEN),
      h: new Float64Array(WORLD_HIDDEN),
      mlpOut: new Float64Array(STATE_DIM),
      gate: 0,
      featSq: 0,
    };
    const c2: RateCache = {
      feat: new Float64Array(16),
      hPre: new Float64Array(WORLD_HIDDEN),
      h: new Float64Array(WORLD_HIDDEN),
      mlpOut: new Float64Array(STATE_DIM),
      gate: 0,
      featSq: 0,
    };
    const k1 = new Float64Array(STATE_DIM);
    const mid = new Float64Array(STATE_DIM);
    const k2 = new Float64Array(STATE_DIM);
    evalRate(this.worldModel, xNorm, uNormAction, k1, c1);
    for (let d = 0; d < STATE_DIM; d++) mid[d] = xNorm[d] + 0.5 * dt * k1[d];
    evalRate(this.worldModel, mid, uNormAction, k2, c2);

    const xLocalNext = new Float64Array(STATE_DIM);
    for (let d = 0; d < STATE_DIM; d++) {
      xLocalNext[d] = (xNorm[d] + dt * k2[d]) * STATE_SCALE[d];
    }

    const xNext = new Float64Array([
      xWorld[0] + cy * xLocalNext[0] - sy * xLocalNext[1],
      xWorld[1] + sy * xLocalNext[0] + cy * xLocalNext[1],
      HOVER_Z_ANCHOR + xLocalNext[2],
      cy * xLocalNext[3] - sy * xLocalNext[4],
      sy * xLocalNext[3] + cy * xLocalNext[4],
      xLocalNext[5],
      xLocalNext[6],
      xLocalNext[7],
      wrapAngle(yaw + xLocalNext[8]),
      xLocalNext[9],
      xLocalNext[10],
      xLocalNext[11],
    ]);

    const backward = (dXNext: Float64Array, dXOut: Float64Array, dUActionOut: Float64Array) => {
      const dLocalNext = new Float64Array(STATE_DIM);
      dLocalNext[0] = cy * dXNext[0] + sy * dXNext[1];
      dLocalNext[1] = -sy * dXNext[0] + cy * dXNext[1];
      dLocalNext[2] = dXNext[2];
      dLocalNext[3] = cy * dXNext[3] + sy * dXNext[4];
      dLocalNext[4] = -sy * dXNext[3] + cy * dXNext[4];
      for (let d = 5; d < STATE_DIM; d++) dLocalNext[d] = dXNext[d];

      const dXNorm = new Float64Array(STATE_DIM);
      const dMid = new Float64Array(STATE_DIM);
      const dK2 = new Float64Array(STATE_DIM);
      const dK1 = new Float64Array(STATE_DIM);
      for (let d = 0; d < STATE_DIM; d++) {
        const dn = dLocalNext[d] * STATE_SCALE[d];
        dXNorm[d] += dn;
        dK2[d] = dt * dn;
      }

      backpropRate(this.worldModel, c2, dK2, dMid, dUActionOut);
      for (let d = 0; d < STATE_DIM; d++) {
        dK1[d] = 0.5 * dt * dMid[d];
        dXNorm[d] += dMid[d];
      }
      backpropRate(this.worldModel, c1, dK1, dXNorm, dUActionOut);

      // Push gradient back into xWorld
      dXOut[0] += dXNext[0];
      dXOut[1] += dXNext[1];
      dXOut[2] += dXNorm[2] * INV_SCALE[2];
      dXOut[3] += cy * dXNorm[3] * INV_SCALE[3] - sy * dXNorm[4] * INV_SCALE[4];
      dXOut[4] += sy * dXNorm[3] * INV_SCALE[3] + cy * dXNorm[4] * INV_SCALE[4];
      dXOut[5] += dXNorm[5] * INV_SCALE[5];
      dXOut[6] += dXNorm[6] * INV_SCALE[6];
      dXOut[7] += dXNorm[7] * INV_SCALE[7];
      dXOut[8] += dXNext[8];
      dXOut[9] += dXNorm[9] * INV_SCALE[9];
      dXOut[10] += dXNorm[10] * INV_SCALE[10];
      dXOut[11] += dXNorm[11] * INV_SCALE[11];
    };

    return { xNext, backward };
  }

  private evaluateRolloutObjective(
    track: TrackSpec,
    evalSeeds: { x: Float64Array; t0: number; gateIdx: number }[]
  ): number {
    const dt = 0.02;
    const uCap = this.worldModel.uCap;
    const dMdX = new Float64Array(STATE_DIM);
    const aOut = new Float64Array(INPUT_DIM);
    let totalObj = 0;

    for (const seed of evalSeeds) {
      let xCur: Float64Array = new Float64Array(seed.x);
      let surv = 1.0;
      let val = 0;
      for (let h = 0; h < IMAGINE_STEPS; h++) {
        const ref = track.evaluateReference(seed.t0 + h * dt);
        const nom = this.computeDesiredNominal(xCur, ref, track, seed.gateIdx, uCap);
        this.forwardActor(nom.feat, nom.uNomNorm, aOut);
        const stepRes = this.imaginedStepAndBackward(xCur, aOut, dt);
        xCur = stepRes.xNext;

        const m = this.smoothMarginAndGrad(xCur, track, seed.gateIdx, dMdX);
        const sSurv = 1 / (1 + Math.exp(-clamp((m + 0.015) / 0.022, -20, 20)));
        const prox = 1 / (1 + Math.exp(-clamp((0.16 - m) / 0.04, -20, 20)));
        const refN = track.evaluateReference(seed.t0 + (h + 1) * dt);
        const posErrSq =
          (xCur[0] - refN.pos[0]) ** 2 + (xCur[1] - refN.pos[1]) ** 2 + (xCur[2] - refN.pos[2]) ** 2;
        const velErrSq =
          (xCur[3] - refN.vel[0]) ** 2 + (xCur[4] - refN.vel[1]) ** 2 + (xCur[5] - refN.vel[2]) ** 2;
        const attErrSq = (xCur[6] - nom.rollDes) ** 2 + (xCur[7] - nom.pitchDes) ** 2;
        const rwd = 1 / (1 + 1.8 * posErrSq + 0.14 * velErrSq + 0.45 * attErrSq + 0.45 * prox);
        val += surv * rwd;
        surv *= DISCOUNT * sSurv;
      }
      totalObj += val / IMAGINE_STEPS;
    }
    return totalObj / evalSeeds.length;
  }

  private trainOfflineBPTT(track: TrackSpec, rng: () => number) {
    const dt = 0.02;
    const uCap = this.worldModel.uCap;

    // Sample initial states along track, tilted rectangular slits, and obstacle pylons
    const pool: { x: Float64Array; t0: number; gateIdx: number }[] = [];
    const nPool = 40;
    for (let i = 0; i < nPool; i++) {
      const phase = (i / nPool) % 1;
      const tRef = phase * track.lapDuration;
      let gateIdx = 0;
      for (let gi = 0; gi < track.gates.length; gi++) {
        if (track.gates[gi].curveParam >= phase) {
          gateIdx = gi;
          break;
        }
      }
      const g = track.gates[gateIdx];
      const ref = track.evaluateReference(tRef);
      const sgn = i % 2 === 0 ? 1 : -1;
      const x = new Float64Array([
        ref.pos[0] + 0.16 * sgn + (rng() - 0.5) * 0.16,
        ref.pos[1] - 0.14 * sgn + (rng() - 0.5) * 0.16,
        clamp(ref.pos[2] + (rng() - 0.5) * 0.14, track.arena.zMin + 0.2, track.arena.zMax - 0.2),
        ref.vel[0] + (rng() - 0.5) * 0.4,
        ref.vel[1] + (rng() - 0.5) * 0.4,
        ref.vel[2] + (rng() - 0.5) * 0.2,
        g.shape === "rect" ? g.rollAngle * 0.65 : (rng() - 0.5) * 0.2,
        0.08,
        ref.yaw,
        0,
        0,
        ref.yawRate,
      ]);
      pool.push({ x, t0: tRef, gateIdx });
    }

    const gW1 = new Float64Array(this.W1.length);
    const gb1 = new Float64Array(this.b1.length);
    const gW2 = new Float64Array(this.W2.length);
    const gb2 = new Float64Array(this.b2.length);

    const aW1 = createAdamBuffer(this.W1.length);
    const ab1 = createAdamBuffer(this.b1.length);
    const aW2 = createAdamBuffer(this.W2.length);
    const ab2 = createAdamBuffer(this.b2.length);

    let bestScore = this.evaluateRolloutObjective(track, pool.slice(0, 16));
    let bestWeights = {
      W1: new Float64Array(this.W1),
      b1: new Float64Array(this.b1),
      W2: new Float64Array(this.W2),
      b2: new Float64Array(this.b2),
    };

    const batch = 16;
    const epochs = 50;

    for (let ep = 1; ep <= epochs; ep++) {
      for (let bi = 0; bi < batch; bi++) {
        const seed = pool[Math.floor(rng() * pool.length)];
        let xCur: Float64Array = new Float64Array(seed.x);

        const stepData: {
          xNext: Float64Array;
          feat: Float64Array;
          cache: {
            hPre: Float64Array;
            h: Float64Array;
            zOut: Float64Array;
            resTanh: Float64Array;
            preAct: Float64Array;
            gate: number;
            featSq: number;
          };
          aOut: Float64Array;
          backwardStep: (dXNext: Float64Array, dXOut: Float64Array, dUActionOut: Float64Array) => void;
          reward: number;
          surv: number;
          cumSurv: number;
          refNext: ReferenceSample;
          mVal: number;
          dMdX: Float64Array;
          rollDes: number;
          pitchDes: number;
          yawCur: number;
        }[] = [];

        let cumSurv = 1.0;
        for (let h = 0; h < IMAGINE_STEPS; h++) {
          const yawCur = xCur[8];
          const ref = track.evaluateReference(seed.t0 + h * dt);
          const nom = this.computeDesiredNominal(xCur, ref, track, seed.gateIdx, uCap);
          const cache = {
            hPre: new Float64Array(ACTOR_HIDDEN),
            h: new Float64Array(ACTOR_HIDDEN),
            zOut: new Float64Array(INPUT_DIM),
            resTanh: new Float64Array(INPUT_DIM),
            preAct: new Float64Array(INPUT_DIM),
            gate: 0,
            featSq: 0,
          };
          const aOut = new Float64Array(INPUT_DIM);
          this.forwardActor(nom.feat, nom.uNomNorm, aOut, cache);
          const { xNext, backward } = this.imaginedStepAndBackward(xCur, aOut, dt);

          const dMdX = new Float64Array(STATE_DIM);
          const mVal = this.smoothMarginAndGrad(xNext, track, seed.gateIdx, dMdX);
          const sSurv = 1 / (1 + Math.exp(-clamp((mVal + 0.015) / 0.022, -20, 20)));
          const prox = 1 / (1 + Math.exp(-clamp((0.16 - mVal) / 0.04, -20, 20)));
          const refNext = track.evaluateReference(seed.t0 + (h + 1) * dt);
          const posErrSq =
            (xNext[0] - refNext.pos[0]) ** 2 +
            (xNext[1] - refNext.pos[1]) ** 2 +
            (xNext[2] - refNext.pos[2]) ** 2;
          const velErrSq =
            (xNext[3] - refNext.vel[0]) ** 2 +
            (xNext[4] - refNext.vel[1]) ** 2 +
            (xNext[5] - refNext.vel[2]) ** 2;
          const attErrSq = (xNext[6] - nom.rollDes) ** 2 + (xNext[7] - nom.pitchDes) ** 2;
          let eff = 0;
          for (let m = 0; m < INPUT_DIM; m++) eff += aOut[m] * aOut[m];
          eff = (0.03 * eff) / INPUT_DIM;
          const reward = 1 / (1 + 1.8 * posErrSq + 0.14 * velErrSq + 0.45 * attErrSq + eff + 0.45 * prox);

          stepData.push({
            xNext,
            feat: nom.feat,
            cache,
            aOut,
            backwardStep: backward,
            reward,
            surv: sSurv,
            cumSurv,
            refNext,
            mVal,
            dMdX,
            rollDes: nom.rollDes,
            pitchDes: nom.pitchDes,
            yawCur,
          });
          cumSurv *= DISCOUNT * sSurv;
          xCur = xNext;
        }

        // Exact backward-through-time (BPTT) accumulating gradients wrt W1, b1, W2, b2
        let tailReturn = 0;
        const dXFuture = new Float64Array(STATE_DIM);
        const dXPrev = new Float64Array(STATE_DIM);
        const dUAct = new Float64Array(INPUT_DIM);

        for (let h = IMAGINE_STEPS - 1; h >= 0; h--) {
          const st = stepData[h];
          const w = st.cumSurv;
          const rSq = st.reward * st.reward;
          const dRwdFactor = -w * rSq;

          const dXNext = new Float64Array(dXFuture);
          dXNext[0] += dRwdFactor * 3.6 * (st.xNext[0] - st.refNext.pos[0]);
          dXNext[1] += dRwdFactor * 3.6 * (st.xNext[1] - st.refNext.pos[1]);
          dXNext[2] += dRwdFactor * 3.6 * (st.xNext[2] - st.refNext.pos[2]);
          dXNext[3] += dRwdFactor * 0.28 * (st.xNext[3] - st.refNext.vel[0]);
          dXNext[4] += dRwdFactor * 0.28 * (st.xNext[4] - st.refNext.vel[1]);
          dXNext[5] += dRwdFactor * 0.28 * (st.xNext[5] - st.refNext.vel[2]);
          dXNext[6] += dRwdFactor * 0.9 * (st.xNext[6] - st.rollDes);
          dXNext[7] += dRwdFactor * 0.9 * (st.xNext[7] - st.pitchDes);

          const prox = 1 / (1 + Math.exp(-clamp((0.16 - st.mVal) / 0.04, -20, 20)));
          const dProxDm = -prox * (1 - prox) * (1 / 0.04);
          const dSurvDm = (st.surv * (1 - st.surv)) / 0.022;
          const dMargin = dRwdFactor * 0.45 * dProxDm + w * DISCOUNT * tailReturn * dSurvDm;
          for (let d = 0; d < STATE_DIM; d++) dXNext[d] += dMargin * st.dMdX[d];

          dUAct.fill(0);
          for (let m = 0; m < INPUT_DIM; m++) {
            dUAct[m] = dRwdFactor * ((0.06 * st.aOut[m]) / INPUT_DIM);
          }

          dXPrev.fill(0);
          st.backwardStep(dXNext, dXPrev, dUAct);

          // Actor backprop + closed-loop nominal feedback Jacobian d(uNom)/d(xCur)
          const c = st.cache;
          const dH = new Float64Array(ACTOR_HIDDEN);
          const cyS = Math.cos(st.yawCur);
          const syS = Math.sin(st.yawCur);
          for (let m = 0; m < INPUT_DIM; m++) {
            const dPre = -dUAct[m] * (1 - st.aOut[m] * st.aOut[m]);
            const km = this.K[m];
            const dLocal0 = (dPre * km[0]) / uCap;
            const dLocal1 = (dPre * km[1]) / uCap;
            const dLocal3 = (dPre * km[3]) / uCap;
            const dLocal4 = (dPre * km[4]) / uCap;
            dXPrev[0] += cyS * dLocal0 - syS * dLocal1;
            dXPrev[1] += syS * dLocal0 + cyS * dLocal1;
            dXPrev[2] += (dPre * km[2]) / uCap;
            dXPrev[3] += cyS * dLocal3 - syS * dLocal4;
            dXPrev[4] += syS * dLocal3 + cyS * dLocal4;
            for (let d = 5; d < STATE_DIM; d++) dXPrev[d] += (dPre * km[d]) / uCap;

            const dZ = dPre * c.gate * (1 - c.resTanh[m] * c.resTanh[m]);
            gb2[m] += dZ;
            const w2Off = m * ACTOR_HIDDEN;
            for (let i = 0; i < ACTOR_HIDDEN; i++) {
              gW2[w2Off + i] += dZ * c.h[i];
              dH[i] += this.W2[w2Off + i] * dZ;
            }
          }
          for (let i = 0; i < ACTOR_HIDDEN; i++) {
            const dHp = dH[i] * (1 - c.h[i] * c.h[i]);
            gb1[i] += dHp;
            const w1Off = i * ACTOR_IN_DIM;
            for (let j = 0; j < ACTOR_IN_DIM; j++) {
              gW1[w1Off + j] += dHp * st.feat[j];
            }
          }

          for (let d = 0; d < STATE_DIM; d++) dXFuture[d] = dXPrev[d];
          tailReturn = st.reward + DISCOUNT * st.surv * tailReturn;
        }
      }

      const invB = 1 / batch;
      let gNormSq = 0;
      for (let i = 0; i < gW1.length; i++) gNormSq += (gW1[i] * invB) ** 2;
      for (let i = 0; i < gb1.length; i++) gNormSq += (gb1[i] * invB) ** 2;
      for (let i = 0; i < gW2.length; i++) gNormSq += (gW2[i] * invB) ** 2;
      for (let i = 0; i < gb2.length; i++) gNormSq += (gb2[i] * invB) ** 2;
      const gNorm = Math.sqrt(gNormSq);
      const clip = gNorm > 1.0 ? invB * (1.0 / gNorm) : invB;

      adamStep(this.W1, gW1, aW1, 2.5e-3, ep, clip, 1e-5);
      adamStep(this.b1, gb1, ab1, 2.5e-3, ep, clip, 0);
      adamStep(this.W2, gW2, aW2, 2.5e-3, ep, clip, 1e-5);
      adamStep(this.b2, gb2, ab2, 2.5e-3, ep, clip, 0);

      if (ep % 10 === 0 || ep === epochs) {
        const sc = this.evaluateRolloutObjective(track, pool.slice(0, 16));
        if (sc > bestScore) {
          bestScore = sc;
          bestWeights = {
            W1: new Float64Array(this.W1),
            b1: new Float64Array(this.b1),
            W2: new Float64Array(this.W2),
            b2: new Float64Array(this.b2),
          };
        }
      }
    }

    this.W1.set(bestWeights.W1);
    this.b1.set(bestWeights.b1);
    this.W2.set(bestWeights.W2);
    this.b2.set(bestWeights.b2);
  }

  public computeThrusts(
    x: Float64Array,
    ref: ReferenceSample,
    track: TrackSpec,
    nextGateIdx: number,
    settings: ControllerSettings
  ): {
    thrusts: [number, number, number, number];
    uNomThrusts: [number, number, number, number];
    computeMs: number;
  } {
    const t0 = performance.now();
    const trim = this.worldModel.trimThrust;
    const halfScale = Math.min(this.fMaxBase - trim, trim - this.fMinBase) * settings.thrustLimitScale;
    const nom = this.computeDesiredNominal(x, ref, track, nextGateIdx, halfScale);
    const aOut = new Float64Array(INPUT_DIM);
    this.forwardActor(nom.feat, nom.uNomNorm, aOut);

    const loF = trim - (trim - this.fMinBase) * settings.thrustLimitScale;
    const hiF = trim + (this.fMaxBase - trim) * settings.thrustLimitScale;
    const thrusts: [number, number, number, number] = [
      clamp(trim + halfScale * aOut[0], loF, hiF),
      clamp(trim + halfScale * aOut[1], loF, hiF),
      clamp(trim + halfScale * aOut[2], loF, hiF),
      clamp(trim + halfScale * aOut[3], loF, hiF),
    ];
    const uNomThrusts: [number, number, number, number] = [
      clamp(trim + halfScale * nom.uNomNorm[0], loF, hiF),
      clamp(trim + halfScale * nom.uNomNorm[1], loF, hiF),
      clamp(trim + halfScale * nom.uNomNorm[2], loF, hiF),
      clamp(trim + halfScale * nom.uNomNorm[3], loF, hiF),
    ];
    const computeMs = performance.now() - t0;
    return { thrusts, uNomThrusts, computeMs };
  }
}
