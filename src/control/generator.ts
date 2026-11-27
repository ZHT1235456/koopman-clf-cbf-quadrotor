/**
 * Derivative-free continuous-time bilinear Koopman generator identification
 * via trapezoidal integral-window regression (Section 4.1 of research_draft.md).
 */

import { solveSPDMulti, zeros } from "../math/linalg";
import type { BlackBoxDataset } from "../sim/plant";
import { evaluateLift, HOVER_Z_ANCHOR, INPUT_DIM, LIFT_DIM, STATE_DIM, worldToLocalState } from "./lift";

export interface KoopmanGenerator {
  liftDim: number;
  stateDim: number;
  inputDim: number;
  trimThrust: number;
  /** Readout blocks R_b in R^{stateDim x liftDim} for b = 0 (drift), 1..4 (control inputs) */
  stateReadout: Float64Array[][]; // [1 + inputDim][stateDim][liftDim]
  /** Linearized hover matrices (A_lin, B_lin) extracted directly from learned generator */
  linearDrift: Float64Array[]; // 12 x 12
  linearInput: Float64Array[]; // 12 x 4
  selectedRidge: number;
  trainWindows: number;
  valWindows: number;
  valNrmse: number;
  identifyMs: number;
}

const REG_DIM = (1 + INPUT_DIM) * LIFT_DIM; // 5 * 38 = 190
const RIDGE_GRID = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3];

function buildWindowSamples(
  trajectories: Float64Array[][],
  thrusts: Float64Array[][],
  trimThrust: number,
  dt: number
): { X: Float64Array[]; Y: Float64Array[] } {
  const X: Float64Array[] = [];
  const Y: Float64Array[] = [];
  const invDt = 1 / dt;

  for (let tr = 0; tr < trajectories.length; tr++) {
    const seqX = trajectories[tr];
    const seqU = thrusts[tr];
    for (let k = 0; k < seqU.length; k++) {
      const xk = seqX[k];
      const xNext = seqX[k + 1];
      const uk = seqU[k];

      // Express both window endpoints in the constant horizontal frame anchored at (xk_xy, HOVER_Z_ANCHOR, xk_yaw)
      const xi0 = worldToLocalState(xk, xk[0], xk[1], HOVER_Z_ANCHOR, xk[8]);
      const xi1 = worldToLocalState(xNext, xk[0], xk[1], HOVER_Z_ANCHOR, xk[8]);
      const z0 = evaluateLift(xi0);
      const z1 = evaluateLift(xi1);

      const avg = new Float64Array(LIFT_DIM);
      for (let i = 0; i < LIFT_DIM; i++) avg[i] = 0.5 * (z0[i] + z1[i]);

      const reg = new Float64Array(REG_DIM);
      reg.set(avg, 0);
      for (let m = 0; m < INPUT_DIM; m++) {
        const du = uk[m] - trimThrust;
        const offset = (1 + m) * LIFT_DIM;
        for (let i = 0; i < LIFT_DIM; i++) {
          reg[offset + i] = avg[i] * du;
        }
      }

      const dState = new Float64Array(STATE_DIM);
      for (let s = 0; s < STATE_DIM; s++) {
        dState[s] = (z1[1 + s] - z0[1 + s]) * invDt;
      }

      X.push(reg);
      Y.push(dState);
    }
  }
  return { X, Y };
}

/**
 * Fit shared bilinear Koopman state-rate generator blocks without any state derivative measurements.
 * Enforces stationary-anchor constraint: constant feature z[0] = 1 is excluded from linear block inputs
 * (inputs != 0) so f(xi_anchor, 0) = 0 identically.
 */
export function fitKoopmanGenerator(dataset: BlackBoxDataset): KoopmanGenerator {
  const tStart = performance.now();
  const totalTraj = dataset.trajectories.length;
  // Keep final anchor trajectory in training set; split others 82% train / 18% validation
  const nonAnchorCount = totalTraj - 1;
  const splitIdx = Math.floor(nonAnchorCount * 0.82);

  const trainTraj = [
    ...dataset.trajectories.slice(0, splitIdx),
    dataset.trajectories[totalTraj - 1],
  ];
  const trainU = [
    ...dataset.thrusts.slice(0, splitIdx),
    dataset.thrusts[totalTraj - 1],
  ];
  const valTraj = dataset.trajectories.slice(splitIdx, nonAnchorCount);
  const valU = dataset.thrusts.slice(splitIdx, nonAnchorCount);

  const train = buildWindowSamples(trainTraj, trainU, dataset.trimThrust, dataset.dt);
  const val = buildWindowSamples(valTraj, valU, dataset.trimThrust, dataset.dt);

  const nTrain = train.X.length;
  const nVal = val.X.length;

  // Compute feature standardization scales on training windows
  const scale = new Float64Array(REG_DIM);
  for (let i = 0; i < nTrain; i++) {
    const row = train.X[i];
    for (let j = 0; j < REG_DIM; j++) {
      scale[j] += row[j] * row[j];
    }
  }
  for (let j = 0; j < REG_DIM; j++) {
    scale[j] = Math.max(Math.sqrt(scale[j] / nTrain), 1e-8);
  }

  // Output RMS weights for balanced multi-scale validation loss
  const outRms = new Float64Array(STATE_DIM);
  for (let i = 0; i < nVal; i++) {
    const y = val.Y[i];
    for (let s = 0; s < STATE_DIM; s++) outRms[s] += y[s] * y[s];
  }
  for (let s = 0; s < STATE_DIM; s++) {
    outRms[s] = Math.max(Math.sqrt(outRms[s] / nVal), 0.03);
  }

  // Active regressor indices:
  // - Exclude index 0 (drift constant z[0]=1) to anchor hover equilibrium f(0, 0) = 0.
  // - Exclude local window-start anchored coordinates px_h (1), py_h (2), and yaw_rel (9) across all blocks,
  //   because xi0 sets px_h=py_h=yaw_rel=0 so their trapezoidal window average is strictly collinear with v, wz!
  const activeIdx: number[] = [];
  for (let j = 1; j < REG_DIM; j++) {
    const feat = j % LIFT_DIM;
    if (feat === 1 || feat === 2 || feat === 9) continue;
    activeIdx.push(j);
  }
  const pActive = activeIdx.length;

  const gram = zeros(pActive, pActive);
  const cross = zeros(pActive, STATE_DIM);
  const invN = 1 / nTrain;

  for (let i = 0; i < nTrain; i++) {
    const row = train.X[i];
    const y = train.Y[i];
    for (let a = 0; a < pActive; a++) {
      const ja = activeIdx[a];
      const va = row[ja] / scale[ja];
      if (va === 0) continue;
      for (let s = 0; s < STATE_DIM; s++) {
        cross[a][s] += va * y[s] * invN;
      }
      const ga = gram[a];
      for (let b = a; b < pActive; b++) {
        const jb = activeIdx[b];
        ga[b] += va * (row[jb] / scale[jb]) * invN;
      }
    }
  }
  for (let a = 0; a < pActive; a++) {
    for (let b = 0; b < a; b++) gram[a][b] = gram[b][a];
  }

  let bestLoss = Number.POSITIVE_INFINITY;
  let bestRidge = RIDGE_GRID[0];
  let bestTheta = zeros(REG_DIM, STATE_DIM);

  for (const ridge of RIDGE_GRID) {
    const regGram = gram.map((r, idx) => {
      const copy = new Float64Array(r);
      copy[idx] += ridge;
      return copy;
    });
    const sol = solveSPDMulti(regGram, cross); // pActive x STATE_DIM

    const unscaled = zeros(REG_DIM, STATE_DIM);
    for (let a = 0; a < pActive; a++) {
      const j = activeIdx[a];
      const invS = 1 / scale[j];
      for (let s = 0; s < STATE_DIM; s++) {
        unscaled[j][s] = sol[a][s] * invS;
      }
    }

    // Evaluate validation NRMSE
    let sqErr = 0;
    const chSq = new Float64Array(STATE_DIM);
    for (let i = 0; i < nVal; i++) {
      const xRow = val.X[i];
      const yTrue = val.Y[i];
      for (let s = 0; s < STATE_DIM; s++) {
        let pred = 0;
        for (let j = 0; j < REG_DIM; j++) pred += xRow[j] * unscaled[j][s];
        const normErr = (pred - yTrue[s]) / outRms[s];
        sqErr += normErr * normErr;
        chSq[s] += normErr * normErr;
      }
    }
    const nrmse = Math.sqrt(sqErr / (nVal * STATE_DIM));
    if (nrmse < bestLoss) {
      bestLoss = nrmse;
      bestRidge = ridge;
      bestTheta = unscaled;
      void chSq;
    }
  }

  // Reshape bestTheta [(1+INPUT_DIM)*LIFT_DIM x STATE_DIM] into stateReadout[b][s][f]
  const stateReadout: Float64Array[][] = [];
  for (let b = 0; b <= INPUT_DIM; b++) {
    const block = zeros(STATE_DIM, LIFT_DIM);
    const offset = b * LIFT_DIM;
    for (let s = 0; s < STATE_DIM; s++) {
      for (let f = 0; f < LIFT_DIM; f++) {
        block[s][f] = bestTheta[offset + f][s];
      }
    }
    stateReadout.push(block);
  }

  // Linearized hover dynamics (A_lin, B_lin) from stateReadout
  // State order: [px_h, py_h, pz_rel, vx_h, vy_h, vz, roll, pitch, yaw_rel, wx, wy, wz]
  const linearDrift = zeros(STATE_DIM, STATE_DIM);
  for (let s = 0; s < STATE_DIM; s++) {
    for (let k = 0; k < STATE_DIM; k++) {
      linearDrift[s][k] = stateReadout[0][s][1 + k];
    }
  }
  const linearInput = zeros(STATE_DIM, INPUT_DIM);
  for (let s = 0; s < STATE_DIM; s++) {
    for (let m = 0; m < INPUT_DIM; m++) {
      linearInput[s][m] = stateReadout[1 + m][s][0]; // column for z[0]=1
    }
  }

  return {
    liftDim: LIFT_DIM,
    stateDim: STATE_DIM,
    inputDim: INPUT_DIM,
    trimThrust: dataset.trimThrust,
    stateReadout,
    linearDrift,
    linearInput,
    selectedRidge: bestRidge,
    trainWindows: nTrain,
    valWindows: nVal,
    valNrmse: bestLoss,
    identifyMs: performance.now() - tStart,
  };
}

/**
 * Evaluate learned affine-in-input world state vector field:
 *   x_dot_hat(x, deltaU) = f_hat(x) + sum_{i=1}^4 deltaU_i g_hat_i(x)
 * Returns { drift: Float64Array(12), inputCols: Float64Array[4][12] }.
 */
export function evaluateLearnedWorldDynamics(
  gen: KoopmanGenerator,
  x: ArrayLike<number>
): { drift: Float64Array; inputCols: Float64Array[] } {
  const yaw = x[8];
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);

  // Express current state in instantaneous horizontal frame anchored at (px, py, 3.0, yaw)
  const xi = worldToLocalState(x, x[0], x[1], HOVER_Z_ANCHOR, yaw);
  const z = evaluateLift(xi);

  const localDrift = new Float64Array(STATE_DIM);
  const r0 = gen.stateReadout[0];
  for (let s = 0; s < STATE_DIM; s++) {
    const row = r0[s];
    let acc = 0;
    for (let f = 0; f < LIFT_DIM; f++) acc += row[f] * z[f];
    localDrift[s] = acc;
  }

  // Rotate horizontal position & velocity derivatives back into world frame via Rz(+yaw)
  const drift = new Float64Array(localDrift);
  drift[0] = cy * localDrift[0] - sy * localDrift[1];
  drift[1] = sy * localDrift[0] + cy * localDrift[1];
  drift[3] = cy * localDrift[3] - sy * localDrift[4];
  drift[4] = sy * localDrift[3] + cy * localDrift[4];

  const inputCols: Float64Array[] = new Array(INPUT_DIM);
  for (let m = 0; m < INPUT_DIM; m++) {
    const localCol = new Float64Array(STATE_DIM);
    const rm = gen.stateReadout[1 + m];
    for (let s = 0; s < STATE_DIM; s++) {
      const row = rm[s];
      let acc = 0;
      for (let f = 0; f < LIFT_DIM; f++) acc += row[f] * z[f];
      localCol[s] = acc;
    }
    const col = new Float64Array(localCol);
    col[0] = cy * localCol[0] - sy * localCol[1];
    col[1] = sy * localCol[0] + cy * localCol[1];
    col[3] = cy * localCol[3] - sy * localCol[4];
    col[4] = sy * localCol[3] + cy * localCol[4];
    inputCols[m] = col;
  }

  return { drift, inputCols };
}
