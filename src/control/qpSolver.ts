/**
 * Exact 4-input hard-box convex QP solver with 3-tier fallback and Theorem 2 compatibility margin.
 * Implements Section 4.3 & Theorem 2 of manuscript/research_draft.md.
 */

import { clamp } from "../math/linalg";

export interface QpResult {
  u: Float64Array; // optimal thrust deviation in [-cap, +cap]^4
  changed: boolean;
  fallbackTier: 0 | 1 | 2; // 0 = strict Hard CLF+CBF, 1 = soft CLF + Hard CBF, 2 = minimax CBF
  cbfOk: boolean;
  maxRowResidual: number;
}

const FEAS_TOL = 5e-7;

/**
 * Box projection onto [lo, hi]^m.
 */
function clipBox(u: ArrayLike<number>, lo: ArrayLike<number>, hi: ArrayLike<number>): Float64Array {
  const out = new Float64Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = clamp(u[i], lo[i], hi[i]);
  return out;
}

/**
 * Solve strictly convex box-constrained QP:
 *   min_{u in [lo, hi]}  0.5 * ||u - center||^2
 *   s.t.                 a_k + b_k^T u <= 0,  k = 0..K-1
 * using FISTA accelerated projected dual gradient ascent on nu >= 0.
 */
function solveBoxAffineQP(
  center: ArrayLike<number>,
  a: ArrayLike<number>,
  b: Float64Array[],
  lo: ArrayLike<number>,
  hi: ArrayLike<number>,
  maxIters = 140
): { u: Float64Array; feasible: boolean; maxViol: number } {
  const m = center.length;
  const kRows = a.length;

  const clipped = clipBox(center, lo, hi);
  if (kRows === 0) return { u: clipped, feasible: true, maxViol: -1 };

  let maxV = -Infinity;
  for (let r = 0; r < kRows; r++) {
    let val = a[r];
    const br = b[r];
    for (let i = 0; i < m; i++) val += br[i] * clipped[i];
    if (val > maxV) maxV = val;
  }
  if (maxV <= FEAS_TOL) {
    return { u: clipped, feasible: true, maxViol: maxV };
  }

  // Pre-normalize each affine row by ||b_r|| so all dual gradients have unit scale (eliminates 100x conditioning gap)
  const aNorm = new Float64Array(kRows);
  const bNorm: Float64Array[] = new Array(kRows);
  for (let r = 0; r < kRows; r++) {
    const br = b[r];
    let nSq = 0;
    for (let i = 0; i < m; i++) nSq += br[i] * br[i];
    const s = Math.max(Math.sqrt(nSq), 1e-4);
    aNorm[r] = a[r] / s;
    const nr = new Float64Array(m);
    for (let i = 0; i < m; i++) nr[i] = br[i] / s;
    bNorm[r] = nr;
  }

  // Dual Lipschitz constant L <= ||B_norm||_F^2 <= kRows
  const step = 1 / Math.max(kRows, 1);

  const nu = new Float64Array(kRows);
  const y = new Float64Array(kRows);
  const uCand = new Float64Array(m);
  let t = 1.0;

  let bestU = clipped;
  let bestMaxViol = maxV;

  for (let iter = 0; iter < maxIters; iter++) {
    // u(y) = clip(center - B_norm^T y)
    for (let i = 0; i < m; i++) {
      let btY = 0;
      for (let r = 0; r < kRows; r++) btY += bNorm[r][i] * y[r];
      uCand[i] = clamp(center[i] - btY, lo[i], hi[i]);
    }

    // Dual gradient g_r = aNorm_r + bNorm_r^T u(y), track unnormalized maxViol for feasibility check
    let curMaxViol = -Infinity;
    let gradNormSq = 0;
    const nuNext = new Float64Array(kRows);
    for (let r = 0; r < kRows; r++) {
      let violNorm = aNorm[r];
      const bnr = bNorm[r];
      let violRaw = a[r];
      const br = b[r];
      for (let i = 0; i < m; i++) {
        violNorm += bnr[i] * uCand[i];
        violRaw += br[i] * uCand[i];
      }
      if (violRaw > curMaxViol) curMaxViol = violRaw;
      const next = Math.max(0, y[r] + step * violNorm);
      const diff = next - nu[r];
      gradNormSq += diff * diff;
      nuNext[r] = next;
    }

    if (curMaxViol < bestMaxViol) {
      bestMaxViol = curMaxViol;
      bestU = new Float64Array(uCand);
    }

    if (curMaxViol <= FEAS_TOL && gradNormSq < 1e-14) {
      return { u: new Float64Array(uCand), feasible: true, maxViol: curMaxViol };
    }

    // Adaptive restart if momentum overshoots
    let restartDot = 0;
    for (let r = 0; r < kRows; r++) {
      restartDot += (y[r] - nuNext[r]) * (nuNext[r] - nu[r]);
    }

    const tNext = restartDot > 0 ? 1.0 : 0.5 * (1 + Math.sqrt(1 + 4 * t * t));
    const beta = restartDot > 0 ? 0.0 : (t - 1) / tNext;
    for (let r = 0; r < kRows; r++) {
      y[r] = Math.max(0, nuNext[r] + beta * (nuNext[r] - nu[r]));
      nu[r] = nuNext[r];
    }
    t = tNext;

    // Infeasibility early detection: dual multiplier divergence
    let nuSum = 0;
    for (let r = 0; r < kRows; r++) nuSum += nu[r];
    if (nuSum > 1e6) break;
  }

  return {
    u: bestU,
    feasible: bestMaxViol <= 5e-5,
    maxViol: bestMaxViol,
  };
}

/**
 * Tier 1: Soft-CLF hinge-squared relaxation with hard CBFs and hard input box:
 *   min_{u in [lo, hi], s >= 0} 0.5*||u - center||^2 + 0.5*rho*s^2
 *   s.t. a_0 + b_0^T u <= s,   a_cbf + B_cbf u <= 0.
 * Exact dual adds -nu_0 / rho to the 0-th dual gradient.
 */
function solveSoftClfHardCbfQP(
  center: ArrayLike<number>,
  a: ArrayLike<number>,
  b: Float64Array[],
  lo: ArrayLike<number>,
  hi: ArrayLike<number>,
  rho = 180.0,
  maxIters = 140
): { u: Float64Array; cbfOk: boolean } {
  const m = center.length;
  const kRows = a.length;
  const cbfCount = kRows - 1;

  // Normalize CBF rows (r >= 1) by ||b_r||; keep row 0 normalized with matching rho scaling
  const rowScale = new Float64Array(kRows);
  const aNorm = new Float64Array(kRows);
  const bNorm: Float64Array[] = new Array(kRows);
  for (let r = 0; r < kRows; r++) {
    const br = b[r];
    let nSq = 0;
    for (let i = 0; i < m; i++) nSq += br[i] * br[i];
    const s = Math.max(Math.sqrt(nSq), 1e-4);
    rowScale[r] = s;
    aNorm[r] = a[r] / s;
    const nr = new Float64Array(m);
    for (let i = 0; i < m; i++) nr[i] = br[i] / s;
    bNorm[r] = nr;
  }

  const rhoNorm = rho * rowScale[0] * rowScale[0];
  const step = 1 / Math.max(kRows + 1 / Math.max(rhoNorm, 1e-6), 1);

  const nu = new Float64Array(kRows);
  const y = new Float64Array(kRows);
  const uCand = new Float64Array(m);
  let t = 1.0;

  let bestU = clipBox(center, lo, hi);
  let bestCbfViol = Infinity;

  for (let iter = 0; iter < maxIters; iter++) {
    for (let i = 0; i < m; i++) {
      let btY = 0;
      for (let r = 0; r < kRows; r++) btY += bNorm[r][i] * y[r];
      uCand[i] = clamp(center[i] - btY, lo[i], hi[i]);
    }

    let maxCbfViol = -Infinity;
    const nuNext = new Float64Array(kRows);
    for (let r = 0; r < kRows; r++) {
      let violNorm = aNorm[r];
      const bnr = bNorm[r];
      let violRaw = a[r];
      const br = b[r];
      for (let i = 0; i < m; i++) {
        violNorm += bnr[i] * uCand[i];
        violRaw += br[i] * uCand[i];
      }
      if (r >= 1 && violRaw > maxCbfViol) maxCbfViol = violRaw;
      const dualGrad = r === 0 ? violNorm - y[0] / rhoNorm : violNorm;
      nuNext[r] = Math.max(0, y[r] + step * dualGrad);
    }

    if (cbfCount === 0 || maxCbfViol < bestCbfViol) {
      bestCbfViol = maxCbfViol;
      bestU = new Float64Array(uCand);
    }

    const tNext = 0.5 * (1 + Math.sqrt(1 + 4 * t * t));
    const beta = (t - 1) / tNext;
    for (let r = 0; r < kRows; r++) {
      y[r] = Math.max(0, nuNext[r] + beta * (nuNext[r] - nu[r]));
      nu[r] = nuNext[r];
    }
    t = tNext;

    let cbfNuSum = 0;
    for (let r = 1; r < kRows; r++) cbfNuSum += nu[r];
    if (cbfNuSum > 1e6) break;
  }

  return { u: bestU, cbfOk: cbfCount === 0 || bestCbfViol <= 5e-5 };
}

/**
 * Tier 2: Minimize worst CBF violation on the hard input box via simplex-dual mirror ascent (Theorem 2):
 *   min_{u in [lo, hi]} max_r (a_r + b_r^T u)
 */
export function solveMinimaxBox(
  a: ArrayLike<number>,
  b: Float64Array[],
  lo: ArrayLike<number>,
  hi: ArrayLike<number>,
  iters = 90
): { value: number; u: Float64Array } {
  const kRows = a.length;
  const m = lo.length;
  if (kRows === 0) return { value: -1, u: new Float64Array(m) };

  const center = new Float64Array(m);
  const half = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    center[i] = 0.5 * (lo[i] + hi[i]);
    half[i] = 0.5 * (hi[i] - lo[i]);
  }

  // Simplex weights alpha in Delta_k
  const alpha = new Float64Array(kRows).fill(1 / kRows);
  const alphaAvg = new Float64Array(kRows);
  let bestLower = -Infinity;

  // Estimate step scale
  let maxNorm = 1e-4;
  for (let r = 0; r < kRows; r++) {
    let s = Math.abs(a[r]);
    for (let i = 0; i < m; i++) s += half[i] * Math.abs(b[r][i]);
    if (s > maxNorm) maxNorm = s;
  }

  for (let iter = 0; iter < iters; iter++) {
    const slope = new Float64Array(m);
    let intercept = 0;
    for (let r = 0; r < kRows; r++) {
      const wr = alpha[r];
      intercept += wr * a[r];
      const br = b[r];
      for (let i = 0; i < m; i++) slope[i] += wr * br[i];
    }

    // Optimal u for fixed alpha on box [lo, hi]
    let dualVal = intercept;
    for (let i = 0; i < m; i++) {
      dualVal += slope[i] * center[i] - half[i] * Math.abs(slope[i]);
    }
    if (dualVal > bestLower) bestLower = dualVal;

    const uCorner = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      uCorner[i] = slope[i] >= 0 ? lo[i] : hi[i];
    }

    // Multiplicative weights update on simplex
    const eta = 2.0 / (maxNorm * Math.sqrt(iter + 1));
    let maxLog = -Infinity;
    const logits = new Float64Array(kRows);
    for (let r = 0; r < kRows; r++) {
      let rowVal = a[r];
      const br = b[r];
      for (let i = 0; i < m; i++) rowVal += br[i] * uCorner[i];
      logits[r] = Math.log(Math.max(alpha[r], 1e-16)) + eta * rowVal;
      if (logits[r] > maxLog) maxLog = logits[r];
    }
    let sumExp = 0;
    for (let r = 0; r < kRows; r++) {
      alpha[r] = Math.exp(logits[r] - maxLog);
      sumExp += alpha[r];
    }
    for (let r = 0; r < kRows; r++) {
      alpha[r] /= sumExp;
      alphaAvg[r] += alpha[r];
    }
  }

  // Extract primal input from averaged dual slope
  const avgSlope = new Float64Array(m);
  for (let r = 0; r < kRows; r++) {
    const w = alphaAvg[r] / iters;
    const br = b[r];
    for (let i = 0; i < m; i++) avgSlope[i] += w * br[i];
  }
  const uFinal = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    uFinal[i] = avgSlope[i] >= 0 ? lo[i] : hi[i];
  }
  // Smooth blend near zero-slope coordinates
  const shiftedA = new Float64Array(kRows);
  for (let r = 0; r < kRows; r++) shiftedA[r] = a[r] - bestLower - 1e-4;
  const sharp = solveBoxAffineQP(center, shiftedA, b, lo, hi, 40);
  const uOut = sharp.feasible ? sharp.u : uFinal;
  return { value: bestLower, u: uOut };
}

/**
 * Solve 3-tier bounded CLF-CBF QP:
 *   Row 0 is CLF constraint; Rows 1..K-1 are CBF constraints.
 */
export function solveBoundedClfCbfQP(
  center: ArrayLike<number>,
  a: Float64Array,
  b: Float64Array[],
  lo: ArrayLike<number>,
  hi: ArrayLike<number>,
  cbfOnlyMode = false
): QpResult {
  const refClipped = clipBox(center, lo, hi);

  if (cbfOnlyMode || a.length === 1) {
    // Only enforce row 0 (CLF) when there are no CBF rows
    const rowsA = cbfOnlyMode ? new Float64Array([a[0]]) : a;
    const rowsB = cbfOnlyMode ? [b[0]] : b;
    const strict = solveBoxAffineQP(center, rowsA, rowsB, lo, hi);
    if (strict.feasible) {
      let diff = 0;
      for (let i = 0; i < 4; i++) diff = Math.max(diff, Math.abs(strict.u[i] - refClipped[i]));
      return {
        u: strict.u,
        changed: diff > 1e-5,
        fallbackTier: 0,
        cbfOk: true,
        maxRowResidual: strict.maxViol,
      };
    }
    return {
      u: strict.u,
      changed: true,
      fallbackTier: 1,
      cbfOk: true,
      maxRowResidual: strict.maxViol,
    };
  }

  // Tier 0: Hard CLF + Hard CBFs
  const tier0 = solveBoxAffineQP(center, a, b, lo, hi);
  if (tier0.feasible) {
    let diff = 0;
    for (let i = 0; i < 4; i++) diff = Math.max(diff, Math.abs(tier0.u[i] - refClipped[i]));
    return {
      u: tier0.u,
      changed: diff > 1e-5,
      fallbackTier: 0,
      cbfOk: true,
      maxRowResidual: tier0.maxViol,
    };
  }

  // Tier 1: Soft-CLF + Hard CBFs
  const tier1 = solveSoftClfHardCbfQP(center, a, b, lo, hi, 95.0);
  if (tier1.cbfOk) {
    return {
      u: tier1.u,
      changed: true,
      fallbackTier: 1,
      cbfOk: true,
      maxRowResidual: tier0.maxViol,
    };
  }

  // Tier 1b: Pure Hard CBF projection (matches spatial_control.py bounded_qp fallback)
  const pureCbf = solveBoxAffineQP(center, a.slice(1), b.slice(1), lo, hi, 180);
  if (pureCbf.feasible) {
    return {
      u: pureCbf.u,
      changed: true,
      fallbackTier: 1,
      cbfOk: true,
      maxRowResidual: pureCbf.maxViol,
    };
  }

  // Tier 2: Hard Box Minimax CBF fallback (never violates input box)
  const tier2 = solveMinimaxBox(a.slice(1), b.slice(1), lo, hi);
  return {
    u: tier2.u,
    changed: true,
    fallbackTier: 2,
    cbfOk: false,
    maxRowResidual: tier2.value,
  };
}

/**
 * Pure hard-box CBF safety filter (no CLF constraint):
 *   min_{u in [lo, hi]}  0.5 * ||u - center||^2   s.t.  aCbf_k + bCbf_k^T u <= 0
 * Falls back directly to Tier 2 Minimax CBF if hard CBF rows are infeasible.
 */
export function solveBoundedCbfFilterQP(
  center: ArrayLike<number>,
  aCbf: Float64Array,
  bCbf: Float64Array[],
  lo: ArrayLike<number>,
  hi: ArrayLike<number>
): QpResult {
  const refClipped = clipBox(center, lo, hi);
  if (aCbf.length === 0) {
    return {
      u: refClipped,
      changed: false,
      fallbackTier: 0,
      cbfOk: true,
      maxRowResidual: -1,
    };
  }

  const strict = solveBoxAffineQP(center, aCbf, bCbf, lo, hi, 180);
  if (strict.feasible) {
    let diff = 0;
    for (let i = 0; i < 4; i++) diff = Math.max(diff, Math.abs(strict.u[i] - refClipped[i]));
    return {
      u: strict.u,
      changed: diff > 1e-4,
      fallbackTier: 0,
      cbfOk: true,
      maxRowResidual: strict.maxViol,
    };
  }

  const tier2 = solveMinimaxBox(aCbf, bCbf, lo, hi);
  return {
    u: tier2.u,
    changed: true,
    fallbackTier: 2,
    cbfOk: false,
    maxRowResidual: tier2.value,
  };
}
