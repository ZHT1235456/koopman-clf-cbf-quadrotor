/**
 * Dense Float64 linear algebra, CARE solver, and SO(3)/ZYX Euler kinematics.
 */

export function zeros(rows: number, cols: number): Float64Array[] {
  const out: Float64Array[] = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = new Float64Array(cols);
  return out;
}

export function eye(n: number, scale = 1): Float64Array[] {
  const m = zeros(n, n);
  for (let i = 0; i < n; i++) m[i][i] = scale;
  return m;
}

export function cloneMat(A: Float64Array[]): Float64Array[] {
  return A.map((row) => new Float64Array(row));
}

export function matTranspose(A: Float64Array[]): Float64Array[] {
  const r = A.length;
  const c = A[0].length;
  const out = zeros(c, r);
  for (let i = 0; i < r; i++) {
    const ai = A[i];
    for (let j = 0; j < c; j++) out[j][i] = ai[j];
  }
  return out;
}

export function matMul(A: Float64Array[], B: Float64Array[]): Float64Array[] {
  const r = A.length;
  const k = A[0].length;
  const c = B[0].length;
  const out = zeros(r, c);
  for (let i = 0; i < r; i++) {
    const ai = A[i];
    const oi = out[i];
    for (let m = 0; m < k; m++) {
      const aim = ai[m];
      if (aim === 0) continue;
      const bm = B[m];
      for (let j = 0; j < c; j++) oi[j] += aim * bm[j];
    }
  }
  return out;
}

export function matVec(A: Float64Array[], x: ArrayLike<number>): Float64Array {
  const r = A.length;
  const c = A[0].length;
  const out = new Float64Array(r);
  for (let i = 0; i < r; i++) {
    const ai = A[i];
    let s = 0;
    for (let j = 0; j < c; j++) s += ai[j] * x[j];
    out[i] = s;
  }
  return out;
}

export function matAdd(A: Float64Array[], B: Float64Array[], alpha = 1, beta = 1): Float64Array[] {
  const r = A.length;
  const c = A[0].length;
  const out = zeros(r, c);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) out[i][j] = alpha * A[i][j] + beta * B[i][j];
  }
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm2(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a));
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function wrapAngle(a: number): number {
  let r = (a + Math.PI) % (2 * Math.PI);
  if (r < 0) r += 2 * Math.PI;
  return r - Math.PI;
}

/**
 * Solve A X = B where A is n x n and B is n x k using Gaussian elimination with partial pivoting.
 */
export function solveLinearMulti(A: Float64Array[], B: Float64Array[]): Float64Array[] {
  const n = A.length;
  const k = B[0].length;
  const M = cloneMat(A);
  const R = cloneMat(B);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let best = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > best) {
        best = val;
        pivot = row;
      }
    }
    if (best < 1e-14) {
      // Tikhonov regularization fallback on singular pivot
      M[col][col] += 1e-10;
    }
    if (pivot !== col) {
      const tmpM = M[col];
      M[col] = M[pivot];
      M[pivot] = tmpM;
      const tmpR = R[col];
      R[col] = R[pivot];
      R[pivot] = tmpR;
    }

    const diag = M[col][col];
    const invDiag = 1 / diag;
    for (let j = col; j < n; j++) M[col][j] *= invDiag;
    for (let j = 0; j < k; j++) R[col][j] *= invDiag;

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      if (factor === 0) continue;
      for (let j = col; j < n; j++) M[row][j] -= factor * M[col][j];
      for (let j = 0; j < k; j++) R[row][j] -= factor * R[col][j];
    }
  }
  return R;
}

export function solveLinearVec(A: Float64Array[], b: ArrayLike<number>): Float64Array {
  const B = zeros(b.length, 1);
  for (let i = 0; i < b.length; i++) B[i][0] = b[i];
  const X = solveLinearMulti(A, B);
  const out = new Float64Array(b.length);
  for (let i = 0; i < b.length; i++) out[i] = X[i][0];
  return out;
}

export function invertMatrix(A: Float64Array[]): Float64Array[] {
  return solveLinearMulti(A, eye(A.length));
}

/**
 * Solve symmetric positive definite linear system A X = B via Cholesky, falling back to LU if needed.
 */
export function solveSPDMulti(A: Float64Array[], B: Float64Array[]): Float64Array[] {
  const n = A.length;
  const k = B[0].length;
  const L = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let m = 0; m < j; m++) sum -= L[i][m] * L[j][m];
      if (i === j) {
        if (sum <= 1e-14) {
          return solveLinearMulti(A, B);
        }
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  const Y = zeros(n, k);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) {
      let s = B[i][c];
      for (let m = 0; m < i; m++) s -= L[i][m] * Y[m][c];
      Y[i][c] = s / L[i][i];
    }
  }
  const X = zeros(n, k);
  for (let i = n - 1; i >= 0; i--) {
    for (let c = 0; c < k; c++) {
      let s = Y[i][c];
      for (let m = i + 1; m < n; m++) s -= L[m][i] * X[m][c];
      X[i][c] = s / L[i][i];
    }
  }
  return X;
}

/**
 * Solve continuous-time algebraic Riccati equation:
 *   A^T P + P A - P B R^{-1} B^T P + Q = 0
 * via scaled Hamiltonian Matrix Sign Function (Byers / Roberts Newton iteration).
 */
export function solveCARE(
  A: Float64Array[],
  B: Float64Array[],
  Q: Float64Array[],
  R: Float64Array[]
): Float64Array[] {
  const n = A.length;
  const RinvBT = solveSPDMulti(R, matTranspose(B)); // m x n
  const S = matMul(B, RinvBT); // B R^{-1} B^T (n x n)
  const AT = matTranspose(A);

  // Build 2n x 2n Hamiltonian matrix H = [[A, -S], [-Q, -A^T]]
  const H = zeros(2 * n, 2 * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      H[i][j] = A[i][j];
      H[i][j + n] = -S[i][j];
      H[i + n][j] = -Q[i][j];
      H[i + n][j + n] = -AT[i][j];
    }
  }

  let Z = H;
  for (let iter = 0; iter < 50; iter++) {
    const Zinv = invertMatrix(Z);
    // Determinant / Frobenius scaling for fast quadratic convergence
    let normZ = 0;
    let normInv = 0;
    for (let i = 0; i < 2 * n; i++) {
      for (let j = 0; j < 2 * n; j++) {
        normZ += Z[i][j] * Z[i][j];
        normInv += Zinv[i][j] * Zinv[i][j];
      }
    }
    const gamma = Math.pow(Math.sqrt(normInv / Math.max(normZ, 1e-18)), 0.5);
    const Znext = zeros(2 * n, 2 * n);
    let diff = 0;
    for (let i = 0; i < 2 * n; i++) {
      for (let j = 0; j < 2 * n; j++) {
        const val = 0.5 * (gamma * Z[i][j] + Zinv[i][j] / gamma);
        diff += Math.abs(val - Z[i][j]);
        Znext[i][j] = val;
      }
    }
    Z = Znext;
    if (diff / (4 * n * n) < 1e-11) break;
  }

  // Extract stabilized subspace blocks: [W11; W21] P = -[W12; W22] => solve least-squares
  const W11 = zeros(n, n);
  const W12 = zeros(n, n);
  const W21 = zeros(n, n);
  const W22 = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      W11[i][j] = Z[i][j];
      W12[i][j] = Z[i][j + n];
      W21[i][j] = Z[i + n][j];
      W22[i][j] = Z[i + n][j + n];
    }
  }

  // Overdetermined system M * P = RHS where M = [[W12], [W22 + I]], RHS = -[[W11 + I], [W21]]
  // Note: sign(H) = W has stable eigenspace ker(W + I), so (W12) P = -(W11 + I), (W22 + I) P = -W21
  const M = zeros(2 * n, n);
  const RHS = zeros(2 * n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      M[i][j] = W12[i][j];
      M[i + n][j] = W22[i][j] + (i === j ? 1 : 0);
      RHS[i][j] = -(W11[i][j] + (i === j ? 1 : 0));
      RHS[i + n][j] = -W21[i][j];
    }
  }
  const MT = matTranspose(M);
  const P = solveLinearMulti(matMul(MT, M), matMul(MT, RHS));

  // Symmetrize
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sym = 0.5 * (P[i][j] + P[j][i]);
      P[i][j] = sym;
      P[j][i] = sym;
    }
  }
  return P;
}

/**
 * ZYX rotation matrix R = Rz(yaw) * Ry(pitch) * Rx(roll) mapping body -> world (Z-up right-handed).
 * Returns 9-element row-major array [r00,r01,r02, r10,r11,r12, r20,r21,r22].
 */
export function attitudeMatrix(roll: number, pitch: number, yaw: number): Float64Array {
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);

  return new Float64Array([
    cy * cp,
    cy * sp * sr - sy * cr,
    cy * sp * cr + sy * sr,
    sy * cp,
    sy * sp * sr + cy * cr,
    sy * sp * cr - cy * sr,
    -sp,
    cp * sr,
    cp * cr,
  ]);
}

/**
 * Physics world (Z-up: X fwd, Y left, Z up) -> Three.js world (Y-up: X right, Y up, Z back).
 * Mapping: (x, y, z)_phys -> (x, z, -y)_three (proper rotation det = +1).
 */
export function physPosToThree(px: number, py: number, pz: number): [number, number, number] {
  return [px, pz, -py];
}

/**
 * Convert ZYX Euler angles in physics Z-up frame to Three.js rotation matrix elements (column-major 4x4 basis).
 * T = [[1,0,0],[0,0,1],[0,-1,0]], R_three = T * R_phys * T^T.
 */
export function physAttitudeToThreeBasis(
  roll: number,
  pitch: number,
  yaw: number
): [number, number, number, number, number, number, number, number, number] {
  const R = attitudeMatrix(roll, pitch, yaw);
  // T * R * T^T where row mapping is (0 -> 0, 1 -> 2, 2 -> -1) and col mapping is (0 -> 0, 1 -> 2, 2 -> -1)
  return [
    R[0],
    R[2],
    -R[1],
    R[6],
    R[8],
    -R[7],
    -R[3],
    -R[5],
    R[4],
  ];
}
