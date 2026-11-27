/**
 * ISOLATED unknown continuous-time 6-DOF X-configuration quadrotor plant.
 * This file is NEVER imported by src/control/ for dynamics equations;
 * the controller only collects black-box discrete state-input trajectories (x, u) -> x_next.
 */

import { attitudeMatrix, clamp, wrapAngle } from "../math/linalg";
import type { PlantParams } from "./types";

export const DEFAULT_PLANT_PARAMS: PlantParams = {
  mass: 1.0,
  gravity: 9.8,
  armX: 0.155,
  armY: 0.155,
  yawTorqueCoeff: 0.022,
  inertia: [0.028, 0.03, 0.052],
  fMin: 0.35,
  fMax: 6.4,
  windIntensity: 0.0,
  simTime: 0.0,
};

/**
 * Evaluate continuous-time nonlinear derivative x_dot = f(x) + g(x) u
 * for a true X-configuration quadrotor:
 *   M1 (FR): (+armX, -armY), CCW spin (-yaw torque)
 *   M2 (FL): (+armX, +armY), CW  spin (+yaw torque)
 *   M3 (RL): (-armX, +armY), CCW spin (-yaw torque)
 *   M4 (RR): (-armX, -armY), CW  spin (+yaw torque)
 * Control input u = [F1, F2, F3, F4] (individual motor thrusts in Newtons).
 */
export function plantDerivative(
  x: ArrayLike<number>,
  thrusts: ArrayLike<number>,
  params: PlantParams,
  t: number
): Float64Array {
  const pz = x[2];
  const vx = x[3];
  const vy = x[4];
  const vz = x[5];
  const roll = x[6];
  const pitch = x[7];
  const yaw = x[8];
  const wx = x[9];
  const wy = x[10];
  const wz = x[11];

  const f1 = clamp(thrusts[0], params.fMin, params.fMax);
  const f2 = clamp(thrusts[1], params.fMin, params.fMax);
  const f3 = clamp(thrusts[2], params.fMin, params.fMax);
  const f4 = clamp(thrusts[3], params.fMin, params.fMax);

  const R = attitudeMatrix(roll, pitch, yaw);
  const totalThrust = f1 + f2 + f3 + f4;
  // Ground-effect lift boost near floor + rotor-induced parasitic drag in body frame
  const groundEffect = 1 + 0.065 * Math.exp(-Math.max(pz, 0.05) / 0.35);
  const effectiveThrust = totalThrust * groundEffect;

  // Body thrust vector along +b_z = R * [0, 0, 1]^T = [R[2], R[5], R[8]]^T
  const fx = effectiveThrust * R[2];
  const fy = effectiveThrust * R[5];
  const fz = effectiveThrust * R[8] - params.mass * params.gravity;

  // Anisotropic aerodynamic drag in body axes transformed back to world
  const vbx = R[0] * vx + R[3] * vy + R[6] * vz;
  const vby = R[1] * vx + R[4] * vy + R[7] * vz;
  const vbz = R[2] * vx + R[5] * vy + R[8] * vz;
  const dbx = -0.17 * vbx;
  const dby = -0.17 * vby;
  const dbz = -0.25 * vbz;
  const dragWorldX = R[0] * dbx + R[1] * dby + R[2] * dbz;
  const dragWorldY = R[3] * dbx + R[4] * dby + R[5] * dbz;
  const dragWorldZ = R[6] * dbx + R[7] * dby + R[8] * dbz;

  const speed = Math.hypot(vx, vy, vz);
  const quadDrag = 0.042 * speed;

  // Smooth unknown wind gust field when enabled
  const w = params.windIntensity;
  const windX = w * (0.95 * Math.sin(1.1 * t + 0.4 * x[0]) + 0.45 * Math.cos(2.3 * t));
  const windY = w * (0.85 * Math.cos(0.95 * t - 0.3 * x[1]) + 0.4 * Math.sin(1.9 * t));
  const windZ = w * (0.35 * Math.sin(1.6 * t + 0.2 * x[2]));

  const invM = 1 / params.mass;
  const ax = (fx + dragWorldX) * invM - quadDrag * vx + windX;
  const ay = (fy + dragWorldY) * invM - quadDrag * vy + windY;
  const az = (fz + dragWorldZ) * invM - quadDrag * vz + windZ;

  // ZYX Euler kinematics
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cpRaw = Math.cos(pitch);
  const cp = cpRaw >= 0 ? Math.max(cpRaw, 0.22) : Math.min(cpRaw, -0.22);
  const invCp = 1 / cp;
  const tanP = Math.sin(pitch) * invCp;
  const dRoll = wx + (sr * wy + cr * wz) * tanP;
  const dPitch = cr * wy - sr * wz;
  const dYaw = (sr * wy + cr * wz) * invCp;

  // True X-frame torque allocation
  const tauX = params.armY * (-f1 + f2 + f3 - f4);
  const tauY = params.armX * (-f1 - f2 + f3 + f4);
  const tauZ = params.yawTorqueCoeff * (-f1 + f2 - f3 + f4);

  const [Ix, Iy, Iz] = params.inertia;
  const coriolisX = (Iy - Iz) * wy * wz;
  const coriolisY = (Iz - Ix) * wz * wx;
  const coriolisZ = (Ix - Iy) * wx * wy;

  const dwx = (tauX - coriolisX) / Ix - 0.21 * wx - 0.014 * wx * wx * wx;
  const dwy = (tauY - coriolisY) / Iy - 0.21 * wy - 0.014 * wy * wy * wy;
  const dwz = (tauZ - coriolisZ) / Iz - 0.24 * wz - 0.014 * wz * wz * wz;

  return new Float64Array([vx, vy, vz, ax, ay, az, dRoll, dPitch, dYaw, dwx, dwy, dwz]);
}

export function stepPlantRK4(
  x: Float64Array,
  thrusts: ArrayLike<number>,
  params: PlantParams,
  dt: number,
  t0: number
): Float64Array {
  const k1 = plantDerivative(x, thrusts, params, t0);
  const tmp = new Float64Array(12);
  for (let i = 0; i < 12; i++) tmp[i] = x[i] + 0.5 * dt * k1[i];
  const k2 = plantDerivative(tmp, thrusts, params, t0 + 0.5 * dt);
  for (let i = 0; i < 12; i++) tmp[i] = x[i] + 0.5 * dt * k2[i];
  const k3 = plantDerivative(tmp, thrusts, params, t0 + 0.5 * dt);
  for (let i = 0; i < 12; i++) tmp[i] = x[i] + dt * k3[i];
  const k4 = plantDerivative(tmp, thrusts, params, t0 + dt);

  const next = new Float64Array(12);
  for (let i = 0; i < 12; i++) {
    next[i] = x[i] + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }
  next[8] = wrapAngle(next[8]);
  return next;
}

/**
 * Step zero-order-hold (ZOH) over control interval using substeps.
 */
export function stepPlantZOH(
  x: Float64Array,
  thrusts: ArrayLike<number>,
  params: PlantParams,
  dt: number,
  substeps = 4,
  t0 = 0
): Float64Array {
  const h = dt / substeps;
  let cur: Float64Array = new Float64Array(x);
  for (let s = 0; s < substeps; s++) {
    cur = stepPlantRK4(cur, thrusts, params, h, t0 + s * h);
  }
  return cur;
}

/**
 * Deterministic PRNG for reproducible offline identification data collection.
 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface BlackBoxDataset {
  trajectories: Float64Array[][]; // [traj][step][12]
  thrusts: Float64Array[][]; // [traj][step][4]
  trimThrust: number;
  dt: number;
}

/**
 * Black-box trajectory collector:
 * 1) Finds stationary hover trim thrust by binary search on vertical displacement (no derivative access).
 * 2) Collects random constant-input trajectory windows + 1 stationary hover trajectory.
 */
export function collectBlackBoxDataset(
  params: PlantParams,
  numTrajectories = 220,
  stepsPerTraj = 16,
  dt = 0.02,
  seed = 20261127
): BlackBoxDataset {
  const rng = mulberry32(seed);
  const randRange = (lo: number, hi: number) => lo + (hi - lo) * rng();

  // Discover trim thrust empirically from black-box vertical drift at z = 3.0m
  let lo = params.fMin;
  let hi = params.fMax;
  const probeState = new Float64Array([0, 0, 3.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  for (let iter = 0; iter < 42; iter++) {
    const mid = 0.5 * (lo + hi);
    const next = stepPlantZOH(probeState, [mid, mid, mid, mid], { ...params, windIntensity: 0 }, dt, 4, 0);
    if (next[5] > 0) hi = mid;
    else lo = mid;
  }
  const trimThrust = 0.5 * (lo + hi);

  const trajectories: Float64Array[][] = [];
  const thrusts: Float64Array[][] = [];
  const zeroWindParams: PlantParams = { ...params, windIntensity: 0 };

  for (let tr = 0; tr < numTrajectories; tr++) {
    const x0 = new Float64Array([
      randRange(-1.5, 1.5),
      randRange(-1.5, 1.5),
      randRange(1.2, 4.2),
      randRange(-3.8, 3.8),
      randRange(-3.8, 3.8),
      randRange(-2.4, 2.4),
      randRange(-0.78, 0.78),
      randRange(-0.62, 0.62),
      randRange(-Math.PI, Math.PI),
      randRange(-3.8, 3.8),
      randRange(-3.8, 3.8),
      randRange(-2.6, 2.6),
    ]);

    const seqX: Float64Array[] = [x0];
    const seqU: Float64Array[] = [];
    let cur: Float64Array = x0;
    for (let k = 0; k < stepsPerTraj; k++) {
      // Piece-wise constant random excitation around trim
      const base = trimThrust + randRange(-1.1, 1.4);
      const diffRoll = randRange(-0.65, 0.65);
      const diffPitch = randRange(-0.65, 0.65);
      const diffYaw = randRange(-0.55, 0.55);
      const u = new Float64Array([
        clamp(base - diffRoll - diffPitch - diffYaw, params.fMin, params.fMax),
        clamp(base + diffRoll - diffPitch + diffYaw, params.fMin, params.fMax),
        clamp(base + diffRoll + diffPitch - diffYaw, params.fMin, params.fMax),
        clamp(base - diffRoll + diffPitch + diffYaw, params.fMin, params.fMax),
      ]);
      cur = stepPlantZOH(cur, u, zeroWindParams, dt, 4, 0);
      seqU.push(u);
      seqX.push(cur);
    }
    trajectories.push(seqX);
    thrusts.push(seqU);
  }

  // Stationary equilibrium anchor trajectory (1 zero-deviation trajectory)
  const anchorX: Float64Array[] = [new Float64Array([0, 0, 3.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])];
  const anchorU: Float64Array[] = [];
  const trimArr = new Float64Array([trimThrust, trimThrust, trimThrust, trimThrust]);
  for (let k = 0; k < stepsPerTraj; k++) {
    anchorU.push(trimArr);
    anchorX.push(stepPlantZOH(anchorX[k], trimArr, zeroWindParams, dt, 4, 0));
  }
  trajectories.push(anchorX);
  thrusts.push(anchorU);

  return { trajectories, thrusts, trimThrust, dt };
}
