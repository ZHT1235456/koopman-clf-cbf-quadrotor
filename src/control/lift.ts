/**
 * Yaw-aligned stationary-anchored Koopman observable dictionary for 12-DOF X-quadrotor.
 * Expresses intrinsic rigid-body dynamics in a yaw-aligned local frame so the learned
 * bilinear Koopman generator is invariant across 360-deg racing headings.
 */

import { wrapAngle } from "../math/linalg";

export const STATE_DIM = 12;
export const INPUT_DIM = 4;
export const HOVER_Z_ANCHOR = 3.0;

export const FEATURE_NAMES = [
  "one",
  // 1..12: local state xi
  "px_h",
  "py_h",
  "pz_rel",
  "vx_h",
  "vy_h",
  "vz",
  "roll",
  "pitch",
  "yaw_rel",
  "wx",
  "wy",
  "wz",
  // 13..15: quadratic aerodynamic drag
  "vx_speed",
  "vy_speed",
  "vz_speed",
  // 16..18: quadratic velocity / rate couplings
  "vx_vz",
  "vy_vz",
  "vx_wy",
  // 19..24: rigid-body gyroscopic / Coriolis products
  "wx2",
  "wy2",
  "wz2",
  "wx_wy",
  "wy_wz",
  "wz_wx",
  // 25..27: cubic rotational damping
  "wx3",
  "wy3",
  "wz3",
  // 28..33: Euler kinematics & attitude couplings
  "roll_wy",
  "roll_wz",
  "pitch_wx",
  "pitch_wz",
  "roll2",
  "pitch2",
  // 34..37: exact 3D thrust-tilt trigonometric & ground-effect remainders (0 & 0-grad at hover)
  "thrust_x_rem",
  "thrust_y_rem",
  "thrust_z_rem",
  "ground_eff_rem",
  // 38..40: exact ZYX Euler chart kinematic remainders (0 & 0-grad at hover)
  "euler_roll_rem",
  "euler_pitch_rem",
  "euler_yaw_rem",
] as const;

export const LIFT_DIM = FEATURE_NAMES.length; // 38

/**
 * Transform world state x into local horizontal frame centered at (anchorPos, anchorYaw).
 */
export function worldToLocalState(
  x: ArrayLike<number>,
  anchorX: number,
  anchorY: number,
  anchorZ: number,
  anchorYaw: number
): Float64Array {
  const cy = Math.cos(anchorYaw);
  const sy = Math.sin(anchorYaw);
  const dx = x[0] - anchorX;
  const dy = x[1] - anchorY;
  const vx = x[3];
  const vy = x[4];
  return new Float64Array([
    cy * dx + sy * dy,
    -sy * dx + cy * dy,
    x[2] - anchorZ,
    cy * vx + sy * vy,
    -sy * vx + cy * vy,
    x[5],
    x[6],
    x[7],
    wrapAngle(x[8] - anchorYaw),
    x[9],
    x[10],
    x[11],
  ]);
}

/**
 * Evaluate stationary-anchored lifting map z = psi(xi) in R^{38}.
 * Every nonlinear observable has zero value and zero gradient at the hover anchor xi = 0.
 */
export function evaluateLift(xi: ArrayLike<number>): Float64Array {
  const z = new Float64Array(LIFT_DIM);
  z[0] = 1.0;
  for (let i = 0; i < STATE_DIM; i++) {
    z[1 + i] = xi[i];
  }

  const pzRel = xi[2];
  const vx = xi[3];
  const vy = xi[4];
  const vz = xi[5];
  const roll = xi[6];
  const pitch = xi[7];
  const wx = xi[9];
  const wy = xi[10];
  const wz = xi[11];

  const speed = Math.hypot(vx, vy, vz);
  z[13] = vx * speed;
  z[14] = vy * speed;
  z[15] = vz * speed;

  z[16] = vx * vz;
  z[17] = vy * vz;
  z[18] = vx * wy;

  z[19] = wx * wx;
  z[20] = wy * wy;
  z[21] = wz * wz;
  z[22] = wx * wy;
  z[23] = wy * wz;
  z[24] = wz * wx;

  z[25] = wx * wx * wx;
  z[26] = wy * wy * wy;
  z[27] = wz * wz * wz;

  z[28] = roll * wy;
  z[29] = roll * wz;
  z[30] = pitch * wx;
  z[31] = pitch * wz;
  z[32] = roll * roll;
  z[33] = pitch * pitch;

  const yawRel = xi[8];
  const cy = Math.cos(yawRel);
  const sy = Math.sin(yawRel);
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  // Exact Rz(yawRel)*Ry(pitch)*Rx(roll)*e3 minus hover linear terms
  z[34] = cy * sp * cr + sy * sr - pitch;
  z[35] = sy * sp * cr - cy * sr + roll;
  z[36] = cp * cr - 1.0;

  const pzAbs = Math.max(pzRel + HOVER_Z_ANCHOR, 0.05);
  z[37] = Math.exp(-pzAbs / 0.35) - Math.exp(-HOVER_Z_ANCHOR / 0.35);

  const cpSafe = cp >= 0 ? Math.max(cp, 0.22) : Math.min(cp, -0.22);
  const tanP = sp / cpSafe;
  z[38] = (sr * wy + cr * wz) * tanP;
  z[39] = (cr - 1.0) * wy - sr * wz;
  z[40] = (sr * wy + cr * wz) / cpSafe - wz;

  return z;
}
