/**
 * 3D collision detection against ground, inflatable gate arches/support legs, and obstacle pylons,
 * plus gimbal-lock-free quaternion 6-DOF ballistic tumble, bounce, and turf sliding physics.
 */

import { attitudeMatrix, clamp, physPosToThree } from "../math/linalg";
import type { TrackSpec } from "./types";

export const DRONE_RADIUS = 0.22;
export const DRONE_DISC_RADIUS = 0.242;
export const DRONE_HALF_H = 0.048;
export const RECT_TUBE_RADIUS = 0.095;

interface DronePart {
  offset: readonly [number, number, number];
  rRad: number;
  rHalfH: number;
}

// Actual 5 physical sub-volumes matching DroneMesh: 4 rotor discs + 1 center chassis/LiPo hub
const DRONE_PARTS: readonly DronePart[] = [
  { offset: [0.155, -0.155, 0.012], rRad: 0.094, rHalfH: 0.016 },
  { offset: [0.155, 0.155, 0.012], rRad: 0.094, rHalfH: 0.016 },
  { offset: [-0.155, 0.155, 0.012], rRad: 0.094, rHalfH: 0.016 },
  { offset: [-0.155, -0.155, 0.012], rRad: 0.094, rHalfH: 0.016 },
  { offset: [0.0, 0.0, 0.018], rRad: 0.068, rHalfH: 0.042 },
];

export function droneProjectedExtent(
  b3x: number,
  b3y: number,
  b3z: number,
  vx: number,
  vy: number,
  vz: number,
  rRad = DRONE_DISC_RADIUS,
  rHalfH = DRONE_HALF_H
): number {
  const c = Math.min(1, Math.abs(b3x * vx + b3y * vy + b3z * vz));
  return rRad * Math.sqrt(Math.max(0, 1 - c * c)) + rHalfH * c;
}

export interface CollisionHit {
  collided: boolean;
  reason: string;
  normal: [number, number, number];
  penetration: number;
}

export interface CrashPhysicsState {
  pos: [number, number, number];
  vel: [number, number, number];
  quatPhys: [number, number, number, number]; // [qx, qy, qz, qw] in Z-up physics frame
  omega: [number, number, number]; // body-frame angular velocity [rad/s]
  impactSpeed: number;
  reason: string;
  settled: boolean;
}

function mat3ToQuat(R: ArrayLike<number>): [number, number, number, number] {
  const m00 = R[0], m01 = R[1], m02 = R[2];
  const m10 = R[3], m11 = R[4], m12 = R[5];
  const m20 = R[6], m21 = R[7], m22 = R[8];
  const trace = m00 + m11 + m22;
  let qx: number, qy: number, qz: number, qw: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1.0) * 2;
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const n = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / n, qy / n, qz / n, qw / n];
}

function quatToMat3(q: readonly [number, number, number, number]): Float64Array {
  const [x, y, z, w] = q;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return new Float64Array([
    1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy),
    2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy),
  ]);
}

export function physQuatToThreeQuat(qPhys: readonly [number, number, number, number]): [number, number, number, number] {
  const R = quatToMat3(qPhys);
  // T * R * T^T
  const Rthree = [
    R[0],  R[2], -R[1],
    R[6],  R[8], -R[7],
   -R[3], -R[5],  R[4],
  ];
  return mat3ToQuat(Rthree);
}

/**
 * Detect 5-part multi-rotor physical collisions against ground turf, inflatable circular/rect
 * gate arches, top number placards, vertical support legs, and obstacle air-pylons.
 */
export function detectCollision(
  x: ArrayLike<number>,
  track: TrackSpec,
  enableObstacles: boolean
): CollisionHit {
  const px = x[0];
  const py = x[1];
  const pz = x[2];

  const R = attitudeMatrix(x[6], x[7], x[8]);
  const b3x = R[2];
  const b3y = R[5];
  const b3z = R[8];

  // World coordinates for all 5 drone physical sub-volumes (4 rotors + center hub)
  const partsWorld = DRONE_PARTS.map((part) => {
    const [bx, by, bz] = part.offset;
    return {
      wx: px + R[0] * bx + R[1] * by + R[2] * bz,
      wy: py + R[3] * bx + R[4] * by + R[5] * bz,
      wz: pz + R[6] * bx + R[7] * by + R[8] * bz,
      rRad: part.rRad,
      rHalfH: part.rHalfH,
    };
  });

  // 1. Ground / inverted turf strike across all rotor tips & chassis
  for (const pw of partsWorld) {
    const extZ = droneProjectedExtent(b3x, b3y, b3z, 0, 0, 1, pw.rRad, pw.rHalfH);
    if (pw.wz - extZ <= 0.008) {
      return {
        collided: true,
        reason: "触地坠毁（旋翼/机身擦碰草坪）",
        normal: [0, 0, 1],
        penetration: 0.008 + extZ - pw.wz,
      };
    }
  }
  if (pz <= 0.14 && Math.cos(x[6]) * Math.cos(x[7]) < 0.2) {
    return {
      collided: true,
      reason: "姿态倾覆触地坠毁",
      normal: [0, 0, 1],
      penetration: Math.max(0.02, 0.14 - pz),
    };
  }

  // 2. Inflatable Gate Arches (Circular Torus or Tilted Rectangular Narrow Frame), Placards & Legs
  for (const g of track.gates) {
    const cdx = px - g.center[0];
    const cdy = py - g.center[1];
    const cdz = pz - g.center[2];
    const cPara = cdx * g.normal[0] + cdy * g.normal[1] + cdz * g.normal[2];
    const cRight = cdx * g.right[0] + cdy * g.right[1] + cdz * g.right[2];
    const cUp = cdx * g.up[0] + cdy * g.up[1] + cdz * g.up[2];

    if (g.shape === "rect") {
      const outerW = g.halfWidth + 0.09;
      const outerH = g.halfHeight + 0.09;
      const rectTubeR = 0.1;

      if (
        Math.abs(cPara) <= rectTubeR + 0.36 &&
        Math.abs(cRight) <= outerW + 0.48 &&
        Math.abs(cUp) <= outerH + 0.72
      ) {
        const insideSlot = Math.abs(cRight) < g.halfWidth && Math.abs(cUp) < g.halfHeight;

        for (const pw of partsWorld) {
          const dx = pw.wx - g.center[0];
          const dy = pw.wy - g.center[1];
          const dz = pw.wz - g.center[2];
          const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
          const qR = dx * g.right[0] + dy * g.right[1] + dz * g.right[2];
          const qU = dx * g.up[0] + dy * g.up[1] + dz * g.up[2];

          const barSegments: { rSeg: number; uSeg: number; fallback: [number, number, number] }[] = [
            { rSeg: clamp(qR, -outerW, outerW), uSeg: outerH, fallback: [-g.up[0], -g.up[1], -g.up[2]] },
            { rSeg: clamp(qR, -outerW, outerW), uSeg: -outerH, fallback: [g.up[0], g.up[1], g.up[2]] },
            { rSeg: outerW, uSeg: clamp(qU, -outerH, outerH), fallback: [-g.right[0], -g.right[1], -g.right[2]] },
            { rSeg: -outerW, uSeg: clamp(qU, -outerH, outerH), fallback: [g.right[0], g.right[1], g.right[2]] },
          ];

          for (const seg of barSegments) {
            const dr = qR - seg.rSeg;
            const du = qU - seg.uSeg;
            const vx = dr * g.right[0] + du * g.up[0] + dPara * g.normal[0];
            const vy = dr * g.right[1] + du * g.up[1] + dPara * g.normal[1];
            const vz = dr * g.right[2] + du * g.up[2] + dPara * g.normal[2];
            const dist = Math.hypot(vx, vy, vz);
            const nx = dist > 1e-5 ? vx / dist : seg.fallback[0];
            const ny = dist > 1e-5 ? vy / dist : seg.fallback[1];
            const nz = dist > 1e-5 ? vz / dist : seg.fallback[2];
            const ext = droneProjectedExtent(b3x, b3y, b3z, nx, ny, nz, pw.rRad, pw.rHalfH);
            const hitDist = rectTubeR + ext;
            if (dist <= hitDist) {
              return {
                collided: true,
                reason: insideSlot
                  ? `撞击 #${g.id} 号矩形窄门（姿态倾角不足旋翼擦框）`
                  : `撞击 #${g.id} 号矩形竞速门框`,
                normal: [nx, ny, nz],
                penetration: hitDist - dist,
              };
            }
          }

          // Top number placard check
          const extN = droneProjectedExtent(b3x, b3y, b3z, g.normal[0], g.normal[1], g.normal[2], pw.rRad, pw.rHalfH);
          if (Math.abs(qR) <= 0.32 && Math.abs(qU - (g.halfHeight + 0.335)) <= 0.14 && Math.abs(dPara) <= 0.02 + extN) {
            const signN = dPara >= 0 ? 1 : -1;
            return {
              collided: true,
              reason: `撞击 #${g.id} 号矩形门顶部标牌`,
              normal: [signN * g.normal[0], signN * g.normal[1], signN * g.normal[2]],
              penetration: 0.02 + extN - Math.abs(dPara),
            };
          }
        }
      }

      // Dual vertical gate support legs attached to lower rectangular bar
      const legR = g.halfWidth * 0.72;
      const legU = -(g.halfHeight + 0.076);
      for (const side of [-1, 1]) {
        const sx = g.center[0] + side * legR * g.right[0] + legU * g.up[0];
        const sy = g.center[1] + side * legR * g.right[1] + legU * g.up[1];
        const sz = g.center[2] + side * legR * g.right[2] + legU * g.up[2];
        for (const pw of partsWorld) {
          if (pw.wz <= sz + 0.03) {
            const ldx = pw.wx - sx;
            const ldy = pw.wy - sy;
            const lDist = Math.hypot(ldx, ldy);
            const inv = lDist > 1e-4 ? 1 / lDist : 1;
            const nx = ldx * inv;
            const ny = ldy * inv;
            const extH = droneProjectedExtent(b3x, b3y, b3z, nx, ny, 0, pw.rRad, pw.rHalfH);
            const legHitRadius = 0.044 + extH;
            if (lDist <= legHitRadius) {
              return {
                collided: true,
                reason: `撞击 #${g.id} 号矩形门支撑架`,
                normal: [nx, ny, 0],
                penetration: legHitRadius - lDist,
              };
            }
          }
        }
      }
      continue;
    }

    // Circular gate torus + inner LED strip + placard (exact match to GateSystem TorusGeometry)
    const rMaj = g.radius + 0.14;
    const rTube = 0.13;
    if (Math.abs(cPara) <= rTube + 0.36 && Math.hypot(cRight, cUp) <= rMaj + rTube + 0.7) {
      for (const pw of partsWorld) {
        const dx = pw.wx - g.center[0];
        const dy = pw.wy - g.center[1];
        const dz = pw.wz - g.center[2];
        const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
        const rx = dx - dPara * g.normal[0];
        const ry = dy - dPara * g.normal[1];
        const rz = dz - dPara * g.normal[2];
        const dPerp = Math.hypot(rx, ry, rz);

        const radialOffset = dPerp - rMaj;
        const distToTube = Math.hypot(radialOffset, dPara);
        const invPerp = dPerp > 1e-4 ? 1 / dPerp : 0;
        const ux = rx * invPerp;
        const uy = ry * invPerp;
        const uz = rz * invPerp;
        let nx = radialOffset * ux + dPara * g.normal[0];
        let ny = radialOffset * uy + dPara * g.normal[1];
        let nz = radialOffset * uz + dPara * g.normal[2];
        const nLen = Math.hypot(nx, ny, nz) || 1;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        const ext = droneProjectedExtent(b3x, b3y, b3z, nx, ny, nz, pw.rRad, pw.rHalfH);
        const hitTubeDist = rTube + ext;
        if (distToTube <= hitTubeDist) {
          return {
            collided: true,
            reason: `撞击 #${g.id} 号竞速门框`,
            normal: [nx, ny, nz],
            penetration: hitTubeDist - distToTube,
          };
        }

        // Top placard on circular gate
        const qR = dx * g.right[0] + dy * g.right[1] + dz * g.right[2];
        const qU = dx * g.up[0] + dy * g.up[1] + dz * g.up[2];
        const extN = droneProjectedExtent(b3x, b3y, b3z, g.normal[0], g.normal[1], g.normal[2], pw.rRad, pw.rHalfH);
        if (Math.abs(qR) <= 0.32 && Math.abs(qU - (g.radius + 0.42)) <= 0.14 && Math.abs(dPara) <= 0.02 + extN) {
          const signN = dPara >= 0 ? 1 : -1;
          return {
            collided: true,
            reason: `撞击 #${g.id} 号门框顶部标牌`,
            normal: [signN * g.normal[0], signN * g.normal[1], signN * g.normal[2]],
            penetration: 0.02 + extN - Math.abs(dPara),
          };
        }
      }
    }

    // Check dual vertical gate support legs
    const shoulderOffset = g.radius + 0.08;
    for (const side of [-1, 1]) {
      const lx = g.center[0] + side * shoulderOffset * g.right[0];
      const ly = g.center[1] + side * shoulderOffset * g.right[1];
      for (const pw of partsWorld) {
        if (pw.wz <= g.center[2] + 0.04) {
          const ldx = pw.wx - lx;
          const ldy = pw.wy - ly;
          const lDist = Math.hypot(ldx, ldy);
          const inv = lDist > 1e-4 ? 1 / lDist : 1;
          const nx = ldx * inv;
          const ny = ldy * inv;
          const extH = droneProjectedExtent(b3x, b3y, b3z, nx, ny, 0, pw.rRad, pw.rHalfH);
          const legHitRadius = 0.044 + extH;
          if (lDist <= legHitRadius) {
            return {
              collided: true,
              reason: `撞击 #${g.id} 号门柱支撑架`,
              normal: [nx, ny, 0],
              penetration: legHitRadius - lDist,
            };
          }
        }
      }
    }
  }

  // 3. Obstacle Air-Pylons (vertical cylinder + top dome)
  if (enableObstacles) {
    for (const obs of track.obstacles) {
      const cylTop = Math.max(obs.height - obs.radius, 0.5);
      for (const pw of partsWorld) {
        if (pw.wz > obs.height + 0.14) continue;
        const dx = pw.wx - obs.position[0];
        const dy = pw.wy - obs.position[1];
        if (pw.wz <= cylTop) {
          const dist = Math.hypot(dx, dy);
          const inv = dist > 1e-4 ? 1 / dist : 1;
          const nx = dx * inv;
          const ny = dy * inv;
          const extH = droneProjectedExtent(b3x, b3y, b3z, nx, ny, 0, pw.rRad, pw.rHalfH);
          const hitRadius = obs.radius + extH;
          if (dist <= hitRadius) {
            return {
              collided: true,
              reason: `撞击 #${obs.id} 号障碍立柱`,
              normal: [nx, ny, 0],
              penetration: hitRadius - dist,
            };
          }
        } else {
          // Dome sphere centered at (ox, oy, cylTop)
          const dz = pw.wz - cylTop;
          const dist = Math.hypot(dx, dy, dz);
          const inv = dist > 1e-4 ? 1 / dist : 1;
          const nx = dist > 1e-4 ? dx * inv : 0;
          const ny = dist > 1e-4 ? dy * inv : 0;
          const nz = dist > 1e-4 ? dz * inv : 1;
          const ext = droneProjectedExtent(b3x, b3y, b3z, nx, ny, nz, pw.rRad, pw.rHalfH);
          const hitRadius = obs.radius + ext;
          if (dist <= hitRadius) {
            return {
              collided: true,
              reason: `撞击 #${obs.id} 号障碍立柱顶帽`,
              normal: [nx, ny, nz],
              penetration: hitRadius - dist,
            };
          }
        }
      }
    }
  }

  return { collided: false, reason: "", normal: [0, 0, 1], penetration: 0 };
}

/**
 * Initialize 6-DOF crash/tumble state upon impact (or fault injection).
 */
export function initCrashPhysics(
  x: ArrayLike<number>,
  hit: CollisionHit,
  extraSpin: [number, number, number] = [0, 0, 0]
): CrashPhysicsState {
  const R = attitudeMatrix(x[6], x[7], x[8]);
  const quatPhys = mat3ToQuat(R);

  const nx = hit.normal[0];
  const ny = hit.normal[1];
  const nz = hit.normal[2];

  const px = x[0] + nx * (hit.penetration + 0.02);
  const py = x[1] + ny * (hit.penetration + 0.02);
  const pz = Math.max(DRONE_HALF_H, x[2] + nz * (hit.penetration + 0.02));

  const vx = x[3];
  const vy = x[4];
  const vz = x[5];
  const impactSpeed = Math.hypot(vx, vy, vz);

  // Reflect velocity across contact normal with energy loss (restitution = 0.36, tangential = 0.72)
  const vn = vx * nx + vy * ny + vz * nz;
  let rvx = vx;
  let rvy = vy;
  let rvz = vz;
  if (vn < 0) {
    const vnx = vn * nx;
    const vny = vn * ny;
    const vnz = vn * nz;
    const vtx = vx - vnx;
    const vty = vy - vny;
    const vtz = vz - vnz;
    rvx = 0.72 * vtx - 0.36 * vnx;
    rvy = 0.72 * vty - 0.36 * vny;
    rvz = 0.72 * vtz - 0.36 * vnz;
  }

  // Realistic off-center tumble spin impulse from impact velocity x normal
  const spinScale = 2.6 + Math.min(impactSpeed * 0.55, 6.0);
  const cx = (vy * nz - vz * ny) * 0.65;
  const cy = (vz * nx - vx * nz) * 0.65;
  const cz = (vx * ny - vy * nx) * 0.45;

  const wx = x[9] + cx * spinScale + extraSpin[0] + (nx !== 0 ? 4.2 * (nx > 0 ? 1 : -1) : 3.5);
  const wy = x[10] + cy * spinScale + extraSpin[1] + (ny !== 0 ? 4.2 * (ny > 0 ? -1 : 1) : 2.8);
  const wz = x[11] + cz * spinScale + extraSpin[2] + 3.0;

  return {
    pos: [px, py, pz],
    vel: [rvx, rvy, rvz],
    quatPhys,
    omega: [wx, wy, wz],
    impactSpeed,
    reason: hit.reason,
    settled: false,
  };
}

/**
 * Integrate disarmed ballistic tumble, ground bounces, and grass friction until settled.
 */
export function stepCrashPhysics(crash: CrashPhysicsState, dt: number): Float64Array {
  if (!crash.settled) {
    const substeps = 8;
    const h = dt / substeps;

    for (let s = 0; s < substeps; s++) {
      let [px, py, pz] = crash.pos;
      let [vx, vy, vz] = crash.vel;
      let [qx, qy, qz, qw] = crash.quatPhys;
      let [wx, wy, wz] = crash.omega;

      const speed = Math.hypot(vx, vy, vz);
      const drag = 0.08 * speed;
      vx += (-drag * vx) * h;
      vy += (-drag * vy) * h;
      vz += (-9.8 - drag * vz) * h;

      px += vx * h;
      py += vy * h;
      pz += vz * h;

      // Exact quaternion kinematics dq/dt = 0.5 * q * [0, wx, wy, wz]
      const dqx = 0.5 * (qw * wx + qy * wz - qz * wy);
      const dqy = 0.5 * (qw * wy - qx * wz + qz * wx);
      const dqz = 0.5 * (qw * wz + qx * wy - qy * wx);
      const dqw = 0.5 * (-qx * wx - qy * wy - qz * wz);
      qx += dqx * h;
      qy += dqy * h;
      qz += dqz * h;
      qw += dqw * h;
      const qn = Math.hypot(qx, qy, qz, qw) || 1;
      qx /= qn;
      qy /= qn;
      qz /= qn;
      qw /= qn;

      // Air rotational damping
      const rotDamp = Math.exp(-0.45 * h);
      wx *= rotDamp;
      wy *= rotDamp;
      wz *= rotDamp;

      // Turf contact bounce & grass sliding friction
      if (pz <= DRONE_HALF_H) {
        pz = DRONE_HALF_H;
        if (vz < -0.45) {
          vz = -0.32 * vz;
          vx *= 0.62;
          vy *= 0.62;
          wx = wx * 0.55 + vy * 0.9;
          wy = wy * 0.55 - vx * 0.9;
          wz *= 0.6;
        } else {
          vz = 0;
          const skidDamp = Math.exp(-7.5 * h);
          const spinGroundDamp = Math.exp(-9.0 * h);
          vx *= skidDamp;
          vy *= skidDamp;
          wx *= spinGroundDamp;
          wy *= spinGroundDamp;
          wz *= spinGroundDamp;
        }
      }

      crash.pos = [px, py, pz];
      crash.vel = [vx, vy, vz];
      crash.quatPhys = [qx, qy, qz, qw];
      crash.omega = [wx, wy, wz];
    }

    if (
      crash.pos[2] <= DRONE_HALF_H + 0.002 &&
      Math.hypot(...crash.vel) < 0.04 &&
      Math.hypot(...crash.omega) < 0.08
    ) {
      crash.vel = [0, 0, 0];
      crash.omega = [0, 0, 0];
      crash.settled = true;
    }
  }

  // Export 12D telemetry-compatible state array
  const R = quatToMat3(crash.quatPhys);
  const pitch = -Math.asin(Math.max(-1, Math.min(1, R[6])));
  const roll = Math.atan2(R[7], R[8]);
  const yaw = Math.atan2(R[3], R[0]);

  return new Float64Array([
    crash.pos[0],
    crash.pos[1],
    crash.pos[2],
    crash.vel[0],
    crash.vel[1],
    crash.vel[2],
    roll,
    pitch,
    yaw,
    crash.omega[0],
    crash.omega[1],
    crash.omega[2],
  ]);
}

export function crashPreviewThreePos(crash: CrashPhysicsState): [number, number, number] {
  return physPosToThree(crash.pos[0], crash.pos[1], crash.pos[2]);
}
