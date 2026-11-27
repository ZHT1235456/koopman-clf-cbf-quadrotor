/**
 * Smooth C^inf periodic 3D drone racing trajectories, racing gates, and obstacle pylons.
 */

import { norm2, wrapAngle } from "../math/linalg";
import type {
  ArenaBounds,
  GateShape,
  GateSpec,
  ObstaclePylon,
  ReferenceSample,
  TrackId,
  TrackSpec,
} from "./types";

interface CurveFn {
  lapDuration: number;
  evalPos(phase: number): [number, number, number];
}

export interface GateConfig {
  phase: number;
  shape?: GateShape;
  rollDeg?: number;
  autoBankAmplifyDeg?: number;
  halfWidth?: number;
  halfHeight?: number;
  safeHalfWidth?: number;
  safeHalfHeight?: number;
  maxMisalignDeg?: number;
}

export function isInsideGateAperture(x: ArrayLike<number>, g: GateSpec): boolean {
  const dx = x[0] - g.center[0];
  const dy = x[1] - g.center[1];
  const dz = x[2] - g.center[2];
  if (g.shape === "rect") {
    const qR = dx * g.right[0] + dy * g.right[1] + dz * g.right[2];
    const qU = dx * g.up[0] + dy * g.up[1] + dz * g.up[2];
    return Math.abs(qR) <= g.halfWidth && Math.abs(qU) <= g.halfHeight;
  }
  const dPara = dx * g.normal[0] + dy * g.normal[1] + dz * g.normal[2];
  const dPerp = Math.hypot(
    dx - dPara * g.normal[0],
    dy - dPara * g.normal[1],
    dz - dPara * g.normal[2]
  );
  return dPerp <= g.radius;
}

function buildTrack(
  id: TrackId,
  name: string,
  subtitle: string,
  arena: ArenaBounds,
  curve: CurveFn,
  gateConfigs: GateConfig[],
  gateRadius: number,
  safeRadius: number,
  obstacles: ObstaclePylon[]
): TrackSpec {
  const omega = (2 * Math.PI) / curve.lapDuration;

  const evalDerivatives = (t: number): ReferenceSample => {
    const phase = t * omega;
    // High-accuracy central finite differences on analytical C^inf curve
    const h = 1e-4;
    const p0 = curve.evalPos(phase);
    const pp1 = curve.evalPos(phase + h * omega);
    const pm1 = curve.evalPos(phase - h * omega);
    const pp2 = curve.evalPos(phase + 2 * h * omega);
    const pm2 = curve.evalPos(phase - 2 * h * omega);

    const inv2h = 1 / (2 * h);
    const invh2 = 1 / (h * h);
    const inv2h3 = 1 / (2 * h * h * h);

    const vel: [number, number, number] = [
      (pp1[0] - pm1[0]) * inv2h,
      (pp1[1] - pm1[1]) * inv2h,
      (pp1[2] - pm1[2]) * inv2h,
    ];
    const acc: [number, number, number] = [
      (pp1[0] - 2 * p0[0] + pm1[0]) * invh2,
      (pp1[1] - 2 * p0[1] + pm1[1]) * invh2,
      (pp1[2] - 2 * p0[2] + pm1[2]) * invh2,
    ];
    const jerk: [number, number, number] = [
      (pp2[0] - 2 * pp1[0] + 2 * pm1[0] - pm2[0]) * inv2h3,
      (pp2[1] - 2 * pp1[1] + 2 * pm1[1] - pm2[1]) * inv2h3,
      (pp2[2] - 2 * pp1[2] + 2 * pm1[2] - pm2[2]) * inv2h3,
    ];

    const yaw = Math.atan2(vel[1], vel[0]);
    const horizSq = Math.max(vel[0] * vel[0] + vel[1] * vel[1], 0.08);
    const yawRate = (vel[0] * acc[1] - vel[1] * acc[0]) / horizSq;

    return { pos: p0, vel, acc, jerk, yaw: wrapAngle(yaw), yawRate };
  };

  const gates: GateSpec[] = gateConfigs.map((cfg, idx) => {
    const u = cfg.phase;
    const shape: GateShape = cfg.shape ?? "circle";
    const tSample = u * curve.lapDuration;
    const sample = evalDerivatives(tSample);
    const vNorm = Math.max(norm2(sample.vel), 1e-6);
    const nx = sample.vel[0] / vNorm;
    const ny = sample.vel[1] / vNorm;
    const nz = sample.vel[2] / vNorm;

    // Horizontal right = normal x worldUp(0,0,1)
    let rx = ny;
    let ry = -nx;
    let rz = 0;
    const rNorm = Math.hypot(rx, ry) || 1;
    rx /= rNorm;
    ry /= rNorm;

    // Level up = right x normal
    const ux = ry * nz - rz * ny;
    const uy = rz * nx - rx * nz;
    const uz = rx * ny - ry * nx;

    // Natural curve roll angle for banking direction reference
    const cy = Math.cos(sample.yaw);
    const sy = Math.sin(sample.yaw);
    const ayH = -sy * sample.acc[0] + cy * sample.acc[1];
    const naturalRoll = Math.atan2(-ayH, Math.max(9.8 + sample.acc[2], 3.0));

    let rollAngle = 0;
    if (shape === "rect") {
      if (cfg.rollDeg !== undefined) {
        rollAngle = (cfg.rollDeg * Math.PI) / 180;
      } else {
        const ampDeg = cfg.autoBankAmplifyDeg ?? 43;
        const sign = naturalRoll >= 0 ? 1 : -1;
        rollAngle = (sign * ampDeg * Math.PI) / 180;
      }
    }

    // Rotate (right, up) around normal so gate `up` matches quad thrust axis `b3(roll=rollAngle)`
    const cr = Math.cos(rollAngle);
    const sr = Math.sin(rollAngle);
    const right: [number, number, number] = [
      cr * rx - sr * ux,
      cr * ry - sr * uy,
      cr * rz - sr * uz,
    ];
    const up: [number, number, number] = [
      cr * ux + sr * rx,
      cr * uy + sr * ry,
      cr * uz + sr * rz,
    ];

    const halfWidth = cfg.halfWidth ?? 1.22;
    const halfHeight = cfg.halfHeight ?? 0.225;
    const safeHalfWidth = cfg.safeHalfWidth ?? 0.92;
    const safeHalfHeight = cfg.safeHalfHeight ?? 0.105;
    const maxMisalignRad = ((cfg.maxMisalignDeg ?? 16.0) * Math.PI) / 180;

    return {
      id: idx + 1,
      shape,
      center: sample.pos,
      normal: [nx, ny, nz],
      right,
      up,
      rollAngle,
      radius: shape === "rect" ? halfWidth : gateRadius,
      safeRadius,
      halfWidth,
      halfHeight,
      safeHalfWidth,
      safeHalfHeight,
      maxMisalignRad,
      curveParam: u,
    };
  });

  return {
    id,
    name,
    subtitle,
    lapDuration: curve.lapDuration,
    arena,
    gates,
    obstacles,
    evaluateReference: evalDerivatives,
  };
}

export const TRACKS: Record<TrackId, TrackSpec> = {
  grand_prix: buildTrack(
    "grand_prix",
    "大奖赛混合窄门",
    "Grand Prix 8-Gate · 圆环 + 侧倾矩形窄门混合",
    { xMin: -10.5, xMax: 10.5, yMin: -8.5, yMax: 8.5, zMin: 0.45, zMax: 5.5 },
    {
      lapDuration: 15.0,
      evalPos(p) {
        const x = 6.6 * Math.cos(p) + 1.15 * Math.cos(3 * p);
        const y = 4.6 * Math.sin(p) - 0.85 * Math.sin(2 * p);
        const z = 2.35 + 0.95 * Math.sin(2 * p + 0.35);
        return [x, y, z];
      },
    },
    [
      { phase: 0.0, shape: "circle" },
      { phase: 0.125, shape: "rect", autoBankAmplifyDeg: 40 },
      { phase: 0.25, shape: "circle" },
      { phase: 0.375, shape: "rect", autoBankAmplifyDeg: 40 },
      { phase: 0.5, shape: "circle" },
      { phase: 0.625, shape: "rect", autoBankAmplifyDeg: 40 },
      { phase: 0.75, shape: "circle" },
      { phase: 0.875, shape: "rect", autoBankAmplifyDeg: 40 },
    ],
    1.08,
    0.72,
    [
      { id: 1, position: [0.0, 0.0, 0.0], radius: 0.48, safeRadius: 0.85, height: 4.5 },
      { id: 2, position: [-3.2, 1.4, 0.0], radius: 0.36, safeRadius: 0.72, height: 4.2 },
      { id: 3, position: [3.2, -1.4, 0.0], radius: 0.36, safeRadius: 0.72, height: 4.2 },
    ]
  ),

  knife_edge: buildTrack(
    "knife_edge",
    "刀锋姿态窄门赛",
    "Knife-Edge 6-Slit · 全矩形大倾角侧身穿环",
    { xMin: -10.5, xMax: 10.5, yMin: -8.5, yMax: 8.5, zMin: 0.45, zMax: 5.5 },
    {
      lapDuration: 15.6,
      evalPos(p) {
        const x = 6.6 * Math.cos(p) + 1.15 * Math.cos(3 * p);
        const y = 4.6 * Math.sin(p) - 0.85 * Math.sin(2 * p);
        const z = 2.4 + 0.9 * Math.sin(2 * p + 0.35);
        return [x, y, z];
      },
    },
    [
      { phase: 0.1, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
      { phase: 0.25, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
      { phase: 0.41, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
      { phase: 0.59, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
      { phase: 0.75, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
      { phase: 0.9, shape: "rect", autoBankAmplifyDeg: 38, halfWidth: 1.24, halfHeight: 0.22, safeHalfWidth: 0.9, safeHalfHeight: 0.105, maxMisalignDeg: 16.0 },
    ],
    1.0,
    0.75,
    [
      { id: 1, position: [-2.8, 0.0, 0.0], radius: 0.36, safeRadius: 0.72, height: 4.2 },
      { id: 2, position: [2.8, 0.0, 0.0], radius: 0.36, safeRadius: 0.72, height: 4.2 },
    ]
  ),

  figure_eight: buildTrack(
    "figure_eight",
    "立体 8 字窄门赛",
    "Figure-8 6-Gate · 双环切弯 + 侧倾矩形门",
    { xMin: -10.5, xMax: 10.5, yMin: -8.0, yMax: 8.0, zMin: 0.45, zMax: 5.5 },
    {
      lapDuration: 14.0,
      evalPos(p) {
        const x = 6.8 * Math.sin(p);
        const y = 4.1 * Math.sin(2 * p);
        const z = 2.45 + 1.05 * Math.cos(p);
        return [x, y, z];
      },
    },
    [
      { phase: 0.06, shape: "circle" },
      { phase: 0.22, shape: "rect", autoBankAmplifyDeg: 40 },
      { phase: 0.38, shape: "circle" },
      { phase: 0.56, shape: "circle" },
      { phase: 0.72, shape: "rect", autoBankAmplifyDeg: 40 },
      { phase: 0.88, shape: "circle" },
    ],
    1.0,
    0.75,
    [
      { id: 1, position: [0.0, 2.8, 0.0], radius: 0.42, safeRadius: 0.78, height: 4.2 },
      { id: 2, position: [0.0, -2.8, 0.0], radius: 0.42, safeRadius: 0.78, height: 4.2 },
    ]
  ),

  obstacle_challenge: buildTrack(
    "obstacle_challenge",
    "极限狭门避障赛",
    "Narrow Slit + Pylon CBF · 矩形窄门与立柱双重避障",
    { xMin: -10.5, xMax: 10.5, yMin: -8.0, yMax: 8.0, zMin: 0.45, zMax: 5.5 },
    {
      lapDuration: 17.5,
      evalPos(p) {
        const x = 6.4 * Math.cos(p) + 0.9 * Math.sin(2 * p);
        const y = 4.5 * Math.sin(p) + 0.75 * Math.cos(3 * p);
        const z = 2.3 + 0.85 * Math.sin(2 * p);
        return [x, y, z];
      },
    },
    [
      { phase: 0.04, shape: "circle" },
      { phase: 0.20, shape: "rect", autoBankAmplifyDeg: 38 },
      { phase: 0.37, shape: "circle" },
      { phase: 0.54, shape: "circle" },
      { phase: 0.71, shape: "rect", autoBankAmplifyDeg: 38 },
      { phase: 0.87, shape: "circle" },
    ],
    1.08,
    0.75,
    // Pylons placed ~0.50m on the outer curve of mid-segments so CLF-only violates their safety radius (~ -0.25m),
    // while Koopman-CLF-CBF tightens the racing apex safely inside them and hits every gate cleanly.
    [
      { id: 1, position: [-1.78, 5.29, 0.0], radius: 0.28, safeRadius: 0.60, height: 4.4 },
      { id: 2, position: [-7.06, 0.71, 0.0], radius: 0.28, safeRadius: 0.60, height: 4.4 },
      { id: 3, position: [1.20, -5.48, 0.0], radius: 0.28, safeRadius: 0.60, height: 4.4 },
      { id: 4, position: [6.10, -0.76, 0.0], radius: 0.28, safeRadius: 0.60, height: 4.4 },
    ]
  ),
};

export function getTrack(id: TrackId): TrackSpec {
  return TRACKS[id];
}
