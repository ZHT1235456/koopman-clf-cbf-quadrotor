/**
 * Core simulation types shared across plant, trajectory, Koopman controller, and Three.js HUD.
 */

export type TrackId = "grand_prix" | "figure_eight" | "obstacle_challenge" | "knife_edge";
export type GateShape = "circle" | "rect";
export type ControllerMode =
  | "proposed_joint"
  | "super_mimic_cbf"
  | "super_mimic"
  | "independent_cbf"
  | "clf_only";
export type CameraMode = "chase" | "fpv" | "orbit" | "gate_cinematic";

export interface GateSpec {
  id: number;
  shape: GateShape;
  center: [number, number, number];
  normal: [number, number, number]; // unit tangent pointing along race direction
  up: [number, number, number]; // gate narrow-axis normal (rotated by rollAngle around normal)
  right: [number, number, number]; // gate long-axis direction (rotated by rollAngle around normal)
  rollAngle: number; // tilt around normal [rad] (+ = right-wing-down)
  radius: number; // physical inner ring radius [m] (bounding nominal scale for rect)
  safeRadius: number; // CBF safe aperture radius [m] for circle
  halfWidth: number; // inner clear half-width along `right` [m] for rect
  halfHeight: number; // inner clear half-height along `up` [m] for rect
  safeHalfWidth: number; // CBF safe center half-width along `right` [m] for rect
  safeHalfHeight: number; // CBF safe center half-height along `up` [m] for rect
  maxMisalignRad: number; // max allowed attitude angle between b_3 and `up` at gate plane [rad]
  curveParam: number; // normalized [0, 1) phase on track
}

export interface ObstaclePylon {
  id: number;
  position: [number, number, number]; // base center (x, y, z_min)
  radius: number; // physical pylon radius [m]
  safeRadius: number; // CBF clearance radius [m]
  height: number;
}

export interface ArenaBounds {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  zMin: number;
  zMax: number;
}

export interface TrackSpec {
  id: TrackId;
  name: string;
  subtitle: string;
  lapDuration: number; // nominal lap period [s]
  arena: ArenaBounds;
  gates: GateSpec[];
  obstacles: ObstaclePylon[];
  evaluateReference(t: number): ReferenceSample;
}

export interface ReferenceSample {
  pos: [number, number, number];
  vel: [number, number, number];
  acc: [number, number, number];
  jerk: [number, number, number];
  yaw: number;
  yawRate: number;
}

export interface PlantParams {
  mass: number;
  gravity: number;
  armX: number;
  armY: number;
  yawTorqueCoeff: number;
  inertia: [number, number, number];
  fMin: number;
  fMax: number;
  windIntensity: number; // [0..1]
  simTime: number;
}

export interface ControllerSettings {
  mode: ControllerMode;
  lambdaScale: number; // CLF decay multiplier
  gammaScale: number; // CBF class-K multiplier
  thrustLimitScale: number; // [0.65..1.25] scales input half-width around trim
  speedScale: number; // [0.6..1.4] scales track speed
  enableObstacles: boolean;
}

export interface KoopmanDiagnostics {
  liftDim: number;
  stateDim: number;
  inputDim: number;
  selectedRidge: number;
  trainWindows: number;
  valWindows: number;
  valNrmse: number;
  trimThrustPerMotor: number;
  identifyMs: number;
  ptCompatibilityCoverage: number;
  clfDecayRate: number;
  synthesisWinner: string;
  superMimicValRmse: number;
  superMimicTrainMs: number;
}

export interface StepTelemetry {
  mode: ControllerMode;
  time: number;
  lapTime: number;
  lap: number;
  nextGateIndex: number;
  totalGatesPassed: number;
  totalGateChecks: number;
  state: Float64Array; // length 12: [px,py,pz, vx,vy,vz, roll,pitch,yaw, wx,wy,wz]
  refPos: [number, number, number];
  refVel: [number, number, number];
  thrusts: [number, number, number, number]; // [F1, F2, F3, F4] in N
  uRef: [number, number, number, number]; // nominal LQR+FF thrusts before QP
  vClf: number;
  minBarrier: number; // min_j h_j(t,x)
  minPhysicalMargin: number; // min_j s_j(t,x)
  compatibilityMargin: number; // Theorem 2 M(t,x)
  qpChanged: boolean;
  qpFallbackTier: 0 | 1 | 2; // 0 = strict hard QP, 1 = soft CLF, 2 = minimax CBF
  cbfOk: boolean;
  qpTimeMs: number;
  trackingError: number;
  speed: number;
  activeBarrierLabel: string;
  cbfInterventions: number;
  fallbackCount: number;
  safetyViolations: number;
  crashed: boolean;
  crashReason: string;
  crashImpactSpeed: number;
  crashThreeQuat?: [number, number, number, number];
}
