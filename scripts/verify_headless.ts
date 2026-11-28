/**
 * Headless closed-loop verification of derivative-free Koopman identification,
 * 4-motor hard-box CLF-CBF QP, SuperMimic differentiable world-model baseline,
 * gate passage, and 5-part substep collision enforcement across all 4 tracks.
 */

import { fitKoopmanGenerator } from "../src/control/generator";
import { KoopmanRacingPolicy } from "../src/control/policy";
import { fitSuperMimicWorldModel } from "../src/control/superMimic";
import { detectCollision, initCrashPhysics, stepCrashPhysics } from "../src/sim/collision";
import { collectBlackBoxDataset, DEFAULT_PLANT_PARAMS, stepPlantZOH } from "../src/sim/plant";
import { isInsideGateAperture, TRACKS } from "../src/sim/trajectory";
import type { ControllerMode, ControllerSettings, TrackId } from "../src/sim/types";

const params = { ...DEFAULT_PLANT_PARAMS };
const dataset = collectBlackBoxDataset(params, 220, 16, 0.02, 20261127);
const generator = fitKoopmanGenerator(dataset);
const smWorld = fitSuperMimicWorldModel(dataset, params.fMin, params.fMax);
const policyCache = new Map<TrackId, KoopmanRacingPolicy>();

function getPolicyForTrack(trackId: TrackId): KoopmanRacingPolicy {
  let p = policyCache.get(trackId);
  if (!p) {
    p = new KoopmanRacingPolicy(generator, params.fMin, params.fMax, TRACKS[trackId], smWorld);
    policyCache.set(trackId, p);
  }
  return p;
}

function runTrackVerification(
  trackId: TrackId,
  mode: ControllerMode,
  enableObstacles: boolean,
  laps = 2.35
) {
  const track = TRACKS[trackId];
  const policy = getPolicyForTrack(trackId);

  const ref0 = track.evaluateReference(0);
  // Start slightly displaced to verify convergence & gate / pylon avoidance
  let x = new Float64Array([
    ref0.pos[0] + 0.18,
    ref0.pos[1] - 0.15,
    ref0.pos[2] + 0.1,
    ref0.vel[0] * 0.85,
    ref0.vel[1] * 0.85,
    ref0.vel[2] * 0.85,
    0,
    0.05,
    ref0.yaw,
    0,
    0,
    ref0.yawRate,
  ]);

  const dt = 0.02;
  const totalTime = track.lapDuration * laps;
  const steps = Math.round(totalTime / dt);

  const settings: ControllerSettings = {
    mode,
    lambdaScale: 1.0,
    gammaScale: 1.0,
    thrustLimitScale: 1.0,
    speedScale: 1.0,
    enableObstacles,
  };

  let minMargin = Infinity;
  let maxTrackErr = 0;
  let maxRollDeg = 0;
  let thrustBoxViol = 0;
  let qpChangedCount = 0;
  let tier1Count = 0;
  let tier2Count = 0;
  let sumStepMs = 0;
  let nextGateIdx = 0;
  let gatesPassed = 0;
  let gatesAttempted = 0;
  let collisionCount = 0;
  let crashSettled = false;

  const gateAxial = (state: Float64Array, gIdx: number) => {
    const g = track.gates[gIdx];
    return (
      (state[0] - g.center[0]) * g.normal[0] +
      (state[1] - g.center[1]) * g.normal[1] +
      (state[2] - g.center[2]) * g.normal[2]
    );
  };
  let prevAxial = gateAxial(x, nextGateIdx);

  for (let k = 0; k < steps; k++) {
    const t = k * dt;
    const ref = track.evaluateReference(t);
    const out = policy.computeControl(x, ref, track, nextGateIdx, settings);
    sumStepMs += out.qpTimeMs;

    for (let m = 0; m < 4; m++) {
      if (out.thrusts[m] < params.fMin - 1e-7 || out.thrusts[m] > params.fMax + 1e-7) {
        thrustBoxViol++;
      }
    }
    if (out.qpChanged) qpChangedCount++;
    if (out.qpFallbackTier === 1) tier1Count++;
    if (out.qpFallbackTier === 2) tier2Count++;
    if (out.minPhysicalMargin < minMargin) minMargin = out.minPhysicalMargin;

    const rollDeg = Math.abs((x[6] * 180) / Math.PI);
    if (rollDeg > maxRollDeg) maxRollDeg = rollDeg;

    const err = Math.hypot(x[0] - ref.pos[0], x[1] - ref.pos[1], x[2] - ref.pos[2]);
    if (err > maxTrackErr) maxTrackErr = err;

    const substeps = 4;
    const subDt = dt / substeps;
    for (let s = 0; s < substeps; s++) {
      x = stepPlantZOH(x, out.thrusts, params, subDt, 1, t + s * subDt);
      const hit = detectCollision(x, track, enableObstacles);
      if (hit.collided) {
        collisionCount++;
        if (collisionCount === 1 && (mode === "clf_only" || mode === "super_mimic")) {
          const crash = initCrashPhysics(x, hit);
          let cx = new Float64Array(x);
          for (let c = 0; c < 150; c++) {
            cx = stepCrashPhysics(crash, 0.02);
          }
          crashSettled = Number.isFinite(cx[2]) && cx[2] <= 0.07;
        }
        break;
      }
    }

    const curAxial = gateAxial(x, nextGateIdx);
    if (prevAxial < 0 && curAxial >= 0) {
      const g = track.gates[nextGateIdx];
      gatesAttempted++;
      if (isInsideGateAperture(x, g)) gatesPassed++;
      nextGateIdx = (nextGateIdx + 1) % track.gates.length;
      prevAxial = gateAxial(x, nextGateIdx);
    } else {
      prevAxial = curAxial;
    }
  }

  return {
    trackId,
    mode,
    identifyMs: generator.identifyMs,
    valNrmse: generator.valNrmse,
    smValRmse: smWorld.valRmse,
    trimThrust: generator.trimThrust,
    compatCov: policy.diagnostics.ptCompatibilityCoverage,
    gatesPassed,
    gatesAttempted,
    minMargin,
    maxTrackErr,
    maxRollDeg,
    avgStepUs: (sumStepMs / steps) * 1000,
    thrustBoxViol,
    qpChangedCount,
    tier1Count,
    tier2Count,
    collisionCount,
    crashSettled,
  };
}

console.log("=== Koopman-CLF-CBF vs SuperMimic 6-DOF Quadrotor Headless Verification ===");
console.log(
  `Model Fit: Koopman=${generator.identifyMs.toFixed(1)}ms (NRMSE=${(generator.valNrmse * 100).toFixed(2)}%), ` +
    `SuperMimic-World=${smWorld.fitMs.toFixed(1)}ms (4-step RMSE=${(smWorld.valRmse * 100).toFixed(2)}%)`
);

const cases: [TrackId, ControllerMode, boolean][] = [
  ["grand_prix", "proposed_joint", true],
  ["grand_prix", "super_mimic_cbf", true],
  ["grand_prix", "super_mimic", true],
  ["knife_edge", "proposed_joint", true],
  ["knife_edge", "super_mimic_cbf", true],
  ["knife_edge", "super_mimic", true],
  ["knife_edge", "independent_cbf", true],
  ["knife_edge", "clf_only", true],
  ["figure_eight", "proposed_joint", true],
  ["figure_eight", "super_mimic_cbf", true],
  ["figure_eight", "super_mimic", true],
  ["obstacle_challenge", "proposed_joint", true],
  ["obstacle_challenge", "super_mimic_cbf", true],
  ["obstacle_challenge", "super_mimic", true],
  ["obstacle_challenge", "clf_only", true],
];

let failed = false;
for (const [trackId, mode, obs] of cases) {
  const res = runTrackVerification(trackId, mode, obs);
  console.log(
    `[${res.trackId} | ${res.mode}] gates=${res.gatesPassed}/${res.gatesAttempted}, ` +
      `minMargin=${res.minMargin.toFixed(3)}m, maxRoll=${res.maxRollDeg.toFixed(1)}°, ` +
      `maxErr=${res.maxTrackErr.toFixed(3)}m, step=${res.avgStepUs.toFixed(1)}us, ` +
      `qpChanged=${res.qpChangedCount}, fallback=${res.tier1Count}/${res.tier2Count}, ` +
      `boxViol=${res.thrustBoxViol}, collisions=${res.collisionCount}`
  );

  if (res.thrustBoxViol > 0) {
    console.error(`FAIL: thrust box violated ${res.thrustBoxViol} times on ${trackId}/${mode}`);
    failed = true;
  }

  if (mode === "proposed_joint" || mode === "independent_cbf") {
    if (res.valNrmse > 0.06) {
      console.error(`FAIL: valNrmse too high (${res.valNrmse})`);
      failed = true;
    }
    if (res.gatesPassed < res.gatesAttempted || res.gatesAttempted < 5) {
      console.error(`FAIL: gate passage incomplete (${res.gatesPassed}/${res.gatesAttempted})`);
      failed = true;
    }
    if (res.minMargin <= 0) {
      console.error(`FAIL: physical safety margin violated (${res.minMargin})`);
      failed = true;
    }
    if (res.collisionCount > 0) {
      console.error(`FAIL: unexpected 3D collision (${res.collisionCount})`);
      failed = true;
    }
    if (trackId === "knife_edge" && res.maxRollDeg < 34) {
      console.error(`FAIL: expected knife_edge to perform steep attitude banking (got maxRoll=${res.maxRollDeg.toFixed(1)}°)`);
      failed = true;
    }
  } else if (mode === "clf_only") {
    if (res.collisionCount === 0 || !res.crashSettled) {
      console.error(
        `FAIL: expected clf_only on ${trackId} to trigger physical collision and settle cleanly`
      );
      failed = true;
    }
  }
}

if (failed) {
  process.exit(1);
}
console.log("ALL HEADLESS VERIFICATION CHECKS PASSED.");
