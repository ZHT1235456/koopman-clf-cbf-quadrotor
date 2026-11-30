/**
 * Photorealistic procedural parkland forest builder featuring 3 botanical tree species
 * (Broadleaf Oak/Maple, Conifer Spruce/Pine, Silver Birch) plus undergrowth shrubs.
 * Uses merged geometries with outward spherical foliage normals, per-cluster AO & sunlit
 * vertex coloring, curved tapered limbs, and alpha-tested needle/leaf silhouettes for dappled shadows.
 */

import * as THREE from "three";
import type { TextureBundle } from "./ProceduralTextures";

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

interface RawMeshBuffers {
  pos: number[];
  norm: number[];
  uv: number[];
  col: number[];
  idx: number[];
}

function createBuffers(): RawMeshBuffers {
  return { pos: [], norm: [], uv: [], col: [], idx: [] };
}

function finalizeMergedGeometry(buf: RawMeshBuffers): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(buf.pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(buf.norm, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(buf.uv, 2));
  g.setAttribute("color", new THREE.Float32BufferAttribute(buf.col, 3));
  g.setIndex(buf.idx);
  return g;
}

/**
 * Append a tapered, gently gnarled organic wooden branch/trunk along a 3D spline into a merged buffer.
 */
function appendTaperedBranch(
  buf: RawMeshBuffers,
  points: THREE.Vector3[],
  rStart: number,
  rEnd: number,
  segAlong: number,
  segRad: number,
  rootFlare: number,
  uvRepeatY: number,
  baseBrightness: number
) {
  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(segAlong, false);
  const baseVertex = buf.pos.length / 3;

  const p = new THREE.Vector3();
  const nVec = new THREE.Vector3();

  for (let i = 0; i <= segAlong; i++) {
    const t = i / segAlong;
    curve.getPointAt(t, p);
    const N = frames.normals[i];
    const B = frames.binormals[i];

    const flareFactor = rootFlare > 1.0 ? 1.0 + (rootFlare - 1.0) * Math.pow(1.0 - t, 2.8) : 1.0;
    const rad = (rStart + (rEnd - rStart) * t) * flareFactor;
    const shade = baseBrightness * (0.62 + 0.38 * t);

    for (let j = 0; j <= segRad; j++) {
      const u = j / segRad;
      const phi = u * Math.PI * 2;
      // Subtle fluted root buttress modulation near base
      const flute = rootFlare > 1.05 ? 1.0 + 0.14 * Math.pow(1.0 - t, 2.5) * Math.cos(phi * 5) : 1.0;
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);

      nVec.set(0, 0, 0).addScaledVector(N, cosP).addScaledVector(B, sinP).normalize();
      buf.pos.push(p.x + nVec.x * rad * flute, p.y + nVec.y * rad * flute, p.z + nVec.z * rad * flute);
      buf.norm.push(nVec.x, nVec.y, nVec.z);
      buf.uv.push(u * 1.5, t * uvRepeatY);
      buf.col.push(shade, shade * 0.98, shade * 0.95);
    }
  }

  const rowStride = segRad + 1;
  for (let i = 0; i < segAlong; i++) {
    for (let j = 0; j < segRad; j++) {
      const a = baseVertex + i * rowStride + j;
      const b = baseVertex + (i + 1) * rowStride + j;
      const c = baseVertex + (i + 1) * rowStride + (j + 1);
      const d = baseVertex + i * rowStride + (j + 1);
      buf.idx.push(a, b, d, d, b, c);
    }
  }
}

/**
 * Append a 3-vane crossed & cupped botanical foliage tuft with spherical outward vertex normals
 * and self-occlusion + sunlit tip vertex coloring.
 */
function appendFoliageTuft(
  buf: RawMeshBuffers,
  center: THREE.Vector3,
  crownCenter: THREE.Vector3,
  size: number,
  aspectY: number,
  colorRGB: readonly [number, number, number],
  rng: () => number,
  droopPitch = 0.0
) {
  const tuftQuat = new THREE.Quaternion();
  const vaneEuler = new THREE.Euler();
  const basePos = new THREE.Vector3();
  const sphNorm = new THREE.Vector3();
  const randYaw = rng() * Math.PI * 2;

  const hW = size * 0.5;
  const hH = size * aspectY * 0.5;

  // 3 crossed curved botanical cards so cluster reads volumetric from all 3D angles (Orbit, Chase, Ground)
  const vaneSpecs: [number, number, number][] = [
    [droopPitch + 0.12, randYaw, (rng() - 0.5) * 0.2],
    [droopPitch - 0.16, randYaw + Math.PI / 3, (rng() - 0.5) * 0.2],
    [Math.PI * 0.36 + droopPitch * 0.5, randYaw + (Math.PI * 2) / 3, 0.1],
  ];

  for (const [rx, ry, rz] of vaneSpecs) {
    vaneEuler.set(rx, ry, rz, "YXZ");
    tuftQuat.setFromEuler(vaneEuler);
    const vBase = buf.pos.length / 3;

    // 3x3 cupped grid per vane for soft non-planar curvature
    for (let iy = 0; iy < 3; iy++) {
      const v = iy * 0.5;
      const ly = (v - 0.45) * 2 * hH;
      for (let ix = 0; ix < 3; ix++) {
        const u = ix * 0.5;
        const lx = (u - 0.5) * 2 * hW;
        const cupZ = -size * 0.14 * ((u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5)) * 4;

        basePos.set(lx, ly, cupZ).applyQuaternion(tuftQuat).add(center);
        buf.pos.push(basePos.x, basePos.y, basePos.z);

        // AAA spherical normal transfer around tree crown center so directional sunlight wraps cleanly
        sphNorm
          .copy(basePos)
          .sub(crownCenter)
          .normalize()
          .multiplyScalar(0.75)
          .add(new THREE.Vector3((rng() - 0.5) * 0.12, 0.28, (rng() - 0.5) * 0.12))
          .normalize();
        buf.norm.push(sphNorm.x, sphNorm.y, sphNorm.z);
        buf.uv.push(u, v);

        // Brighten outer/upper edge of individual cluster slightly
        const tipGlow = 0.88 + 0.2 * v;
        buf.col.push(colorRGB[0] * tipGlow, colorRGB[1] * tipGlow, colorRGB[2] * tipGlow);
      }
    }

    const triPairs = [
      [0, 3, 1, 1, 3, 4],
      [1, 4, 2, 2, 4, 5],
      [3, 6, 4, 4, 6, 7],
      [4, 7, 5, 5, 7, 8],
    ];
    for (const [a, b, c, d, e, f] of triPairs) {
      buf.idx.push(vBase + a, vBase + b, vBase + c, vBase + d, vBase + e, vBase + f);
    }
  }
}

function buildOakTree(
  barkBuf: RawMeshBuffers,
  leafBuf: RawMeshBuffers,
  tx: number,
  baseY: number,
  tz: number,
  scale: number,
  rng: () => number
) {
  const base = new THREE.Vector3(tx, baseY - 0.08, tz);
  const leanX = (rng() - 0.5) * 0.45 * scale;
  const leanZ = (rng() - 0.5) * 0.45 * scale;
  const forkH = baseY + (1.55 + rng() * 0.6) * scale;
  const trunkH = baseY + (2.7 + rng() * 0.7) * scale;

  const p1 = new THREE.Vector3(tx + leanX * 0.35, baseY + (forkH - baseY) * 0.55, tz + leanZ * 0.35);
  const pFork = new THREE.Vector3(tx + leanX * 0.85, forkH, tz + leanZ * 0.85);
  const pTop = new THREE.Vector3(tx + leanX * 1.1, trunkH, tz + leanZ * 1.1);

  appendTaperedBranch(barkBuf, [base, p1, pFork, pTop], 0.22 * scale, 0.085 * scale, 7, 7, 1.55, 3.2, 0.92);

  const crownCenter = new THREE.Vector3(tx + leanX, forkH + 1.55 * scale, tz + leanZ);
  const numLimbs = 5 + (rng() > 0.5 ? 1 : 0);
  const treeTint: [number, number, number] = [0.92 + rng() * 0.16, 0.96 + rng() * 0.12, 0.85 + rng() * 0.15];

  for (let l = 0; l < numLimbs; l++) {
    const az = (l / numLimbs) * Math.PI * 2 + (rng() - 0.5) * 0.45;
    const reach = (1.25 + rng() * 0.65) * scale;
    const endY = forkH + (1.35 + rng() * 1.25) * scale;
    const startFrac = 0.55 + rng() * 0.45;
    const startPt = pFork.clone().lerp(pTop, startFrac);
    const midPt = new THREE.Vector3(
      startPt.x + Math.cos(az) * reach * 0.52,
      startPt.y + (endY - startPt.y) * 0.6 + 0.18 * scale,
      startPt.z + Math.sin(az) * reach * 0.52
    );
    const endPt = new THREE.Vector3(startPt.x + Math.cos(az) * reach, endY, startPt.z + Math.sin(az) * reach);

    appendTaperedBranch(barkBuf, [startPt, midPt, endPt], 0.092 * scale, 0.025 * scale, 4, 5, 1.0, 2.0, 0.88);

    // Secondary twig splits
    for (let s = 0; s < 2; s++) {
      const subAz = az + (s === 0 ? -0.65 : 0.65) + (rng() - 0.5) * 0.35;
      const subReach = (0.65 + rng() * 0.45) * scale;
      const subEnd = new THREE.Vector3(
        midPt.x + Math.cos(subAz) * subReach,
        midPt.y + (0.45 + rng() * 0.65) * scale,
        midPt.z + Math.sin(subAz) * subReach
      );
      appendTaperedBranch(barkBuf, [midPt, subEnd], 0.045 * scale, 0.014 * scale, 2, 4, 1.0, 1.2, 0.85);
    }

    // Populate lush botanical foliage tufts clustered organically around branch tip & upper mid
    const tuftAnchors = [endPt, midPt.clone().lerp(endPt, 0.72), pTop.clone().add(new THREE.Vector3((rng() - 0.5) * 0.8 * scale, 0.9 * scale, (rng() - 0.5) * 0.8 * scale))];
    for (const anch of tuftAnchors) {
      for (let k = 0; k < 3; k++) {
        const tc = new THREE.Vector3(
          anch.x + (rng() - 0.5) * 0.95 * scale,
          anch.y + (rng() - 0.35) * 0.75 * scale,
          anch.z + (rng() - 0.5) * 0.95 * scale
        );
        const ao = THREE.MathUtils.clamp(0.56 + 0.44 * ((tc.y - forkH) / (2.7 * scale)) + 0.14 * rng(), 0.5, 1.12);
        const size = (1.18 + rng() * 0.55) * scale;
        appendFoliageTuft(
          leafBuf,
          tc,
          crownCenter,
          size,
          0.95,
          [treeTint[0] * ao, treeTint[1] * ao, treeTint[2] * ao],
          rng
        );
      }
    }
  }
}

function buildPineTree(
  barkBuf: RawMeshBuffers,
  pineBuf: RawMeshBuffers,
  tx: number,
  baseY: number,
  tz: number,
  scale: number,
  rng: () => number
) {
  const height = (5.0 + rng() * 2.4) * scale;
  const bowX = (rng() - 0.5) * 0.25 * scale;
  const bowZ = (rng() - 0.5) * 0.25 * scale;

  const p0 = new THREE.Vector3(tx, baseY - 0.08, tz);
  const p1 = new THREE.Vector3(tx + bowX * 0.4, baseY + height * 0.35, tz + bowZ * 0.4);
  const p2 = new THREE.Vector3(tx + bowX * 0.9, baseY + height * 0.72, tz + bowZ * 0.9);
  const pTop = new THREE.Vector3(tx + bowX * 0.7, baseY + height, tz + bowZ * 0.7);
  appendTaperedBranch(barkBuf, [p0, p1, p2, pTop], 0.19 * scale, 0.028 * scale, 8, 7, 1.65, 4.5, 0.85);

  const crownCenter = new THREE.Vector3(tx + bowX * 0.6, baseY + height * 0.56, tz + bowZ * 0.6);
  const pineTint: [number, number, number] = [0.85 + rng() * 0.16, 0.96 + rng() * 0.12, 0.88 + rng() * 0.14];
  const tiers = 8;

  for (let tier = 0; tier < tiers; tier++) {
    const hFrac = 0.24 + (tier / (tiers - 1)) * 0.7;
    const yTier = baseY + height * hFrac;
    const radiusScale = Math.max(0.24, 1.0 - Math.pow((hFrac - 0.2) / 0.82, 1.15)) * scale;
    const boughsInTier = tier < tiers - 2 ? 5 + (tier % 2) : 4;
    const tierPhase = tier * 0.62 + rng() * 0.5;

    for (let b = 0; b < boughsInTier; b++) {
      const az = tierPhase + (b / boughsInTier) * Math.PI * 2 + (rng() - 0.5) * 0.28;
      const bLen = (0.45 + 1.32 * radiusScale);
      const startPt = new THREE.Vector3(tx + bowX * hFrac, yTier, tz + bowZ * hFrac);
      const midPt = new THREE.Vector3(
        startPt.x + Math.cos(az) * bLen * 0.55,
        startPt.y - 0.12 * scale + 0.05 * tier * scale,
        startPt.z + Math.sin(az) * bLen * 0.55
      );
      const endPt = new THREE.Vector3(
        startPt.x + Math.cos(az) * bLen,
        startPt.y - 0.18 * scale + 0.08 * tier * scale,
        startPt.z + Math.sin(az) * bLen
      );

      if (tier < tiers - 2) {
        appendTaperedBranch(barkBuf, [startPt, midPt, endPt], 0.036 * scale, 0.01 * scale, 2, 4, 1.0, 1.0, 0.78);
      }

      const boughCenters = tier < tiers - 2 ? [midPt, endPt] : [startPt.clone().lerp(endPt, 0.68)];
      for (const bc of boughCenters) {
        const ao = 0.58 + 0.45 * hFrac + rng() * 0.12;
        const size = (0.95 + 0.72 * radiusScale + rng() * 0.24) * scale;
        appendFoliageTuft(
          pineBuf,
          bc,
          crownCenter,
          size,
          0.95,
          [pineTint[0] * ao, pineTint[1] * ao, pineTint[2] * ao],
          rng,
          0.22
        );
      }
    }
  }

  // Lush layered top leader spire
  for (const [dy, sz, asp] of [
    [-0.18, 1.05, 1.15],
    [0.12, 0.92, 1.35],
  ] as [number, number, number][]) {
    appendFoliageTuft(
      pineBuf,
      pTop.clone().add(new THREE.Vector3(0, dy * scale, 0)),
      crownCenter,
      sz * scale,
      asp,
      [pineTint[0] * 1.06, pineTint[1] * 1.08, pineTint[2] * 1.04],
      rng,
      0.0
    );
  }
}

function buildBirchTree(
  birchBuf: RawMeshBuffers,
  leafBuf: RawMeshBuffers,
  tx: number,
  baseY: number,
  tz: number,
  scale: number,
  rng: () => number
) {
  const stems = rng() > 0.42 ? 2 : 1;
  const crownCenter = new THREE.Vector3(tx, baseY + 3.6 * scale, tz);
  const birchTint: [number, number, number] = [1.0 + rng() * 0.14, 1.04 + rng() * 0.12, 0.78 + rng() * 0.12];

  for (let st = 0; st < stems; st++) {
    const spreadAng = st === 0 ? rng() * Math.PI * 2 : (st * Math.PI + (rng() - 0.5) * 0.8);
    const leanR = (stems === 2 ? 0.55 + rng() * 0.35 : 0.28) * scale;
    const h = (3.8 + rng() * 1.4) * scale;

    const p0 = new THREE.Vector3(tx, baseY - 0.08, tz);
    const p1 = new THREE.Vector3(tx + Math.cos(spreadAng) * leanR * 0.35, baseY + h * 0.38, tz + Math.sin(spreadAng) * leanR * 0.35);
    const p2 = new THREE.Vector3(tx + Math.cos(spreadAng) * leanR * 0.85, baseY + h * 0.75, tz + Math.sin(spreadAng) * leanR * 0.85);
    const pTop = new THREE.Vector3(tx + Math.cos(spreadAng) * leanR, baseY + h, tz + Math.sin(spreadAng) * leanR);

    appendTaperedBranch(birchBuf, [p0, p1, p2, pTop], 0.115 * scale, 0.025 * scale, 7, 6, 1.38, 3.8, 0.98);

    const twigs = 4;
    for (let w = 0; w < twigs; w++) {
      const f = 0.48 + (w / twigs) * 0.42;
      const basePt = p0.clone().lerp(pTop, f);
      const bAz = spreadAng + (w - 1.5) * 1.15 + (rng() - 0.5) * 0.4;
      const bReach = (0.75 + rng() * 0.45) * scale;
      const bEnd = new THREE.Vector3(
        basePt.x + Math.cos(bAz) * bReach,
        basePt.y + (0.65 + rng() * 0.65) * scale,
        basePt.z + Math.sin(bAz) * bReach
      );
      appendTaperedBranch(birchBuf, [basePt, bEnd], 0.032 * scale, 0.01 * scale, 3, 4, 1.0, 1.4, 0.94);

      for (let k = 0; k < 4; k++) {
        const tc = basePt.clone().lerp(bEnd, 0.55 + k * 0.16).add(
          new THREE.Vector3((rng() - 0.5) * 0.65 * scale, (rng() - 0.3) * 0.55 * scale, (rng() - 0.5) * 0.65 * scale)
        );
        const ao = 0.72 + 0.35 * f + 0.1 * rng();
        appendFoliageTuft(
          leafBuf,
          tc,
          crownCenter,
          (0.95 + rng() * 0.42) * scale,
          0.95,
          [birchTint[0] * ao, birchTint[1] * ao, birchTint[2] * ao],
          rng
        );
      }
    }
  }
}

function appendShrub(leafBuf: RawMeshBuffers, sx: number, baseY: number, sz: number, scale: number, rng: () => number) {
  const crownCenter = new THREE.Vector3(sx, baseY + 0.35 * scale, sz);
  const tint: [number, number, number] = [0.78 + rng() * 0.18, 0.88 + rng() * 0.16, 0.72 + rng() * 0.15];
  const clusters = 4;
  for (let i = 0; i < clusters; i++) {
    const a = (i / clusters) * Math.PI * 2 + rng() * 0.6;
    const r = (0.18 + rng() * 0.28) * scale;
    const tc = new THREE.Vector3(sx + Math.cos(a) * r, baseY + (0.34 + rng() * 0.25) * scale, sz + Math.sin(a) * r);
    appendFoliageTuft(leafBuf, tc, crownCenter, (0.78 + rng() * 0.32) * scale, 0.85, tint, rng);
  }
}

/**
 * Build the complete multi-species parkland forest perimeter outside the racing arena & helipad zone.
 */
export function buildParklandForest(
  textures: TextureBundle,
  sampleHeight?: (x: number, z: number) => number
): THREE.Group {
  const root = new THREE.Group();
  const rng = mulberry32(20261130);

  const barkBuf = createBuffers();
  const birchBuf = createBuffers();
  const leafBuf = createBuffers();
  const pineBuf = createBuffers();
  const groundShadows: [number, number, number, number][] = [];

  const candidateCount = 78;
  for (let i = 0; i < candidateCount; i++) {
    const baseAng = (i / candidateCount) * Math.PI * 2;
    const jitterAng = baseAng + (rng() - 0.5) * 0.08;
    const isInner = i % 2 === 0;
    const r = isInner ? 18.8 + rng() * 14.5 : 33.5 + rng() * 24.0;
    const tx = Math.cos(jitterAng) * r;
    const tz = Math.sin(jitterAng) * r;

    // Strictly preserve flying arena & sideline helipad/tent/camera corridor
    if (Math.abs(tx) < 15.2 && Math.abs(tz) < 15.2) continue;
    if (tx > -6.0 && tx < 10.2 && tz > 8.0 && tz < 17.5) continue;

    const scale = (isInner ? 0.88 : 1.02) + rng() * 0.36;
    const groundY = sampleHeight ? sampleHeight(tx, tz) : 0;
    groundShadows.push([tx, groundY, tz, 2.2 * scale]);

    const speciesPick = rng();
    if (speciesPick < 0.44) {
      buildOakTree(barkBuf, leafBuf, tx, groundY, tz, scale, rng);
    } else if (speciesPick < 0.78) {
      buildPineTree(barkBuf, pineBuf, tx, groundY, tz, scale, rng);
    } else {
      buildBirchTree(birchBuf, leafBuf, tx, groundY, tz, scale, rng);
    }

    if (rng() < 0.38) {
      const shAng = rng() * Math.PI * 2;
      const shDist = (0.7 + rng() * 0.8) * scale;
      const sx = tx + Math.cos(shAng) * shDist;
      const sz = tz + Math.sin(shAng) * shDist;
      const sy = sampleHeight ? sampleHeight(sx, sz) : groundY;
      appendShrub(leafBuf, sx, sy, sz, scale * 0.85, rng);
    }
  }

  const barkMat = new THREE.MeshStandardMaterial({
    map: textures.barkMap,
    bumpMap: textures.barkBump,
    bumpScale: 0.045,
    roughness: 0.92,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.75,
  });
  const barkMesh = new THREE.Mesh(finalizeMergedGeometry(barkBuf), barkMat);
  barkMesh.castShadow = true;
  barkMesh.receiveShadow = true;

  const birchMat = new THREE.MeshStandardMaterial({
    map: textures.birchBarkMap,
    bumpMap: textures.barkBump,
    bumpScale: 0.02,
    roughness: 0.86,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.85,
  });
  const birchMesh = new THREE.Mesh(finalizeMergedGeometry(birchBuf), birchMat);
  birchMesh.castShadow = true;
  birchMesh.receiveShadow = true;

  const leafMat = new THREE.MeshStandardMaterial({
    map: textures.broadleafClusterMap,
    alphaTest: 0.42,
    side: THREE.DoubleSide,
    roughness: 0.82,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.88,
  });
  const leafMesh = new THREE.Mesh(finalizeMergedGeometry(leafBuf), leafMat);
  leafMesh.castShadow = true;
  leafMesh.receiveShadow = true;

  const pineMat = new THREE.MeshStandardMaterial({
    map: textures.pineBoughMap,
    alphaTest: 0.4,
    side: THREE.DoubleSide,
    roughness: 0.84,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.82,
  });
  const pineMesh = new THREE.Mesh(finalizeMergedGeometry(pineBuf), pineMat);
  pineMesh.castShadow = true;
  pineMesh.receiveShadow = true;

  // Instanced soft ambient-occlusion discs grounding every tree trunk into the turf
  const shadowGeom = new THREE.PlaneGeometry(1, 1);
  shadowGeom.rotateX(-Math.PI / 2);
  const shadowMat = new THREE.MeshBasicMaterial({
    map: textures.contactShadowMap,
    transparent: true,
    opacity: 0.4,
    depthWrite: false,
  });
  const shadowInst = new THREE.InstancedMesh(shadowGeom, shadowMat, groundShadows.length);
  const dummy = new THREE.Object3D();
  groundShadows.forEach(([gx, gy, gz, rad], idx) => {
    dummy.position.set(gx, gy + 0.014, gz);
    dummy.scale.set(rad, 1, rad);
    dummy.updateMatrix();
    shadowInst.setMatrixAt(idx, dummy.matrix);
  });
  shadowInst.instanceMatrix.needsUpdate = true;

  root.add(barkMesh, birchMesh, leafMesh, pineMesh, shadowInst);
  return root;
}
