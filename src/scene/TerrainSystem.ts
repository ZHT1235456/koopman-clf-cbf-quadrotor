/**
 * Photorealistic outdoor airfield terrain & 3D instanced grass system:
 * - Sculpted multi-octave FBM + ridged-multifractal rolling hills & rocky distant mountain ring.
 * - Guaranteed flat (y = 0) racing arena core, curbs, helipad, and pit area.
 * - Slope/elevation biome vertex coloring (lush meadow -> warm hillside -> exposed slate rock -> alpine mist).
 * - Seamless mowed infield turf + ~3,800 instanced 3D crossed-blade volumetric grass tufts.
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

function hash2D(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x: number, z: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * valueNoise2D(x * freq, z * freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2.04;
  }
  return sum / norm;
}

function ridged2D(x: number, z: number, octaves = 4): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    const n = 1.0 - Math.abs(2.0 * valueNoise2D(x * freq, z * freq) - 1.0);
    sum += amp * (n * n);
    norm += amp;
    amp *= 0.5;
    freq *= 2.12;
  }
  return sum / norm;
}

/**
 * Evaluate continuous terrain height at world (x, z) in Three.js ground coordinates.
 * Strictly flat (0.0 m) across the entire racing arena, helipad, pit zone, and inner perimeter (r <= 21 m).
 */
export function sampleTerrainHeight(x: number, z: number): number {
  const r = Math.hypot(x, z);
  if (r <= 21.0) return 0.0;

  const foothillBlend = smoothstep(21.0, 56.0, r);
  const ridgeBlend = smoothstep(68.0, 145.0, r);
  const mountainBlend = smoothstep(135.0, 225.0, r);

  const lowRoll = (fbm2D(x * 0.018 + 7.3, z * 0.018 - 4.1, 4) - 0.18) * 11.5;
  const midRidges = Math.pow(ridged2D(x * 0.013 - 2.7, z * 0.013 + 9.4, 4), 1.35) * 24.0;
  const farPeaks =
    (0.55 + 0.45 * ridged2D(x * 0.0085 + 14.2, z * 0.0085 - 11.8, 4)) * 34.0 +
    fbm2D(x * 0.025 + 3.1, z * 0.025 + 6.7, 3) * 8.5;

  const h =
    foothillBlend * Math.max(0.0, lowRoll) +
    ridgeBlend * midRidges +
    mountainBlend * farPeaks;

  return Math.max(0.0, h);
}

/**
 * Build a compact 3-crossed-plane volumetric grass clump geometry with upward-biased normals
 * so tufts catch sky and sun light smoothly without flat dark edges.
 */
function createGrassClumpGeometry(): THREE.BufferGeometry {
  const pos: number[] = [];
  const norm: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];

  for (let p = 0; p < 3; p++) {
    const ang = (p * Math.PI) / 3;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const baseV = pos.length / 3;

    const hw = 0.5;
    // Slightly tilted outward top vertices for lush tufted silhouette
    pos.push(-hw * ca, 0.0, -hw * sa);
    pos.push(hw * ca, 0.0, hw * sa);
    pos.push(-hw * 1.12 * ca + 0.08 * sa, 1.0, -hw * 1.12 * sa - 0.08 * ca);
    pos.push(hw * 1.12 * ca + 0.08 * sa, 1.0, hw * 1.12 * sa - 0.08 * ca);

    for (let k = 0; k < 4; k++) norm.push(0.0, 1.0, 0.0);
    uv.push(0, 0, 1, 0, 0, 1, 1, 1);
    idx.push(baseV, baseV + 1, baseV + 2, baseV + 2, baseV + 1, baseV + 3);
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(norm, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}

/**
 * Build sculpted rolling parkland terrain + feathered infield turf + 3,800 instanced 3D grass tufts.
 */
export function buildPhotorealisticTerrain(textures: TextureBundle): THREE.Group {
  const root = new THREE.Group();
  const rng = mulberry32(20261131);

  // --- 1. Sculpted Continuous 520m x 520m Parkland Hills & Rocky Distant Mountain Ring ---
  const terrainGeom = new THREE.PlaneGeometry(520, 520, 196, 196);
  terrainGeom.rotateX(-Math.PI / 2);

  const posAttr = terrainGeom.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    posAttr.setY(i, sampleTerrainHeight(x, z) - 0.012);
  }
  terrainGeom.computeVertexNormals();

  const normAttr = terrainGeom.attributes.normal as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const cTmp = new THREE.Color();

  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);
    const ny = normAttr.getY(i);
    const r = Math.hypot(x, z);

    const moisture = fbm2D(x * 0.04 + 19.4, z * 0.04 - 8.2, 3);
    const dryPatch = smoothstep(0.56, 0.85, fbm2D(x * 0.06 - 5.1, z * 0.06 + 12.3, 3));

    // Base rich natural pasture greens (varied across macro patches so zero visible tiling)
    let cr = 0.84 + 0.14 * moisture + 0.14 * dryPatch;
    let cg = 0.92 + 0.12 * moisture + 0.06 * dryPatch;
    let cb = 0.72 + 0.1 * (1.0 - dryPatch);

    // Deeper lush woodland green on mid slopes (y = 2..18 m)
    const hillWeight = smoothstep(1.5, 16.0, y);
    cr = cr * (1 - 0.16 * hillWeight) + 0.56 * hillWeight * 0.16;
    cg = cg * (1 - 0.1 * hillWeight) + 0.78 * hillWeight * 0.1;
    cb = cb * (1 - 0.12 * hillWeight) + 0.52 * hillWeight * 0.12;

    // Exposed weathered slate/limestone rock on steep hillside cuts (ny < 0.89)
    const rockWeight = smoothstep(0.9, 0.74, ny) * smoothstep(2.5, 9.0, y);
    if (rockWeight > 0.001) {
      const rockShade = 0.68 + 0.2 * fbm2D(x * 0.12, z * 0.12, 2);
      cr = cr * (1 - rockWeight) + rockShade * 0.96 * rockWeight;
      cg = cg * (1 - rockWeight) + rockShade * 0.92 * rockWeight;
      cb = cb * (1 - rockWeight) + rockShade * 0.86 * rockWeight;
    }

    // Subtle cool alpine slate/pine tint on high distant mountain crests
    const alpineWeight = smoothstep(20.0, 56.0, y) * smoothstep(125.0, 225.0, r);
    cr = cr * (1 - 0.35 * alpineWeight) + 0.52 * (0.35 * alpineWeight);
    cg = cg * (1 - 0.28 * alpineWeight) + 0.68 * (0.28 * alpineWeight);
    cb = cb * (1 - 0.18 * alpineWeight) + 0.64 * (0.18 * alpineWeight);

    cTmp.setRGB(cr, cg, cb);
    colors[i * 3] = cTmp.r;
    colors[i * 3 + 1] = cTmp.g;
    colors[i * 3 + 2] = cTmp.b;
  }
  terrainGeom.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const meadowMat = new THREE.MeshStandardMaterial({
    map: textures.meadowMap,
    bumpMap: textures.meadowBump,
    bumpScale: 0.085,
    roughness: 0.95,
    metalness: 0.0,
    vertexColors: true,
    envMapIntensity: 0.82,
  });
  textures.meadowMap.repeat.set(36, 36);
  textures.meadowBump.repeat.set(48, 48);

  const terrainMesh = new THREE.Mesh(terrainGeom, meadowMat);
  terrainMesh.receiveShadow = true;
  root.add(terrainMesh);

  // --- 2. Mowed Racing Infield Turf (28.4m x 22.4m) with Soft Natural Perimeter Blending ---
  const infieldGeom = new THREE.PlaneGeometry(28.4, 22.4, 28, 22);
  infieldGeom.rotateX(-Math.PI / 2);
  const inPos = infieldGeom.attributes.position as THREE.BufferAttribute;
  const inCol = new Float32Array(inPos.count * 3);
  for (let i = 0; i < inPos.count; i++) {
    const ix = inPos.getX(i);
    const iz = inPos.getZ(i);
    const edgeDist = Math.max(Math.abs(ix) / 14.2, Math.abs(iz) / 11.2);
    const outerBlend = smoothstep(0.84, 1.0, edgeDist);
    const patch = fbm2D(ix * 0.22 + 5.1, iz * 0.22 - 3.4, 2);
    const baseG = 0.95 + 0.08 * patch;
    // Softly converge outer perimeter tint toward surrounding pasture so border never reads hard
    inCol[i * 3] = (0.94 + 0.08 * patch) * (1 - 0.1 * outerBlend) + 0.86 * (0.1 * outerBlend);
    inCol[i * 3 + 1] = baseG * (1 - 0.06 * outerBlend) + 0.92 * (0.06 * outerBlend);
    inCol[i * 3 + 2] = 0.92 * (1 - 0.16 * outerBlend) + 0.74 * (0.16 * outerBlend);
  }
  infieldGeom.setAttribute("color", new THREE.BufferAttribute(inCol, 3));

  const infieldMesh = new THREE.Mesh(
    infieldGeom,
    new THREE.MeshStandardMaterial({
      map: textures.grassMap,
      bumpMap: textures.grassBump,
      bumpScale: 0.028,
      roughness: 0.9,
      metalness: 0.0,
      vertexColors: true,
      envMapIntensity: 0.88,
    })
  );
  infieldMesh.receiveShadow = true;
  root.add(infieldMesh);

  // --- 3. 3D Volumetric Instanced Grass Blade Tufts (~3,800 Clumps across Infield & Meadow) ---
  const clumpGeom = createGrassClumpGeometry();
  const clumpMat = new THREE.MeshStandardMaterial({
    map: textures.grassTuftMap,
    alphaTest: 0.42,
    side: THREE.DoubleSide,
    roughness: 0.88,
    metalness: 0.0,
    envMapIntensity: 0.85,
  });

  const placements: { x: number; y: number; z: number; sx: number; sy: number; rot: number; tint: THREE.Color }[] = [];

  // A. ~1,350 Low Trimmed Grass Tufts concentrated along curbs & natural infield accents (clearing helipad/tent)
  for (let i = 0; i < 1350; i++) {
    let gx: number;
    let gz: number;
    if (i < 650) {
      // Cluster naturally along arena curb borders
      const side = i % 4;
      if (side < 2) {
        gx = (rng() - 0.5) * 27.6;
        gz = (side === 0 ? -1 : 1) * (9.2 + rng() * 1.9);
      } else {
        gx = (side === 2 ? -1 : 1) * (12.2 + rng() * 1.9);
        gz = (rng() - 0.5) * 21.6;
      }
    } else {
      gx = (rng() - 0.5) * 26.8;
      gz = (rng() - 0.5) * 20.6;
    }

    // Keep asphalt helipad & pit tent floor free of poking grass blades
    if (gx > -2.1 && gx < 2.1 && gz > 9.5 && gz < 13.7) continue;
    if (gx > 2.5 && gx < 6.4 && gz > 10.3 && gz < 14.0) continue;

    const h = 0.065 + rng() * 0.05;
    const w = 0.14 + rng() * 0.09;
    const tint = new THREE.Color().setRGB(1.02 + rng() * 0.22, 1.08 + rng() * 0.2, 0.92 + rng() * 0.16);
    placements.push({ x: gx, y: 0.0, z: gz, sx: w, sy: h, rot: rng() * Math.PI * 2, tint });
  }

  // B. ~2,450 Lush Taller Wild Meadow Tufts on outer meadow & foothills (r = 13.5 .. 48m)
  for (let i = 0; i < 2450; i++) {
    const ang = rng() * Math.PI * 2;
    const r = 13.6 + Math.pow(rng(), 0.72) * 34.0;
    const gx = Math.cos(ang) * r;
    const gz = Math.sin(ang) * r;
    if (Math.abs(gx) < 13.8 && Math.abs(gz) < 10.8) continue;
    if (gx > -2.2 && gx < 6.6 && gz > 9.4 && gz < 14.2) continue;

    const gy = sampleTerrainHeight(gx, gz) - 0.01;
    const h = 0.14 + rng() * 0.22;
    const w = 0.22 + rng() * 0.18;
    const warm = rng();
    const tint = new THREE.Color().setRGB(
      1.0 + warm * 0.26,
      1.06 + rng() * 0.22,
      0.86 + (1 - warm) * 0.18
    );
    placements.push({ x: gx, y: gy, z: gz, sx: w, sy: h, rot: rng() * Math.PI * 2, tint });
  }

  const grassInst = new THREE.InstancedMesh(clumpGeom, clumpMat, placements.length);
  grassInst.receiveShadow = true;
  const dummy = new THREE.Object3D();
  for (let i = 0; i < placements.length; i++) {
    const p = placements[i];
    dummy.position.set(p.x, p.y, p.z);
    dummy.rotation.set(0, p.rot, 0);
    dummy.scale.set(p.sx, p.sy, p.sx);
    dummy.updateMatrix();
    grassInst.setMatrixAt(i, dummy.matrix);
    grassInst.setColorAt(i, p.tint);
  }
  grassInst.instanceMatrix.needsUpdate = true;
  if (grassInst.instanceColor) grassInst.instanceColor.needsUpdate = true;
  root.add(grassInst);

  return root;
}
