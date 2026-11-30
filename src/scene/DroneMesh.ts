/**
 * High-detail 5-inch True-X Carbon-Fiber FPV Racing Quadrotor Mesh (Daylight PBR Materials),
 * modeled to match docs/figures/drone_multiview_ortho.png and drone_hero_perspective.png.
 * Motor layout matches physics mixing identically (Three.js body frame: +X nose, +Y up, +Z right):
 *   M1 (FR): (+armX, 0, +armY), CCW spin (+Y)
 *   M2 (FL): (+armX, 0, -armY), CW  spin (-Y)
 *   M3 (RL): (-armX, 0, -armY), CCW spin (+Y)
 *   M4 (RR): (-armX, 0, +armY), CW  spin (-Y)
 */

import * as THREE from "three";
import type { TextureBundle } from "./ProceduralTextures";

interface RotorAssembly {
  hub: THREE.Group;
  blurDisc: THREE.Mesh;
  blurMat: THREE.MeshBasicMaterial;
  plume: THREE.Mesh;
  plumeMat: THREE.MeshBasicMaterial;
  spinDir: 1 | -1; // +1 = CCW around +Y, -1 = CW around +Y
  currentOmega: number;
}

/**
 * Loft a realistic swept, twisted 3D airfoil propeller blade along +X from root to tip (0.094 m).
 */
function createTwistedAirfoilBladeGeometry(spinDir: 1 | -1): THREE.BufferGeometry {
  const nSpan = 10;
  const nProf = 8;
  const positions: number[] = [];
  const indices: number[] = [];

  // Normalized closed airfoil ring around chord axis
  const profU = [-0.5, -0.35, -0.05, 0.35, 0.5, 0.32, -0.05, -0.36];
  const profV = [0.0, 0.42, 0.54, 0.3, 0.0, -0.22, -0.26, -0.22];

  for (let i = 0; i <= nSpan; i++) {
    const s = i / nSpan;
    const r = 0.0075 + s * (0.094 - 0.0075);
    // Racing bullnose-tapered chord profile (peaks mid-blade, crisp rounded tip)
    const chord =
      0.011 + 0.0105 * Math.sin(Math.pow(s, 0.72) * Math.PI * 0.92) - 0.0055 * Math.pow(s, 3.2);
    const thick = (0.0026 - 0.0017 * Math.pow(s, 0.8)) * (s > 0.92 ? 0.65 : 1.0);
    // Scimitar sweep along spin direction
    const sweepZ = -spinDir * (0.005 * Math.sin(s * Math.PI * 1.1) - 0.004 * s * s);
    // Aerodynamic washout pitch: steeper near hub (32 deg), flatter at tip (13 deg)
    const pitch = spinDir * (0.56 - 0.33 * Math.pow(s, 0.85));
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    for (let j = 0; j < nProf; j++) {
      const localChord = profU[j] * chord;
      const localThick = profV[j] * thick;
      const y = localChord * sp + localThick * cp;
      const z = sweepZ + localChord * cp - localThick * sp;
      positions.push(r, y, z);
    }
  }

  for (let i = 0; i < nSpan; i++) {
    const rowA = i * nProf;
    const rowB = (i + 1) * nProf;
    for (let j = 0; j < nProf; j++) {
      const jNext = (j + 1) % nProf;
      const a0 = rowA + j;
      const a1 = rowA + jNext;
      const b0 = rowB + j;
      const b1 = rowB + jNext;
      indices.push(a0, b0, a1, a1, b0, b1);
    }
  }

  // Cap root & tip
  const tipCenterIdx = positions.length / 3;
  positions.push(0.0942, 0, -spinDir * 0.001);
  const lastRow = nSpan * nProf;
  for (let j = 0; j < nProf; j++) {
    indices.push(lastRow + j, tipCenterIdx, lastRow + ((j + 1) % nProf));
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Add a small rounded rectangular cutout path centered at (cx, cy).
 */
function addRectCutout(shape: THREE.Shape, cx: number, cy: number, halfL: number, halfW: number) {
  const hole = new THREE.Path();
  hole.moveTo(cx - halfL, cy - halfW);
  hole.lineTo(cx + halfL, cy - halfW);
  hole.lineTo(cx + halfL, cy + halfW);
  hole.lineTo(cx - halfL, cy + halfW);
  hole.closePath();
  shape.holes.push(hole);
}

/**
 * Extrude a sculpted True-X carbon arm spanning from x=armStart to x=dist with two pierced truss slots.
 */
function createTrussArmGeometry(armStart: number, dist: number): THREE.ExtrudeGeometry {
  const s = new THREE.Shape();
  const mid = armStart + (dist - armStart) * 0.56;
  const tipPadR = 0.0185;
  s.moveTo(armStart, -0.013);
  s.lineTo(mid, -0.0088);
  s.lineTo(dist - 0.012, -0.0115);
  s.absarc(dist, 0, tipPadR, -Math.PI * 0.68, Math.PI * 0.68, false);
  s.lineTo(mid, 0.0088);
  s.lineTo(armStart, 0.013);
  s.closePath();

  const span = dist - armStart - 0.022;
  if (span > 0.055) {
    const slotLen = span * 0.34;
    addRectCutout(s, armStart + 0.014 + slotLen * 0.5, 0, slotLen * 0.5, 0.0031);
    addRectCutout(s, armStart + 0.024 + slotLen * 1.5, 0, slotLen * 0.5, 0.0026);
  }

  const g = new THREE.ExtrudeGeometry(s, {
    depth: 0.0054,
    bevelEnabled: true,
    bevelThickness: 0.0008,
    bevelSize: 0.0009,
    bevelSegments: 2,
  });
  g.rotateX(-Math.PI / 2);
  return g;
}

export class QuadrotorMesh {
  public readonly root: THREE.Group;
  public readonly fpvAnchor: THREE.Object3D;
  private readonly rotors: RotorAssembly[] = [];
  private readonly statusLedMat: THREE.MeshBasicMaterial;

  constructor(textures: TextureBundle, armX = 0.155, armY = 0.155) {
    this.root = new THREE.Group();

    // --- Shared Daylight PBR Materials aligned with Multi-View CAD Palette ---
    const carbonMat = new THREE.MeshPhysicalMaterial({
      map: textures.carbonMap,
      bumpMap: textures.carbonBump,
      bumpScale: 0.0024,
      roughness: 0.28,
      metalness: 0.25,
      clearcoat: 0.85,
      clearcoatRoughness: 0.15,
      envMapIntensity: 1.45,
    });

    const matteCarbonMat = new THREE.MeshStandardMaterial({
      map: textures.carbonMap,
      bumpMap: textures.carbonBump,
      bumpScale: 0.0022,
      roughness: 0.44,
      metalness: 0.2,
      envMapIntensity: 1.2,
    });

    const anodizedBlueMat = new THREE.MeshStandardMaterial({
      color: 0x1254c4,
      metalness: 0.86,
      roughness: 0.22,
      envMapIntensity: 1.5,
    });

    const tpuBlueMat = new THREE.MeshStandardMaterial({
      color: 0x1a5cd6,
      metalness: 0.05,
      roughness: 0.58,
      envMapIntensity: 1.0,
    });

    const tpuBlackMat = new THREE.MeshStandardMaterial({
      color: 0x161a22,
      metalness: 0.05,
      roughness: 0.72,
      envMapIntensity: 0.85,
    });

    const canopyMat = new THREE.MeshPhysicalMaterial({
      color: 0x1d2d4a,
      roughness: 0.34,
      metalness: 0.22,
      clearcoat: 0.55,
      clearcoatRoughness: 0.26,
      envMapIntensity: 1.35,
    });

    const titaniumMat = new THREE.MeshStandardMaterial({
      color: 0x6b7788,
      metalness: 0.9,
      roughness: 0.24,
      envMapIntensity: 1.45,
    });

    const steelMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      metalness: 0.92,
      roughness: 0.18,
      envMapIntensity: 1.5,
    });

    const copperMat = new THREE.MeshStandardMaterial({
      color: 0xd97336,
      metalness: 0.92,
      roughness: 0.22,
      envMapIntensity: 1.38,
    });

    const braidMat = new THREE.MeshStandardMaterial({
      color: 0x1b1f27,
      roughness: 0.8,
      metalness: 0.08,
    });

    const wireRedMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.48 });
    const wireBlackMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.52 });
    const xt60Mat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.35 });
    const crimsonMat = new THREE.MeshStandardMaterial({ color: 0xc81e3a, roughness: 0.34, metalness: 0.1 });

    this.statusLedMat = new THREE.MeshBasicMaterial({ color: 0x16d984 });

    // --- 1. Pierced Top, Bottom & Lower Clamp Carbon Plates ---
    const bottomShape = new THREE.Shape();
    bottomShape.moveTo(0.114, -0.025);
    bottomShape.lineTo(0.114, 0.025);
    bottomShape.lineTo(0.056, 0.043);
    bottomShape.lineTo(-0.072, 0.043);
    bottomShape.lineTo(-0.116, 0.026);
    bottomShape.lineTo(-0.116, -0.026);
    bottomShape.lineTo(-0.072, -0.043);
    bottomShape.lineTo(0.056, -0.043);
    bottomShape.closePath();
    addRectCutout(bottomShape, 0.045, 0, 0.013, 0.011);
    addRectCutout(bottomShape, 0.0, 0, 0.012, 0.014);
    addRectCutout(bottomShape, -0.064, 0, 0.014, 0.011);

    const bottomPlateGeom = new THREE.ExtrudeGeometry(bottomShape, {
      depth: 0.0042,
      bevelEnabled: true,
      bevelThickness: 0.0009,
      bevelSize: 0.001,
      bevelSegments: 2,
    });
    bottomPlateGeom.rotateX(-Math.PI / 2);
    const bottomPlate = new THREE.Mesh(bottomPlateGeom, carbonMat);
    bottomPlate.position.y = -0.008;
    bottomPlate.castShadow = true;
    this.root.add(bottomPlate);

    // Underside X-clamp plate + 8 recessed titanium bottom hex screws
    const clampShape = new THREE.Shape();
    clampShape.moveTo(0.055, -0.022);
    clampShape.lineTo(0.055, 0.022);
    clampShape.lineTo(0.024, 0.036);
    clampShape.lineTo(-0.045, 0.036);
    clampShape.lineTo(-0.068, 0.021);
    clampShape.lineTo(-0.068, -0.021);
    clampShape.lineTo(-0.045, -0.036);
    clampShape.lineTo(0.024, -0.036);
    clampShape.closePath();
    addRectCutout(clampShape, -0.008, 0, 0.014, 0.01);

    const clampGeom = new THREE.ExtrudeGeometry(clampShape, {
      depth: 0.0024,
      bevelEnabled: true,
      bevelThickness: 0.0005,
      bevelSize: 0.0006,
      bevelSegments: 1,
    });
    clampGeom.rotateX(-Math.PI / 2);
    const clampPlate = new THREE.Mesh(clampGeom, matteCarbonMat);
    clampPlate.position.y = -0.0115;
    this.root.add(clampPlate);

    const topShape = new THREE.Shape();
    topShape.moveTo(0.095, -0.022);
    topShape.lineTo(0.095, 0.022);
    topShape.lineTo(0.038, 0.036);
    topShape.lineTo(-0.075, 0.036);
    topShape.lineTo(-0.108, 0.022);
    topShape.lineTo(-0.108, -0.022);
    topShape.lineTo(-0.075, -0.036);
    topShape.lineTo(0.038, -0.036);
    topShape.closePath();
    addRectCutout(topShape, -0.066, 0, 0.011, 0.012);

    const topPlateGeom = new THREE.ExtrudeGeometry(topShape, {
      depth: 0.003,
      bevelEnabled: true,
      bevelThickness: 0.0008,
      bevelSize: 0.001,
      bevelSegments: 2,
    });
    topPlateGeom.rotateX(-Math.PI / 2);
    const topPlate = new THREE.Mesh(topPlateGeom, carbonMat);
    topPlate.position.y = 0.021;
    topPlate.castShadow = true;
    this.root.add(topPlate);

    // Anti-slip rubber LiPo battery pad on top deck
    const rubberPad = new THREE.Mesh(new THREE.BoxGeometry(0.078, 0.0022, 0.035), tpuBlackMat);
    rubberPad.position.set(-0.014, 0.0254, 0);
    this.root.add(rubberPad);

    // 8 Knurled Cobalt-Blue CNC Standoffs + Top/Bottom Stainless Hex Bolts
    const standoffGeom = new THREE.CylinderGeometry(0.0033, 0.0033, 0.027, 12);
    const knurlRingGeom = new THREE.TorusGeometry(0.0036, 0.0007, 6, 14);
    const screwGeom = new THREE.CylinderGeometry(0.0025, 0.0025, 0.002, 6);
    const standoffPos: [number, number][] = [
      [0.082, 0.0195],
      [0.082, -0.0195],
      [0.026, 0.031],
      [0.026, -0.031],
      [-0.048, 0.031],
      [-0.048, -0.031],
      [-0.095, 0.019],
      [-0.095, -0.019],
    ];
    for (const [sx, sz] of standoffPos) {
      const st = new THREE.Mesh(standoffGeom, anodizedBlueMat);
      st.position.set(sx, 0.007, sz);
      const ringTop = new THREE.Mesh(knurlRingGeom, anodizedBlueMat);
      ringTop.rotation.x = Math.PI / 2;
      ringTop.position.set(sx, 0.016, sz);
      const ringBot = ringTop.clone();
      ringBot.position.y = -0.0015;
      const scrTop = new THREE.Mesh(screwGeom, steelMat);
      scrTop.position.set(sx, 0.0252, sz);
      const scrBot = new THREE.Mesh(screwGeom, steelMat);
      scrBot.position.set(sx, -0.0108, sz);
      this.root.add(st, ringTop, ringBot, scrTop, scrBot);
    }

    // --- 2. Sculpted Aerodynamic Front Canopy Fairing (Side/Front Profile Bridge) ---
    const canopyShape = new THREE.Shape();
    canopyShape.moveTo(0.03, 0.0);
    canopyShape.lineTo(0.03, 0.019);
    canopyShape.quadraticCurveTo(0.068, 0.023, 0.105, 0.006);
    canopyShape.lineTo(0.105, 0.0);
    canopyShape.closePath();

    const canopyGeom = new THREE.ExtrudeGeometry(canopyShape, {
      depth: 0.038,
      bevelEnabled: true,
      bevelThickness: 0.004,
      bevelSize: 0.003,
      bevelSegments: 3,
    });
    canopyGeom.translate(0, 0.0225, -0.019);
    const canopy = new THREE.Mesh(canopyGeom, canopyMat);
    canopy.castShadow = true;
    this.root.add(canopy);

    // --- 3. Machined Truss-Cut Cobalt-Blue CNC Camera Cage + 18° Tilted FPV Cam ---
    const cageSideShape = new THREE.Shape();
    cageSideShape.moveTo(0.078, -0.005);
    cageSideShape.lineTo(0.114, -0.005);
    cageSideShape.quadraticCurveTo(0.118, 0.011, 0.108, 0.024);
    cageSideShape.lineTo(0.078, 0.022);
    cageSideShape.closePath();

    const triHole1 = new THREE.Path();
    triHole1.moveTo(0.084, 0.001);
    triHole1.lineTo(0.097, 0.001);
    triHole1.lineTo(0.084, 0.015);
    triHole1.closePath();
    cageSideShape.holes.push(triHole1);

    const triHole2 = new THREE.Path();
    triHole2.moveTo(0.089, 0.017);
    triHole2.lineTo(0.105, 0.003);
    triHole2.lineTo(0.104, 0.017);
    triHole2.closePath();
    cageSideShape.holes.push(triHole2);

    const cageSideGeom = new THREE.ExtrudeGeometry(cageSideShape, {
      depth: 0.0036,
      bevelEnabled: true,
      bevelThickness: 0.0005,
      bevelSize: 0.0005,
      bevelSegments: 1,
    });
    const cageL = new THREE.Mesh(cageSideGeom, anodizedBlueMat);
    cageL.position.set(0, 0.002, -0.019);
    const cageR = new THREE.Mesh(cageSideGeom, anodizedBlueMat);
    cageR.position.set(0, 0.002, 0.0154);

    const frontBraceTop = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.004, 0.036), anodizedBlueMat);
    frontBraceTop.position.set(0.107, 0.024, 0);
    const frontBraceBot = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.004, 0.036), anodizedBlueMat);
    frontBraceBot.position.set(0.11, -0.003, 0);
    this.root.add(cageL, cageR, frontBraceTop, frontBraceBot);

    // 18-degree upward-tilted Micro FPV Camera (+Z is body right -> +0.314 rad tilts nose up toward +Y)
    const camPivot = new THREE.Group();
    camPivot.position.set(0.097, 0.011, 0);
    camPivot.rotation.z = 0.314;

    const camBody = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.02, 0.021), tpuBlackMat);
    const camBezelRing = new THREE.Mesh(new THREE.CylinderGeometry(0.0102, 0.0106, 0.006, 18), anodizedBlueMat);
    camBezelRing.rotation.z = Math.PI / 2;
    camBezelRing.position.x = 0.011;

    const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.0082, 0.0088, 0.01, 18), titaniumMat);
    lensBarrel.rotation.z = Math.PI / 2;
    lensBarrel.position.x = 0.0165;

    const lensGlass = new THREE.Mesh(
      new THREE.SphereGeometry(0.0074, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.45),
      new THREE.MeshPhysicalMaterial({
        color: 0x0b4ea2,
        metalness: 0.15,
        roughness: 0.04,
        clearcoat: 1.0,
        reflectivity: 1.0,
        envMapIntensity: 1.9,
      })
    );
    lensGlass.rotation.z = -Math.PI / 2;
    lensGlass.position.x = 0.0195;

    camPivot.add(camBody, camBezelRing, lensBarrel, lensGlass);
    this.fpvAnchor = new THREE.Object3D();
    this.fpvAnchor.position.set(0.132, 0.022, 0);
    this.root.add(camPivot, this.fpvAnchor);

    // --- 4. Internal FC/ESC Stack + Heatsink + Low-ESR Cap + Rear LED Bar + XT60 Leads ---
    const pcbMat = new THREE.MeshStandardMaterial({ color: 0x0d2136, roughness: 0.34, metalness: 0.42 });
    const goldMat = new THREE.MeshStandardMaterial({ color: 0xd4a72c, roughness: 0.25, metalness: 0.9 });
    const esc = new THREE.Mesh(new THREE.BoxGeometry(0.048, 0.0036, 0.048), pcbMat);
    esc.position.set(0, 0.0005, 0);
    const fc = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.0034, 0.046), pcbMat);
    fc.position.set(0, 0.0105, 0);
    this.root.add(esc, fc);

    // Perimeter solder pads & finned silver heatsink on top of FC
    for (const sgnZ of [-1, 1]) {
      const pads = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.004, 0.0035), goldMat);
      pads.position.set(0, 0.001, sgnZ * 0.0225);
      this.root.add(pads);
    }
    const mcu = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.0035, 0.018), titaniumMat);
    mcu.position.set(0.002, 0.0138, 0);
    this.root.add(mcu);
    for (let f = -2; f <= 2; f++) {
      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.017, 0.0022, 0.0015), steelMat);
      fin.position.set(0.002, 0.016, f * 0.0034);
      this.root.add(fin);
    }

    // Rear cylindrical low-ESR filter capacitor (visible in Rear View)
    const capBody = new THREE.Mesh(new THREE.CylinderGeometry(0.0056, 0.0056, 0.018, 14), tpuBlackMat);
    capBody.rotation.z = Math.PI / 2;
    capBody.position.set(-0.088, 0.0035, 0.011);
    const capTip = new THREE.Mesh(new THREE.CylinderGeometry(0.0057, 0.0057, 0.003, 14), steelMat);
    capTip.rotation.z = Math.PI / 2;
    capTip.position.set(-0.097, 0.0035, 0.011);
    this.root.add(capBody, capTip);

    // Prominent Rear Telemetry LED Strip Bar (statusLedMat changes live: Green nominal, Amber CBF-QP, Flashing Red crash)
    const ledHousing = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.008, 0.038), tpuBlackMat);
    ledHousing.position.set(-0.105, 0.005, 0);
    const ledBar = new THREE.Mesh(new THREE.BoxGeometry(0.0065, 0.0052, 0.033), this.statusLedMat);
    ledBar.position.set(-0.1065, 0.005, 0);
    this.root.add(ledHousing, ledBar);

    // Angled Yellow XT60 Plug + Curved 12AWG Red/Black Leads
    const xt60 = new THREE.Mesh(new THREE.BoxGeometry(0.017, 0.01, 0.0155), xt60Mat);
    xt60.rotation.set(0, 0.15, 0.42);
    xt60.position.set(-0.114, 0.02, -0.014);
    this.root.add(xt60);

    const wireRedCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.056, 0.044, -0.005),
      new THREE.Vector3(-0.092, 0.046, -0.01),
      new THREE.Vector3(-0.108, 0.032, -0.013),
      new THREE.Vector3(-0.112, 0.021, -0.013),
      new THREE.Vector3(-0.068, 0.006, -0.012),
    ]);
    const wireBlackCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.056, 0.039, 0.004),
      new THREE.Vector3(-0.088, 0.036, -0.004),
      new THREE.Vector3(-0.106, 0.025, -0.012),
      new THREE.Vector3(-0.112, 0.017, -0.015),
      new THREE.Vector3(-0.068, 0.004, 0.01),
    ]);
    this.root.add(
      new THREE.Mesh(new THREE.TubeGeometry(wireRedCurve, 20, 0.0022, 8, false), wireRedMat),
      new THREE.Mesh(new THREE.TubeGeometry(wireBlackCurve, 20, 0.0022, 8, false), wireBlackMat)
    );

    // --- 5. Beveled 6S LiPo Racing Battery Pack + Textured Kevlar Strap & Steel Buckle ---
    const lipoShape = new THREE.Shape();
    lipoShape.moveTo(-0.041, -0.0125);
    lipoShape.lineTo(0.041, -0.0125);
    lipoShape.lineTo(0.043, -0.01);
    lipoShape.lineTo(0.043, 0.01);
    lipoShape.lineTo(0.041, 0.0125);
    lipoShape.lineTo(-0.041, 0.0125);
    lipoShape.lineTo(-0.043, 0.01);
    lipoShape.lineTo(-0.043, -0.01);
    lipoShape.closePath();

    const lipoMat = new THREE.MeshStandardMaterial({
      map: textures.lipoMap,
      roughness: 0.42,
      metalness: 0.25,
      envMapIntensity: 1.15,
    });
    const lipoCore = new THREE.Mesh(new THREE.BoxGeometry(0.086, 0.028, 0.039), lipoMat);
    lipoCore.position.set(-0.014, 0.0405, 0);
    lipoCore.castShadow = true;

    const strapMat = new THREE.MeshStandardMaterial({
      map: textures.kevlarStrapMap,
      roughness: 0.72,
      metalness: 0.05,
    });
    const strap = new THREE.Mesh(new THREE.BoxGeometry(0.019, 0.0335, 0.0428), strapMat);
    strap.position.set(-0.014, 0.0392, 0);
    const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.021, 0.009, 0.0032), steelMat);
    buckle.position.set(-0.014, 0.039, 0.0222);
    this.root.add(lipoCore, strap, buckle);

    // --- 6. Rear Raked TPU Tail Fin + Horizontal ELRS T-Antenna + Crimson 5.8 GHz Lollipop ---
    const tailShape = new THREE.Shape();
    tailShape.moveTo(0.0, 0.0);
    tailShape.lineTo(0.022, 0.0);
    tailShape.lineTo(0.008, 0.038);
    tailShape.lineTo(-0.004, 0.038);
    tailShape.closePath();
    const tailHole = new THREE.Path();
    tailHole.moveTo(0.004, 0.006);
    tailHole.lineTo(0.014, 0.006);
    tailHole.lineTo(0.006, 0.026);
    tailHole.lineTo(0.001, 0.026);
    tailHole.closePath();
    tailShape.holes.push(tailHole);

    const tailFinGeom = new THREE.ExtrudeGeometry(tailShape, {
      depth: 0.0048,
      bevelEnabled: true,
      bevelThickness: 0.0006,
      bevelSize: 0.0006,
      bevelSegments: 1,
    });
    tailFinGeom.rotateY(Math.PI);
    const tailFin = new THREE.Mesh(tailFinGeom, tpuBlackMat);
    tailFin.position.set(-0.088, 0.024, 0.0024);

    // Horizontal ELRS 2.4 GHz T-Antenna Bar mounted near top of tail fin
    const elrsBar = new THREE.Mesh(new THREE.CylinderGeometry(0.0022, 0.0022, 0.068, 10), tpuBlackMat);
    elrsBar.rotation.x = Math.PI / 2;
    elrsBar.position.set(-0.102, 0.056, 0);
    const elrsCapL = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.003, 0.007, 10), tpuBlackMat);
    elrsCapL.rotation.x = Math.PI / 2;
    elrsCapL.position.set(-0.102, 0.056, -0.033);
    const elrsCapR = elrsCapL.clone();
    elrsCapR.position.z = 0.033;
    this.root.add(tailFin, elrsBar, elrsCapL, elrsCapR);

    // Crimson 5.8 GHz Stubby Lollipop VTX Antenna with Brass SMA Nut
    const vtxGroup = new THREE.Group();
    vtxGroup.position.set(-0.103, 0.025, 0.004);
    vtxGroup.rotation.z = 0.48;
    const smaNut = new THREE.Mesh(new THREE.CylinderGeometry(0.0042, 0.0042, 0.007, 6), goldMat);
    smaNut.position.y = 0.0035;
    const vtxStem = new THREE.Mesh(new THREE.CylinderGeometry(0.0022, 0.0026, 0.034, 10), tpuBlackMat);
    vtxStem.position.y = 0.022;
    const vtxCap = new THREE.Mesh(new THREE.CylinderGeometry(0.0086, 0.0072, 0.0155, 16), crimsonMat);
    vtxCap.position.y = 0.044;
    const vtxRing = new THREE.Mesh(new THREE.TorusGeometry(0.0087, 0.001, 8, 18), steelMat);
    vtxRing.rotation.x = Math.PI / 2;
    vtxRing.position.y = 0.043;
    vtxGroup.add(smaNut, vtxStem, vtxCap, vtxRing);
    this.root.add(vtxGroup);

    // --- 7. Four Truss-Cut True-X Arms + TPU Skids/Bumpers + 2207 Open-Bell Motors + Twisted Props ---
    const motorConfigs: { pos: [number, number]; spin: 1 | -1; isFront: boolean }[] = [
      { pos: [armX, armY], spin: 1, isFront: true },
      { pos: [armX, -armY], spin: -1, isFront: true },
      { pos: [-armX, -armY], spin: 1, isFront: false },
      { pos: [-armX, armY], spin: -1, isFront: false },
    ];

    const armStartRadius = 0.04;
    const armDist = Math.hypot(armX, armY);
    const armGeom = createTrussArmGeometry(armStartRadius, armDist);

    // Cobalt-blue horseshoe bumper guard wrapping outer 210 deg of motor pad
    const guardShape = new THREE.Shape();
    guardShape.absarc(0, 0, 0.0245, -Math.PI * 0.62, Math.PI * 0.62, false);
    guardShape.absarc(0, 0, 0.0185, Math.PI * 0.62, -Math.PI * 0.62, true);
    guardShape.closePath();
    const guardGeom = new THREE.ExtrudeGeometry(guardShape, {
      depth: 0.008,
      bevelEnabled: true,
      bevelThickness: 0.0008,
      bevelSize: 0.0008,
      bevelSegments: 1,
    });
    guardGeom.rotateX(-Math.PI / 2);

    const bladeGeomCCW = createTwistedAirfoilBladeGeometry(1);
    const bladeGeomCW = createTwistedAirfoilBladeGeometry(-1);

    motorConfigs.forEach((cfg) => {
      const [mx, mz] = cfg.pos;
      const dist = Math.hypot(mx, mz);
      const angle = Math.atan2(mz, mx);

      const armGroup = new THREE.Group();
      armGroup.rotation.y = -angle;

      const armBar = new THREE.Mesh(armGeom, matteCarbonMat);
      armBar.position.y = -0.0056;
      armBar.castShadow = true;

      // Cobalt-blue outer bumper + matte-black chamfered TPU underside landing skid
      const guard = new THREE.Mesh(guardGeom, tpuBlueMat);
      guard.position.set(dist, -0.0085, 0);
      const skid = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.017, 0.007, 10), tpuBlackMat);
      skid.scale.set(1.25, 1.0, 0.88);
      skid.position.set(dist - 0.003, -0.0105, 0);

      // Braided motor wire sleeve clipped along arm edge + 2 blue heatshrink bands
      const wireCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(armStartRadius + 0.004, -0.001, 0.0055),
        new THREE.Vector3(dist * 0.56, -0.001, 0.0095),
        new THREE.Vector3(dist - 0.018, 0.0, 0.0045),
      ]);
      const wireSleeve = new THREE.Mesh(new THREE.TubeGeometry(wireCurve, 12, 0.0024, 8, false), braidMat);
      const tie1 = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.003, 0.004, 8), anodizedBlueMat);
      tie1.rotation.z = Math.PI / 2;
      tie1.position.set(armStartRadius + 0.038, -0.001, 0.0088);
      const tie2 = tie1.clone();
      tie2.position.x = dist - 0.045;

      // 4 underside stainless M3 motor mounting screws
      for (let b = 0; b < 4; b++) {
        const ba = (b * Math.PI) / 2 + Math.PI / 4;
        const mBolt = new THREE.Mesh(screwGeom, steelMat);
        mBolt.position.set(dist + 0.009 * Math.cos(ba), -0.0065, 0.009 * Math.sin(ba));
        armGroup.add(mBolt);
      }

      // Segmented under-arm glowing LED strip (orange-amber front, emerald rear)
      const ledMat = new THREE.MeshBasicMaterial({ color: cfg.isFront ? 0xff7020 : 0x10e890 });
      const ledChannel = new THREE.Mesh(new THREE.BoxGeometry(0.072, 0.002, 0.0075), tpuBlackMat);
      ledChannel.position.set(armStartRadius + 0.068, -0.0068, 0);
      armGroup.add(ledChannel);
      for (let seg = 0; seg < 5; seg++) {
        const segMesh = new THREE.Mesh(new THREE.BoxGeometry(0.01, 0.0024, 0.0055), ledMat);
        segMesh.position.set(armStartRadius + 0.04 + seg * 0.014, -0.0074, 0);
        armGroup.add(segMesh);
      }

      armGroup.add(armBar, guard, skid, wireSleeve, tie1, tie2);
      this.root.add(armGroup);

      // Stationary Open-Bell 2207 Stator + 12 Radial Copper Windings
      const motorBase = new THREE.Group();
      motorBase.position.set(mx, 0.0, mz);
      const statorBase = new THREE.Mesh(new THREE.CylinderGeometry(0.0156, 0.0165, 0.0038, 18), titaniumMat);
      statorBase.position.y = 0.0018;
      const statorCore = new THREE.Mesh(new THREE.CylinderGeometry(0.0082, 0.0082, 0.009, 14), tpuBlackMat);
      statorCore.position.y = 0.0072;
      motorBase.add(statorBase, statorCore);

      const coilGeom = new THREE.BoxGeometry(0.0048, 0.0078, 0.0024);
      for (let c = 0; c < 12; c++) {
        const ca = (c * Math.PI * 2) / 12;
        const coil = new THREE.Mesh(coilGeom, copperMat);
        coil.position.set(0.011 * Math.cos(ca), 0.0072, 0.011 * Math.sin(ca));
        coil.rotation.y = -ca;
        motorBase.add(coil);
      }
      this.root.add(motorBase);

      // Rotating Slotted Gunmetal Bell + Blue Crown + Lofted Twisted Tri-Blade Prop
      const hub = new THREE.Group();
      hub.position.set(mx, 0.0135, mz);

      const bellLowerRing = new THREE.Mesh(new THREE.TorusGeometry(0.0152, 0.0015, 8, 22), titaniumMat);
      bellLowerRing.rotation.x = Math.PI / 2;
      bellLowerRing.position.y = -0.0085;
      const bellUpperCrown = new THREE.Mesh(new THREE.TorusGeometry(0.0148, 0.0018, 8, 22), anodizedBlueMat);
      bellUpperCrown.rotation.x = Math.PI / 2;
      bellUpperCrown.position.y = 0.0005;
      const bellTopPlate = new THREE.Mesh(new THREE.CylinderGeometry(0.0138, 0.0148, 0.0022, 18), titaniumMat);
      bellTopPlate.position.y = 0.0012;
      hub.add(bellLowerRing, bellUpperCrown, bellTopPlate);

      const strutGeom = new THREE.BoxGeometry(0.0026, 0.0092, 0.0018);
      for (let st = 0; st < 6; st++) {
        const sa = (st * Math.PI * 2) / 6;
        const strut = new THREE.Mesh(strutGeom, titaniumMat);
        strut.position.set(0.015 * Math.cos(sa), -0.004, 0.015 * Math.sin(sa));
        strut.rotation.y = -sa;
        hub.add(strut);
      }

      // Polycarbonate Prop Hub + Flanged Cobalt-Blue Conical M5 Lock-Nut
      const propColor = cfg.isFront ? 0xff4d1a : 0x10c980;
      const bladeMat = new THREE.MeshPhysicalMaterial({
        color: propColor,
        transparent: true,
        opacity: 0.82,
        roughness: 0.14,
        metalness: 0.06,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
        side: THREE.DoubleSide,
        envMapIntensity: 1.45,
      });

      const propHubCollar = new THREE.Mesh(new THREE.CylinderGeometry(0.0076, 0.0082, 0.0056, 16), bladeMat);
      propHubCollar.position.y = 0.0045;
      const nutFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.0056, 0.0062, 0.0016, 12), anodizedBlueMat);
      nutFlange.position.y = 0.0076;
      const spinnerNut = new THREE.Mesh(new THREE.ConeGeometry(0.0042, 0.0068, 8), anodizedBlueMat);
      spinnerNut.position.y = 0.0112;
      hub.add(propHubCollar, nutFlange, spinnerNut);

      const chosenBladeGeom = cfg.spin === 1 ? bladeGeomCCW : bladeGeomCW;
      for (let b = 0; b < 3; b++) {
        const bladePivot = new THREE.Group();
        bladePivot.rotation.y = (b * Math.PI * 2) / 3;
        const bladeMesh = new THREE.Mesh(chosenBladeGeom, bladeMat);
        bladeMesh.position.y = 0.0045;
        bladePivot.add(bladeMesh);
        hub.add(bladePivot);
      }
      this.root.add(hub);

      // Camera-Shutter Motion-Blur Prop Disc softly tinted to blade hue
      const blurMat = new THREE.MeshBasicMaterial({
        map: textures.propBlurMap,
        color: cfg.isFront ? 0xffbfa3 : 0x9ef7d4,
        transparent: true,
        opacity: 0.24,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const blurDisc = new THREE.Mesh(new THREE.CircleGeometry(0.094, 28), blurMat);
      blurDisc.rotation.x = -Math.PI / 2;
      blurDisc.position.set(mx, 0.0185, mz);
      this.root.add(blurDisc);

      // Subtle daylight downwash airflow mist cone
      const plumeMat = new THREE.MeshBasicMaterial({
        color: 0xe2e8f0,
        transparent: true,
        opacity: 0.05,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const plumeGeom = new THREE.ConeGeometry(0.075, 0.22, 16, 1, true);
      plumeGeom.translate(0, -0.11, 0);
      const plume = new THREE.Mesh(plumeGeom, plumeMat);
      plume.position.set(mx, 0.008, mz);
      this.root.add(plume);

      this.rotors.push({
        hub,
        blurDisc,
        blurMat,
        plume,
        plumeMat,
        spinDir: cfg.spin,
        currentOmega: 35,
      });
    });
  }

  public updateFromTelemetry(
    dt: number,
    thrusts: readonly [number, number, number, number],
    fMin: number,
    fMax: number,
    qpIntervened: boolean,
    crashed = false
  ) {
    if (crashed) {
      this.statusLedMat.color.setHex(Math.floor(performance.now() / 160) % 2 === 0 ? 0xef4444 : 0x7f1d1d);
      for (let i = 0; i < 4; i++) {
        const r = this.rotors[i];
        r.currentOmega *= Math.exp(-5.2 * dt);
        r.hub.rotation.y += r.spinDir * r.currentOmega * dt;
        r.blurMat.opacity *= Math.exp(-8.0 * dt);
        r.plumeMat.opacity *= Math.exp(-10.0 * dt);
      }
      return;
    }

    this.statusLedMat.color.setHex(qpIntervened ? 0xf59e0b : 0x16d984);

    for (let i = 0; i < 4; i++) {
      const r = this.rotors[i];
      const f = thrusts[i];
      const normF = THREE.MathUtils.clamp((f - fMin) / Math.max(fMax - fMin, 0.1), 0.05, 1.0);

      r.currentOmega = 22 + 52 * Math.sqrt(normF);
      r.hub.rotation.y += r.spinDir * r.currentOmega * dt;

      r.blurMat.opacity = 0.14 + 0.32 * normF;

      r.plume.scale.set(0.85 + 0.25 * normF, 0.4 + 1.25 * normF, 0.85 + 0.25 * normF);
      r.plumeMat.opacity = 0.03 + 0.1 * normF;
    }
  }
}
