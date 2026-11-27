/**
 * Exquisite True-X 5-inch Carbon-Fiber FPV Racing Quadrotor Mesh (Daylight PBR Materials).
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

export class QuadrotorMesh {
  public readonly root: THREE.Group;
  public readonly fpvAnchor: THREE.Object3D;
  private readonly rotors: RotorAssembly[] = [];
  private readonly statusLedMat: THREE.MeshBasicMaterial;

  constructor(textures: TextureBundle, armX = 0.155, armY = 0.155) {
    this.root = new THREE.Group();

    // --- Shared Daylight PBR Materials (inherits live PMREM scene.environment IBL) ---
    const carbonMat = new THREE.MeshPhysicalMaterial({
      map: textures.carbonMap,
      bumpMap: textures.carbonBump,
      bumpScale: 0.0022,
      roughness: 0.28,
      metalness: 0.25,
      clearcoat: 0.85,
      clearcoatRoughness: 0.14,
      envMapIntensity: 1.45,
    });

    const matteCarbonMat = new THREE.MeshStandardMaterial({
      map: textures.carbonMap,
      bumpMap: textures.carbonBump,
      bumpScale: 0.002,
      roughness: 0.42,
      metalness: 0.22,
      envMapIntensity: 1.2,
    });

    const anodizedBlueMat = new THREE.MeshStandardMaterial({
      color: 0x0284c7,
      metalness: 0.85,
      roughness: 0.2,
      envMapIntensity: 1.4,
    });

    const titaniumMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      metalness: 0.88,
      roughness: 0.24,
      envMapIntensity: 1.45,
    });

    const copperMat = new THREE.MeshStandardMaterial({
      color: 0xd97336,
      metalness: 0.92,
      roughness: 0.24,
      envMapIntensity: 1.35,
    });

    const batteryMat = new THREE.MeshStandardMaterial({
      color: 0x1e2430,
      metalness: 0.3,
      roughness: 0.4,
      envMapIntensity: 1.1,
    });

    const frontLedMat = new THREE.MeshBasicMaterial({ color: 0xff5722 });
    const rearLedMat = new THREE.MeshBasicMaterial({ color: 0x10b981 });
    this.statusLedMat = new THREE.MeshBasicMaterial({ color: 0x16a34a });

    // --- 1. Sculpted Main & Top Carbon Chassis Plates ---
    const bottomShape = new THREE.Shape();
    bottomShape.moveTo(0.115, -0.026);
    bottomShape.lineTo(0.115, 0.026);
    bottomShape.lineTo(0.052, 0.044);
    bottomShape.lineTo(-0.068, 0.044);
    bottomShape.lineTo(-0.115, 0.025);
    bottomShape.lineTo(-0.115, -0.025);
    bottomShape.lineTo(-0.068, -0.044);
    bottomShape.lineTo(0.052, -0.044);
    bottomShape.closePath();

    const plateGeom = new THREE.ExtrudeGeometry(bottomShape, {
      depth: 0.004,
      bevelEnabled: true,
      bevelThickness: 0.001,
      bevelSize: 0.0012,
      bevelSegments: 2,
    });
    plateGeom.rotateX(-Math.PI / 2);

    const bottomPlate = new THREE.Mesh(plateGeom, carbonMat);
    bottomPlate.position.y = -0.008;
    bottomPlate.castShadow = true;
    this.root.add(bottomPlate);

    const topShape = new THREE.Shape();
    topShape.moveTo(0.095, -0.023);
    topShape.lineTo(0.095, 0.023);
    topShape.lineTo(0.035, 0.036);
    topShape.lineTo(-0.075, 0.036);
    topShape.lineTo(-0.105, 0.021);
    topShape.lineTo(-0.105, -0.021);
    topShape.lineTo(-0.075, -0.036);
    topShape.lineTo(0.035, -0.036);
    topShape.closePath();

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

    // --- 2. 8 Knurled Anodized Standoffs & Stainless Hex Screws ---
    const standoffGeom = new THREE.CylinderGeometry(0.0032, 0.0032, 0.027, 10);
    const screwGeom = new THREE.CylinderGeometry(0.0024, 0.0024, 0.002, 6);
    const standoffPos: [number, number][] = [
      [0.082, 0.02],
      [0.082, -0.02],
      [0.025, 0.032],
      [0.025, -0.032],
      [-0.045, 0.032],
      [-0.045, -0.032],
      [-0.092, 0.019],
      [-0.092, -0.019],
    ];
    for (const [sx, sz] of standoffPos) {
      const st = new THREE.Mesh(standoffGeom, anodizedBlueMat);
      st.position.set(sx, 0.007, sz);
      this.root.add(st);

      const scr = new THREE.Mesh(screwGeom, titaniumMat);
      scr.position.set(sx, 0.025, sz);
      this.root.add(scr);
    }

    // --- 3. Center FC/ESC Stack + Capacitor + XT60 ---
    const pcbGeom = new THREE.BoxGeometry(0.048, 0.0035, 0.048);
    const pcbMat = new THREE.MeshStandardMaterial({ color: 0x0f2438, roughness: 0.35, metalness: 0.4 });
    const esc = new THREE.Mesh(pcbGeom, pcbMat);
    esc.position.set(0, 0.001, 0);
    const fc = new THREE.Mesh(pcbGeom, pcbMat);
    fc.position.set(0, 0.01, 0);
    this.root.add(esc, fc);

    const chip = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.002, 0.012), titaniumMat);
    chip.position.set(0.004, 0.0125, 0);
    const fcLed = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.002, 0.005), this.statusLedMat);
    fcLed.position.set(-0.014, 0.0125, 0.012);
    this.root.add(chip, fcLed);

    const xt60 = new THREE.Mesh(
      new THREE.BoxGeometry(0.018, 0.01, 0.016),
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.35 })
    );
    xt60.position.set(-0.072, 0.007, 0);
    const cap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0055, 0.0055, 0.018, 12),
      new THREE.MeshStandardMaterial({ color: 0x1e3a5f, roughness: 0.3, metalness: 0.5 })
    );
    cap.rotation.z = Math.PI / 2;
    cap.position.set(-0.048, 0.005, 0.016);
    this.root.add(xt60, cap);

    // --- 4. Top 6S LiPo Racing Battery Pack + High-Vis Label + Kevlar Strap ---
    const lipo = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.028, 0.039), batteryMat);
    lipo.position.set(-0.012, 0.039, 0);
    lipo.castShadow = true;
    const lipoLabel = new THREE.Mesh(
      new THREE.BoxGeometry(0.068, 0.003, 0.0405),
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.3, metalness: 0.2 })
    );
    lipoLabel.position.set(-0.012, 0.046, 0);
    const strap = new THREE.Mesh(
      new THREE.BoxGeometry(0.018, 0.032, 0.0425),
      new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.65 })
    );
    strap.position.set(-0.012, 0.038, 0);
    this.root.add(lipo, lipoLabel, strap);

    // --- 5. Front CNC FPV Camera Cage & Coated Sapphire Lens ---
    const camBracketL = new THREE.Mesh(new THREE.BoxGeometry(0.026, 0.028, 0.004), anodizedBlueMat);
    camBracketL.position.set(0.094, 0.01, -0.016);
    const camBracketR = camBracketL.clone();
    camBracketR.position.z = 0.016;

    const camBody = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.021, 0.022), titaniumMat);
    camBody.position.set(0.096, 0.01, 0);
    camBody.rotation.z = -0.22;

    const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.0085, 0.009, 0.014, 16), titaniumMat);
    lensBarrel.rotation.z = Math.PI / 2 - 0.22;
    lensBarrel.position.set(0.111, 0.0135, 0);

    const lensGlass = new THREE.Mesh(
      new THREE.SphereGeometry(0.0076, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.45),
      new THREE.MeshPhysicalMaterial({
        color: 0x0f5ca8,
        metalness: 0.15,
        roughness: 0.04,
        clearcoat: 1.0,
        reflectivity: 1.0,
        envMapIntensity: 1.8,
      })
    );
    lensGlass.rotation.z = -Math.PI / 2 - 0.22;
    lensGlass.position.set(0.116, 0.0145, 0);

    this.fpvAnchor = new THREE.Object3D();
    this.fpvAnchor.position.set(0.125, 0.02, 0);
    this.root.add(camBracketL, camBracketR, camBody, lensBarrel, lensGlass, this.fpvAnchor);

    // --- 6. Rear 5.8GHz Stubby Racing Antenna ---
    const antStem = new THREE.Mesh(new THREE.CylinderGeometry(0.0025, 0.003, 0.042, 10), titaniumMat);
    antStem.rotation.z = 0.52;
    antStem.position.set(-0.112, 0.036, 0);
    const antDome = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0085, 0.007, 0.016, 14),
      new THREE.MeshStandardMaterial({ color: 0xe11d48, roughness: 0.35 })
    );
    antDome.rotation.z = 0.52;
    antDome.position.set(-0.124, 0.058, 0);
    const antRing = new THREE.Mesh(new THREE.TorusGeometry(0.0086, 0.0012, 8, 16), titaniumMat);
    antRing.rotation.x = Math.PI / 2;
    antRing.rotation.y = -0.52;
    antRing.position.set(-0.124, 0.058, 0);
    this.root.add(antStem, antDome, antRing);

    // --- 7. Four True-X Carbon Arms + 2207 Motors + Mirrored CW/CCW Tri-Blade Props ---
    const motorConfigs: { pos: [number, number]; spin: 1 | -1; isFront: boolean }[] = [
      { pos: [armX, armY], spin: 1, isFront: true },
      { pos: [armX, -armY], spin: -1, isFront: true },
      { pos: [-armX, -armY], spin: 1, isFront: false },
      { pos: [-armX, armY], spin: -1, isFront: false },
    ];

    const armStartRadius = 0.042;
    motorConfigs.forEach((cfg) => {
      const [mx, mz] = cfg.pos;
      const dist = Math.hypot(mx, mz);
      const armLen = dist - armStartRadius;
      const angle = Math.atan2(mz, mx);

      const armGroup = new THREE.Group();
      armGroup.rotation.y = -angle;
      const armBar = new THREE.Mesh(new THREE.BoxGeometry(armLen, 0.0058, 0.017), matteCarbonMat);
      armBar.position.set(armStartRadius + armLen * 0.5, -0.003, 0);
      armBar.castShadow = true;

      const ledStrip = new THREE.Mesh(
        new THREE.BoxGeometry(armLen * 0.58, 0.0022, 0.007),
        cfg.isFront ? frontLedMat : rearLedMat
      );
      ledStrip.position.set(armStartRadius + armLen * 0.54, -0.0065, 0);

      const mountDisc = new THREE.Mesh(new THREE.CylinderGeometry(0.019, 0.021, 0.006, 18), matteCarbonMat);
      mountDisc.position.set(dist, -0.003, 0);
      armGroup.add(armBar, ledStrip, mountDisc);
      this.root.add(armGroup);

      // Motor Stator Base + Copper Windings (stationary)
      const motorBase = new THREE.Group();
      motorBase.position.set(mx, 0.001, mz);

      const statorPlate = new THREE.Mesh(new THREE.CylinderGeometry(0.0155, 0.0165, 0.004, 16), titaniumMat);
      statorPlate.position.y = 0.002;
      const windings = new THREE.Mesh(new THREE.CylinderGeometry(0.0128, 0.0128, 0.009, 14), copperMat);
      windings.position.y = 0.008;
      motorBase.add(statorPlate, windings);
      this.root.add(motorBase);

      // Rotating Machined Bell + M5 Prop Nut + 3 Swept Airfoil Blades
      const hub = new THREE.Group();
      hub.position.set(mx, 0.013, mz);

      const bell = new THREE.Mesh(new THREE.CylinderGeometry(0.0155, 0.0155, 0.01, 18), titaniumMat);
      bell.position.y = -0.002;
      const bellRim = new THREE.Mesh(new THREE.TorusGeometry(0.0155, 0.0014, 8, 20), anodizedBlueMat);
      bellRim.rotation.x = Math.PI / 2;
      bellRim.position.y = 0.0028;

      const spinnerNut = new THREE.Mesh(new THREE.ConeGeometry(0.0042, 0.007, 8), anodizedBlueMat);
      spinnerNut.position.y = 0.0075;
      hub.add(bell, bellRim, spinnerNut);

      // Sculpted Tri-Blade Prop (front orange-red, rear emerald-green for real FPV orientation)
      const bladeShape = new THREE.Shape();
      bladeShape.moveTo(0.004, -0.005);
      bladeShape.quadraticCurveTo(0.042, -0.014, 0.088, -0.004);
      bladeShape.quadraticCurveTo(0.095, 0.0, 0.086, 0.006);
      bladeShape.quadraticCurveTo(0.042, 0.012, 0.004, 0.005);
      bladeShape.closePath();

      const bladeGeom = new THREE.ExtrudeGeometry(bladeShape, {
        depth: 0.0014,
        bevelEnabled: true,
        bevelThickness: 0.0004,
        bevelSize: 0.0004,
        bevelSegments: 1,
      });
      bladeGeom.rotateX(-Math.PI / 2);

      const bladeMat = new THREE.MeshPhysicalMaterial({
        color: cfg.isFront ? 0xff5722 : 0x10b981,
        transparent: true,
        opacity: 0.9,
        roughness: 0.16,
        metalness: 0.08,
        clearcoat: 0.85,
        envMapIntensity: 1.4,
      });

      for (let b = 0; b < 3; b++) {
        const bladePivot = new THREE.Group();
        bladePivot.rotation.y = (b * Math.PI * 2) / 3;
        const bladeMesh = new THREE.Mesh(bladeGeom, bladeMat);
        bladeMesh.rotation.x = cfg.spin * 0.28;
        bladeMesh.position.y = 0.003;
        bladePivot.add(bladeMesh);
        hub.add(bladePivot);
      }
      this.root.add(hub);

      // Realistic camera-shutter motion-blur prop disc (NormalBlending)
      const blurMat = new THREE.MeshBasicMaterial({
        map: textures.propBlurMap,
        color: 0xffffff,
        transparent: true,
        opacity: 0.25,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const blurDisc = new THREE.Mesh(new THREE.CircleGeometry(0.094, 28), blurMat);
      blurDisc.rotation.x = -Math.PI / 2;
      blurDisc.position.set(mx, 0.017, mz);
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

    this.statusLedMat.color.setHex(qpIntervened ? 0xd97706 : 0x16a34a);

    for (let i = 0; i < 4; i++) {
      const r = this.rotors[i];
      const f = thrusts[i];
      const normF = THREE.MathUtils.clamp((f - fMin) / Math.max(fMax - fMin, 0.1), 0.05, 1.0);

      r.currentOmega = 22 + 52 * Math.sqrt(normF);
      r.hub.rotation.y += r.spinDir * r.currentOmega * dt;

      r.blurMat.opacity = 0.16 + 0.34 * normF;

      r.plume.scale.set(0.85 + 0.25 * normF, 0.4 + 1.25 * normF, 0.85 + 0.25 * normF);
      r.plumeMat.opacity = 0.03 + 0.1 * normF;
    }
  }
}
