/**
 * Realistic FAI / MultiGP outdoor inflatable FPV racing air-gates, dual ground supports with
 * ballast sandbags, striped air-pylons, daylight CBF safety funnels, and pass burst sparks.
 */

import * as THREE from "three";
import { physPosToThree } from "../math/linalg";
import type { GateSpec, ObstaclePylon, TrackSpec } from "../sim/types";
import type { TextureBundle } from "./ProceduralTextures";

interface GateVisual {
  group: THREE.Group;
  isRect: boolean;
  innerRingMat: THREE.MeshBasicMaterial;
  funnelMesh: THREE.LineSegments;
  funnelMat: THREE.LineBasicMaterial;
  reticle: THREE.Object3D;
  reticleMat: THREE.MeshBasicMaterial;
  flashTimer: number;
}

interface BurstParticle {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  life: number;
  maxLife: number;
  gravity: number;
  spin: number;
  grow?: number;
}

export class GateSystem {
  public readonly root: THREE.Group;
  private readonly textures: TextureBundle;
  private readonly gatesGroup: THREE.Group;
  private readonly obstaclesGroup: THREE.Group;
  private readonly burstGroup: THREE.Group;
  private gateVisuals: GateVisual[] = [];
  private bursts: BurstParticle[] = [];

  constructor(textures: TextureBundle) {
    this.textures = textures;
    this.root = new THREE.Group();
    this.gatesGroup = new THREE.Group();
    this.obstaclesGroup = new THREE.Group();
    this.burstGroup = new THREE.Group();
    this.root.add(this.gatesGroup, this.obstaclesGroup, this.burstGroup);
  }

  public buildForTrack(track: TrackSpec) {
    this.clearGroup(this.gatesGroup);
    this.clearGroup(this.obstaclesGroup);
    this.gateVisuals = [];

    for (const g of track.gates) {
      const gv = this.createGateVisual(g);
      this.gatesGroup.add(gv.group);
      this.gateVisuals.push(gv);
    }

    for (const obs of track.obstacles) {
      this.obstaclesGroup.add(this.createPylonVisual(obs));
    }
  }

  public setShowFunnels(show: boolean) {
    for (const g of this.gateVisuals) {
      g.funnelMesh.visible = show;
    }
  }

  public setShowObstacles(show: boolean) {
    this.obstaclesGroup.visible = show;
  }

  public triggerGatePass(gateIndex: number) {
    const gv = this.gateVisuals[gateIndex];
    if (!gv) return;
    gv.flashTimer = 0.85;

    const origin = gv.group.position;
    const sparkGeom = new THREE.OctahedronGeometry(0.05, 0);
    for (let i = 0; i < 16; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? 0x16a34a : 0xf59e0b,
        transparent: true,
        opacity: 1.0,
      });
      const m = new THREE.Mesh(sparkGeom, mat);
      m.position.copy(origin);
      const theta = (i / 16) * Math.PI * 2;
      const speed = 2.4 + Math.random() * 1.8;
      const vel = new THREE.Vector3(
        Math.cos(theta) * speed,
        Math.sin(theta) * speed * 0.75 + 0.6,
        Math.sin(theta * 2) * 1.4
      );
      this.burstGroup.add(m);
      this.bursts.push({ mesh: m, vel, life: 0.75, maxLife: 0.75, gravity: 0, spin: 4 });
    }
  }

  public triggerCrashBurst(physPos: [number, number, number], impactSpeed: number) {
    const [tx, ty, tz] = physPosToThree(physPos[0], physPos[1], physPos[2]);
    const origin = new THREE.Vector3(tx, Math.max(ty, 0.06), tz);
    const sparkGeom = new THREE.OctahedronGeometry(0.036, 0);
    const shardGeom = new THREE.BoxGeometry(0.055, 0.012, 0.022);
    const smokeGeom = new THREE.DodecahedronGeometry(0.11, 1);

    const speedBoost = 1.6 + Math.min(impactSpeed * 0.45, 3.2);

    // 16 bright impact sparks + carbon shards
    for (let i = 0; i < 16; i++) {
      const isSpark = i < 10;
      const mat = new THREE.MeshBasicMaterial({
        color: isSpark ? (i % 2 === 0 ? 0xf97316 : 0xfacc15) : 0x1e293b,
        transparent: true,
        opacity: 1.0,
      });
      const m = new THREE.Mesh(isSpark ? sparkGeom : shardGeom, mat);
      m.position.copy(origin);
      const theta = (i / 16) * Math.PI * 2 + Math.random() * 0.3;
      const horiz = (0.7 + Math.random() * 1.1) * speedBoost;
      const vel = new THREE.Vector3(
        Math.cos(theta) * horiz,
        (0.8 + Math.random() * 1.4) * speedBoost * 0.65,
        Math.sin(theta) * horiz
      );
      this.burstGroup.add(m);
      this.bursts.push({
        mesh: m,
        vel,
        life: 1.25,
        maxLife: 1.25,
        gravity: 9.8,
        spin: 12,
      });
    }

    // 10 soft dust/smoke puffs rising gently
    for (let i = 0; i < 10; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: i % 2 === 0 ? 0x94a3b8 : 0xcbd5e1,
        transparent: true,
        opacity: 0.55,
      });
      const m = new THREE.Mesh(smokeGeom, mat);
      m.position.copy(origin).add(
        new THREE.Vector3((Math.random() - 0.5) * 0.25, Math.random() * 0.15, (Math.random() - 0.5) * 0.25)
      );
      const vel = new THREE.Vector3(
        (Math.random() - 0.5) * 1.3,
        0.5 + Math.random() * 0.9,
        (Math.random() - 0.5) * 1.3
      );
      this.burstGroup.add(m);
      this.bursts.push({
        mesh: m,
        vel,
        life: 1.7,
        maxLife: 1.7,
        gravity: -0.4,
        spin: 1.5,
        grow: 1.6,
      });
    }
  }

  public update(dt: number, elapsed: number, nextGateIdx: number) {
    const pulse = 0.5 + 0.5 * Math.sin(elapsed * 5.2);

    this.gateVisuals.forEach((gv, idx) => {
      const isNext = idx === nextGateIdx;
      const isAfter = idx === (nextGateIdx + 1) % this.gateVisuals.length;

      if (gv.flashTimer > 0) {
        gv.flashTimer = Math.max(0, gv.flashTimer - dt);
        gv.innerRingMat.color.setHex(0x00c853);
      } else if (isNext) {
        // Pulsing daylight racing orange-gold
        gv.innerRingMat.color.setRGB(1.0, 0.42 + 0.3 * pulse, 0.02);
        gv.reticle.visible = true;
        if (!gv.isRect) gv.reticle.rotation.z = elapsed * 1.3;
        gv.reticleMat.opacity = 0.45 + 0.3 * pulse;
        gv.funnelMat.opacity = 0.28 + 0.14 * pulse;
        gv.funnelMat.color.setHex(0x0284c7);
      } else if (isAfter) {
        gv.innerRingMat.color.setHex(0x38bdf8);
        gv.reticle.visible = false;
        gv.funnelMat.opacity = 0.14;
        gv.funnelMat.color.setHex(0x0369a1);
      } else {
        gv.innerRingMat.color.setHex(0xe2e8f0);
        gv.reticle.visible = false;
        gv.funnelMat.opacity = 0.08;
        gv.funnelMat.color.setHex(0x64748b);
      }
    });

    for (let i = this.bursts.length - 1; i >= 0; i--) {
      const b = this.bursts[i];
      b.life -= dt;
      if (b.life <= 0) {
        this.burstGroup.remove(b.mesh);
        (b.mesh.material as THREE.Material).dispose();
        this.bursts.splice(i, 1);
      } else {
        b.vel.y -= b.gravity * dt;
        b.mesh.position.addScaledVector(b.vel, dt);
        if (b.mesh.position.y < 0.03) {
          b.mesh.position.y = 0.03;
          b.vel.y = Math.abs(b.vel.y) * 0.32;
          b.vel.x *= 0.7;
          b.vel.z *= 0.7;
        }
        b.mesh.rotation.x += b.spin * dt;
        b.mesh.rotation.y += b.spin * 0.7 * dt;
        const frac = b.life / b.maxLife;
        if (b.grow) {
          b.mesh.scale.setScalar(1 + (1 - frac) * b.grow);
          (b.mesh.material as THREE.MeshBasicMaterial).opacity = 0.55 * frac;
        } else {
          b.mesh.scale.setScalar(frac);
          (b.mesh.material as THREE.MeshBasicMaterial).opacity = frac;
        }
      }
    }
  }

  private createGateVisual(gate: GateSpec): GateVisual {
    const group = new THREE.Group();
    const [gx, gy, gz] = physPosToThree(gate.center[0], gate.center[1], gate.center[2]);
    group.position.set(gx, gy, gz);

    const nThree = new THREE.Vector3(...physPosToThree(gate.normal[0], gate.normal[1], gate.normal[2])).normalize();
    const uThree = new THREE.Vector3(...physPosToThree(gate.up[0], gate.up[1], gate.up[2])).normalize();
    // Strict right-handed basis (det = +1) matching uThree x nThree
    const rThree = new THREE.Vector3().crossVectors(uThree, nThree).normalize();
    const basis = new THREE.Matrix4().makeBasis(rThree, uThree, nThree);
    group.quaternion.setFromRotationMatrix(basis);

    if (gate.shape === "rect") {
      return this.createRectGateVisual(gate, group);
    }

    // 1. Realistic Inflatable Motorsport Air-Gate Arch (ripstop nylon/PVC texture + seam bump)
    const archMat = new THREE.MeshStandardMaterial({
      map: gate.id === 1 ? this.textures.gateStartMap : this.textures.gateFabricMap,
      bumpMap: this.textures.fabricBump,
      bumpScale: 0.004,
      roughness: 0.42,
      metalness: 0.05,
    });
    const arch = new THREE.Mesh(new THREE.TorusGeometry(gate.radius + 0.14, 0.13, 20, 56), archMat);
    arch.castShadow = true;
    arch.receiveShadow = true;
    group.add(arch);

    // 2. Inner High-Visibility Daylight LED Strip marking gate aperture
    const innerRingMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0 });
    const innerRing = new THREE.Mesh(
      new THREE.TorusGeometry(gate.radius - 0.004, 0.022, 10, 48),
      innerRingMat
    );
    group.add(innerRing);

    // 3. Target Reticle inside active gate
    const reticleMat = new THREE.MeshBasicMaterial({
      color: 0xff6d00,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
    });
    const reticle = new THREE.Mesh(
      new THREE.RingGeometry(gate.safeRadius - 0.03, gate.safeRadius, 32, 1),
      reticleMat
    );
    group.add(reticle);

    // 4. Dual Aluminum Support Legs + Steel Baseplates + Ballast Sandbags on Ground (world Y = 0)
    const legMat = new THREE.MeshStandardMaterial({ color: 0xdbe4ee, metalness: 0.6, roughness: 0.35 });
    const baseMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.7, roughness: 0.5 });
    const sandbagMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.85, metalness: 0.0 });
    const invQ = group.quaternion.clone().invert();
    const worldDownLocal = new THREE.Vector3(0, -1, 0).applyQuaternion(invQ);

    for (const side of [-1, 1]) {
      const localShoulder = new THREE.Vector3(side * (gate.radius + 0.08), 0, 0);
      const worldShoulder = localShoulder.clone().applyQuaternion(group.quaternion).add(group.position);
      const legH = Math.max(worldShoulder.y - 0.02, 0.1);
      const midLocal = localShoulder.clone().addScaledVector(worldDownLocal, legH * 0.5);

      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.044, legH, 12), legMat);
      leg.position.copy(midLocal);
      leg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), worldDownLocal);
      leg.castShadow = true;
      group.add(leg);

      // Baseplate & ballast bag positioned horizontally on turf
      const worldBaseLocal = localShoulder.clone().addScaledVector(worldDownLocal, worldShoulder.y - 0.015);
      const baseHolder = new THREE.Group();
      baseHolder.position.copy(worldBaseLocal);
      baseHolder.quaternion.copy(invQ);

      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.03, 0.36), baseMat);
      plate.receiveShadow = true;
      const bag = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.08, 0.16), sandbagMat);
      bag.position.set(0, 0.045, 0.08);
      bag.castShadow = true;
      baseHolder.add(plate, bag);
      group.add(baseHolder);
    }

    // 5. Motorsport Number Placard + Dual Racing Pennant Flags on Top of Arch
    const badgeGroup = this.createBadgeGroup(
      gate.id,
      gate.id === 1 ? "START / FINISH" : "FPV AIR GATE",
      gate.id === 1 ? "#111827" : "#e11d48",
      gate.radius + 0.42,
      legMat,
      baseMat
    );
    group.add(badgeGroup);

    // Small left/right racing pennant flags
    const flagMat = new THREE.MeshStandardMaterial({
      color: gate.id === 1 ? 0xeab308 : 0x0284c7,
      roughness: 0.5,
      side: THREE.DoubleSide,
    });
    for (const side of [-1, 1]) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.34, 8), legMat);
      pole.position.set(side * 0.44, gate.radius + 0.38, 0);
      const pennant = new THREE.Mesh(new THREE.PlaneGeometry(0.18, 0.11), flagMat);
      pennant.position.set(side * 0.53, gate.radius + 0.49, 0);
      group.add(pole, pennant);
    }

    // 6. Daylight CBF Funnel Wireframe (deep cobalt for high contrast over grass & sky)
    const funnelPts: THREE.Vector3[] = [];
    const axialSlices = [-1.25, -0.8, -0.4, 0.0, 0.2];
    const segs = 24;
    for (let s = 0; s < axialSlices.length; s++) {
      const z = axialSlices[s];
      const rad = gate.safeRadius + 0.65 * z * z;
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        funnelPts.push(
          new THREE.Vector3(Math.cos(a0) * rad, Math.sin(a0) * rad, z),
          new THREE.Vector3(Math.cos(a1) * rad, Math.sin(a1) * rad, z)
        );
      }
      if (s < axialSlices.length - 1) {
        const zNext = axialSlices[s + 1];
        const radNext = gate.safeRadius + 0.65 * zNext * zNext;
        for (let i = 0; i < segs; i += 4) {
          const a = (i / segs) * Math.PI * 2;
          funnelPts.push(
            new THREE.Vector3(Math.cos(a) * rad, Math.sin(a) * rad, z),
            new THREE.Vector3(Math.cos(a) * radNext, Math.sin(a) * radNext, zNext)
          );
        }
      }
    }
    const funnelGeom = new THREE.BufferGeometry().setFromPoints(funnelPts);
    const funnelMat = new THREE.LineBasicMaterial({
      color: 0x0284c7,
      transparent: true,
      opacity: 0.22,
    });
    const funnelMesh = new THREE.LineSegments(funnelGeom, funnelMat);
    group.add(funnelMesh);

    return {
      group,
      isRect: false,
      innerRingMat,
      funnelMesh,
      funnelMat,
      reticle,
      reticleMat,
      flashTimer: 0,
    };
  }

  private createRectGateVisual(gate: GateSpec, group: THREE.Group): GateVisual {
    const hw = gate.halfWidth;
    const hh = gate.halfHeight;
    const rTube = 0.095;

    const frameMat = new THREE.MeshStandardMaterial({
      map: this.textures.gateRectMap,
      bumpMap: this.textures.fabricBump,
      bumpScale: 0.004,
      roughness: 0.4,
      metalness: 0.06,
    });

    // 1. 4 Tilted Rectangular Inflatable/Composite Tubes + 4 Molded Corner Elbows
    const horizLen = 2 * (hw + rTube);
    const vertLen = 2 * (hh + rTube);
    for (const side of [-1, 1]) {
      const hBar = new THREE.Mesh(new THREE.CylinderGeometry(rTube, rTube, horizLen, 16), frameMat);
      hBar.rotation.z = Math.PI / 2;
      hBar.position.set(0, side * (hh + rTube), 0);
      hBar.castShadow = true;
      hBar.receiveShadow = true;

      const vBar = new THREE.Mesh(new THREE.CylinderGeometry(rTube, rTube, vertLen, 16), frameMat);
      vBar.position.set(side * (hw + rTube), 0, 0);
      vBar.castShadow = true;
      vBar.receiveShadow = true;
      group.add(hBar, vBar);
    }
    const cornerGeom = new THREE.SphereGeometry(rTube * 1.06, 14, 12);
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const elbow = new THREE.Mesh(cornerGeom, frameMat);
        elbow.position.set(sx * (hw + rTube), sy * (hh + rTube), 0);
        elbow.castShadow = true;
        group.add(elbow);
      }
    }

    // 2. Inner High-Visibility Daylight Rectangular LED Strip
    const innerRingMat = new THREE.MeshBasicMaterial({ color: 0xe2e8f0 });
    for (const side of [-1, 1]) {
      const ledH = new THREE.Mesh(new THREE.BoxGeometry(2 * hw, 0.022, 0.022), innerRingMat);
      ledH.position.set(0, side * (hh + 0.004), 0);
      const ledV = new THREE.Mesh(new THREE.BoxGeometry(0.022, 2 * hh, 0.022), innerRingMat);
      ledV.position.set(side * (hw + 0.004), 0, 0);
      group.add(ledH, ledV);
    }

    // 3. Static Attitude-Alignment Wingspan Guide Reticle (marks exact roll plane)
    const reticleMat = new THREE.MeshBasicMaterial({
      color: 0xff6d00,
      transparent: true,
      opacity: 0.65,
      side: THREE.DoubleSide,
    });
    const reticle = new THREE.Group();
    const spanBar = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.014, 0.008), reticleMat);
    const tipL = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.11, 0.008), reticleMat);
    tipL.position.set(-0.245, 0, 0);
    const tipR = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.11, 0.008), reticleMat);
    tipR.position.set(0.245, 0, 0);
    reticle.add(spanBar, tipL, tipR);
    group.add(reticle);

    // 4. Dual Asymmetric-Length Aluminum Support Legs + Baseplates + Ballast Sandbags to Ground Y = 0
    const legMat = new THREE.MeshStandardMaterial({ color: 0xdbe4ee, metalness: 0.6, roughness: 0.35 });
    const baseMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.7, roughness: 0.5 });
    const sandbagMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.85, metalness: 0.0 });
    const invQ = group.quaternion.clone().invert();
    const worldDownLocal = new THREE.Vector3(0, -1, 0).applyQuaternion(invQ);

    for (const side of [-1, 1]) {
      const localShoulder = new THREE.Vector3(side * hw * 0.72, -(hh + rTube * 0.8), 0);
      const worldShoulder = localShoulder.clone().applyQuaternion(group.quaternion).add(group.position);
      const legH = Math.max(worldShoulder.y - 0.02, 0.1);
      const midLocal = localShoulder.clone().addScaledVector(worldDownLocal, legH * 0.5);

      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.044, legH, 12), legMat);
      leg.position.copy(midLocal);
      leg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), worldDownLocal);
      leg.castShadow = true;
      group.add(leg);

      const worldBaseLocal = localShoulder.clone().addScaledVector(worldDownLocal, worldShoulder.y - 0.015);
      const baseHolder = new THREE.Group();
      baseHolder.position.copy(worldBaseLocal);
      baseHolder.quaternion.copy(invQ);

      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.03, 0.36), baseMat);
      plate.receiveShadow = true;
      const bag = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.08, 0.16), sandbagMat);
      bag.position.set(0, 0.045, 0.08);
      bag.castShadow = true;
      baseHolder.add(plate, bag);
      group.add(baseHolder);
    }

    // 5. Tilted Motorsport Attitude Sign Placard + Twin Pennant Flags
    const bankDeg = Math.round((Math.abs(gate.rollAngle) * 180) / Math.PI);
    const badgeGroup = this.createBadgeGroup(
      gate.id,
      `SLIT · ${bankDeg}° BANK`,
      "#d97706",
      hh + rTube + 0.24,
      legMat,
      baseMat
    );
    group.add(badgeGroup);

    const flagMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      roughness: 0.5,
      side: THREE.DoubleSide,
    });
    for (const side of [-1, 1]) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.3, 8), legMat);
      pole.position.set(side * (hw * 0.62), hh + rTube + 0.16, 0);
      const pennant = new THREE.Mesh(new THREE.PlaneGeometry(0.18, 0.1), flagMat);
      pennant.position.set(side * (hw * 0.62 + 0.09), hh + rTube + 0.25, 0);
      group.add(pole, pennant);
    }

    // 6. Rectangular Approach Frustum CBF Funnel Wireframe
    const funnelPts: THREE.Vector3[] = [];
    const axialSlices = [-1.25, -0.8, -0.4, 0.0, 0.16];
    for (let s = 0; s < axialSlices.length; s++) {
      const z = axialSlices[s];
      const rW = gate.safeHalfWidth + 0.45 * z * z;
      const uH = gate.safeHalfHeight + 0.42 * z * z;
      const corners = [
        new THREE.Vector3(-rW, -uH, z),
        new THREE.Vector3(rW, -uH, z),
        new THREE.Vector3(rW, uH, z),
        new THREE.Vector3(-rW, uH, z),
      ];
      for (let i = 0; i < 4; i++) {
        funnelPts.push(corners[i], corners[(i + 1) % 4]);
      }
      if (s < axialSlices.length - 1) {
        const zN = axialSlices[s + 1];
        const rWN = gate.safeHalfWidth + 0.45 * zN * zN;
        const uHN = gate.safeHalfHeight + 0.42 * zN * zN;
        const nextCorners = [
          new THREE.Vector3(-rWN, -uHN, zN),
          new THREE.Vector3(rWN, -uHN, zN),
          new THREE.Vector3(rWN, uHN, zN),
          new THREE.Vector3(-rWN, uHN, zN),
        ];
        for (let i = 0; i < 4; i++) {
          funnelPts.push(corners[i], nextCorners[i]);
        }
      }
    }
    const funnelGeom = new THREE.BufferGeometry().setFromPoints(funnelPts);
    const funnelMat = new THREE.LineBasicMaterial({
      color: 0x0284c7,
      transparent: true,
      opacity: 0.26,
    });
    const funnelMesh = new THREE.LineSegments(funnelGeom, funnelMat);
    group.add(funnelMesh);

    return {
      group,
      isRect: true,
      innerRingMat,
      funnelMesh,
      funnelMat,
      reticle,
      reticleMat,
      flashTimer: 0,
    };
  }

  private createBadgeGroup(
    gateId: number,
    headerText: string,
    headerBg: string,
    yPos: number,
    legMat: THREE.Material,
    baseMat: THREE.Material
  ): THREE.Group {
    const badgeCanvas = document.createElement("canvas");
    badgeCanvas.width = 256;
    badgeCanvas.height = 104;
    const bCtx = badgeCanvas.getContext("2d")!;
    bCtx.fillStyle = "#f8fafc";
    bCtx.fillRect(0, 0, 256, 104);
    bCtx.fillStyle = headerBg;
    bCtx.fillRect(0, 0, 256, 26);
    bCtx.strokeStyle = "#1e293b";
    bCtx.lineWidth = 6;
    bCtx.strokeRect(3, 3, 250, 98);
    bCtx.fillStyle = "#ffffff";
    bCtx.font = "bold 15px sans-serif";
    bCtx.textAlign = "center";
    bCtx.fillText(headerText, 128, 18);
    bCtx.fillStyle = "#0f172a";
    bCtx.font = "bold 46px sans-serif";
    bCtx.fillText(`G${gateId}`, 128, 76);

    const badgeTex = new THREE.CanvasTexture(badgeCanvas);
    badgeTex.colorSpace = THREE.SRGBColorSpace;
    badgeTex.anisotropy = 8;

    const badgeFaceMat = new THREE.MeshStandardMaterial({
      map: badgeTex,
      roughness: 0.42,
      metalness: 0.04,
      side: THREE.FrontSide,
    });
    const badgeGroup = new THREE.Group();
    badgeGroup.position.set(0, yPos, 0);

    const badgeBoard = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.28, 0.022), baseMat);
    badgeBoard.castShadow = true;
    badgeBoard.receiveShadow = true;

    const badgeFront = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.26), badgeFaceMat);
    badgeFront.position.set(0, 0, -0.012);
    badgeFront.rotation.y = Math.PI;

    const badgeRear = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.26), badgeFaceMat);
    badgeRear.position.set(0, 0, 0.012);

    badgeGroup.add(badgeBoard, badgeFront, badgeRear);
    for (const sx of [-0.18, 0.18]) {
      const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.01, 0.12, 8), legMat);
      strut.position.set(sx, -0.16, 0);
      badgeGroup.add(strut);
    }
    return badgeGroup;
  }

  private createPylonVisual(obs: ObstaclePylon): THREE.Group {
    const g = new THREE.Group();
    const [ox, , oz] = physPosToThree(obs.position[0], obs.position[1], 0);
    g.position.set(ox, 0, oz);

    const pylonMat = new THREE.MeshStandardMaterial({
      map: this.textures.pylonStripeMap,
      bumpMap: this.textures.fabricBump,
      bumpScale: 0.003,
      roughness: 0.38,
      metalness: 0.04,
    });

    const bodyH = Math.max(obs.height - obs.radius, 0.5);
    const core = new THREE.Mesh(
      new THREE.CylinderGeometry(obs.radius, obs.radius * 1.04, bodyH, 24),
      pylonMat
    );
    core.position.y = bodyH * 0.5;
    core.castShadow = true;
    core.receiveShadow = true;
    g.add(core);

    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(obs.radius, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.5),
      new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.38 })
    );
    dome.position.y = bodyH;
    dome.castShadow = true;
    g.add(dome);

    // Weighted rubber base pad
    const rubberBase = new THREE.Mesh(
      new THREE.CylinderGeometry(obs.radius * 1.35, obs.radius * 1.42, 0.08, 24),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 })
    );
    rubberBase.position.y = 0.04;
    rubberBase.receiveShadow = true;
    g.add(rubberBase);

    // Daylight crimson CBF safety exclusion cylinder wireframe
    const cbfCyl = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.CylinderGeometry(obs.safeRadius, obs.safeRadius, obs.height, 20, 2)),
      new THREE.LineBasicMaterial({ color: 0xdc2626, transparent: true, opacity: 0.28 })
    );
    cbfCyl.position.y = obs.height * 0.5;
    g.add(cbfCyl);

    return g;
  }

  private clearGroup(grp: THREE.Group) {
    while (grp.children.length > 0) {
      const child = grp.children[0];
      grp.remove(child);
      child.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
    }
  }
}
