/**
 * Photorealistic outdoor daylight FPV drone racing park with atmospheric Sky + PMREM IBL,
 * mowed airfield turf, asphalt helipad, pit canopy, parkland trees, rolling hills, soft clouds,
 * trackside red-white curbs, ground contact shadow, and 4 smooth camera modes.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Sky } from "three/examples/jsm/objects/Sky.js";
import { physAttitudeToThreeBasis, physPosToThree } from "../math/linalg";
import type { CameraMode, StepTelemetry, TrackSpec } from "../sim/types";
import { QuadrotorMesh } from "./DroneMesh";
import { GateSystem } from "./GateSystem";
import { createProceduralTextures, type TextureBundle } from "./ProceduralTextures";

export type LightingMode = "sunny_day" | "golden_hour" | "overcast_bright";

const TRAIL_MAX_POINTS = 340;

export class RacingScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly orbitControls: OrbitControls;
  private readonly textures: TextureBundle;
  private readonly pmrem: THREE.PMREMGenerator;
  private envRT: THREE.WebGLRenderTarget | null = null;

  private readonly sky: Sky;
  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly fillLight: THREE.DirectionalLight;
  private readonly cloudsGroup: THREE.Group;

  public readonly drone: QuadrotorMesh;
  public readonly gates: GateSystem;
  private readonly contactShadow: THREE.Mesh;
  private readonly contactShadowMat: THREE.MeshBasicMaterial;

  private readonly refGroup: THREE.Group;
  private readonly refGhost: THREE.Mesh;
  private readonly arenaGroup: THREE.Group;
  private readonly trailLine: THREE.Line;
  private readonly trailPositions: Float32Array;
  private readonly trailColors: Float32Array;
  private trailCount = 0;

  private cameraMode: CameraMode = "chase";
  private chaseCamPos = new THREE.Vector3(-4, 4, 4);
  private chaseLookAt = new THREE.Vector3(0, 2, 0);
  private currentTrack!: TrackSpec;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xd6e8f8, 0.0032);

    this.camera = new THREE.PerspectiveCamera(62, window.innerWidth / window.innerHeight, 0.05, 450);
    this.camera.position.set(8, 5, 8);

    this.orbitControls = new OrbitControls(this.camera, canvas);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.07;
    this.orbitControls.maxPolarAngle = Math.PI * 0.485;
    this.orbitControls.minDistance = 0.6;
    this.orbitControls.maxDistance = 42;
    this.orbitControls.enabled = false;

    this.textures = createProceduralTextures();
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.pmrem.compileEquirectangularShader();

    // --- Atmospheric Preetham Sky Dome ---
    this.sky = new Sky();
    this.sky.scale.setScalar(400);
    this.scene.add(this.sky);

    // --- Natural Daylight Rig ---
    this.hemiLight = new THREE.HemisphereLight(0x9bd3ff, 0x5c843c, 1.25);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff7e8, 3.2);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 1;
    this.sunLight.shadow.camera.far = 65;
    this.sunLight.shadow.camera.left = -16;
    this.sunLight.shadow.camera.right = 16;
    this.sunLight.shadow.camera.top = 16;
    this.sunLight.shadow.camera.bottom = -16;
    this.sunLight.shadow.bias = -0.0004;
    this.scene.add(this.sunLight);

    this.fillLight = new THREE.DirectionalLight(0xd2e9ff, 0.72);
    this.fillLight.position.set(-14, 12, -11);
    this.scene.add(this.fillLight);

    this.cloudsGroup = new THREE.Group();
    this.scene.add(this.cloudsGroup);

    // --- Build Outdoor Airfield Environment ---
    this.buildAirfieldEnvironment();
    this.setLightingMode("sunny_day");

    this.arenaGroup = new THREE.Group();
    this.scene.add(this.arenaGroup);

    this.refGroup = new THREE.Group();
    this.scene.add(this.refGroup);

    // Daylight-visible reference ghost
    this.refGhost = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.11, 1),
      new THREE.MeshBasicMaterial({ color: 0xff6d00, wireframe: true, transparent: true, opacity: 0.85 })
    );
    this.scene.add(this.refGhost);

    // Dynamic safety-colored flight trail
    this.trailPositions = new Float32Array(TRAIL_MAX_POINTS * 3);
    this.trailColors = new Float32Array(TRAIL_MAX_POINTS * 3);
    const trailGeom = new THREE.BufferGeometry();
    trailGeom.setAttribute("position", new THREE.BufferAttribute(this.trailPositions, 3));
    trailGeom.setAttribute("color", new THREE.BufferAttribute(this.trailColors, 3));
    trailGeom.setDrawRange(0, 0);
    this.trailLine = new THREE.Line(
      trailGeom,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.94 })
    );
    this.trailLine.frustumCulled = false;
    this.scene.add(this.trailLine);

    this.drone = new QuadrotorMesh(this.textures);
    this.scene.add(this.drone.root);

    // Ground contact shadow directly beneath the drone
    this.contactShadowMat = new THREE.MeshBasicMaterial({
      map: this.textures.contactShadowMap,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    this.contactShadow = new THREE.Mesh(new THREE.CircleGeometry(0.42, 24), this.contactShadowMat);
    this.contactShadow.rotation.x = -Math.PI / 2;
    this.contactShadow.position.y = 0.012;
    this.scene.add(this.contactShadow);

    this.gates = new GateSystem(this.textures);
    this.scene.add(this.gates.root);

    window.addEventListener("resize", this.handleResize);
  }

  public setLightingMode(mode: LightingMode) {
    const skyUniforms = this.sky.material.uniforms;
    let elevationDeg = 42;
    let azimuthDeg = 138;

    if (mode === "sunny_day") {
      elevationDeg = 42;
      azimuthDeg = 138;
      skyUniforms["turbidity"].value = 2.2;
      skyUniforms["rayleigh"].value = 1.25;
      skyUniforms["mieCoefficient"].value = 0.004;
      skyUniforms["mieDirectionalG"].value = 0.82;
      this.sunLight.color.setHex(0xfff7e8);
      this.sunLight.intensity = 3.2;
      this.hemiLight.color.setHex(0x9bd3ff);
      this.hemiLight.groundColor.setHex(0x5c843c);
      this.hemiLight.intensity = 1.25;
      this.fillLight.intensity = 0.72;
      this.scene.fog = new THREE.FogExp2(0xd6e8f8, 0.0032);
      this.renderer.toneMappingExposure = 1.06;
    } else if (mode === "golden_hour") {
      elevationDeg = 13;
      azimuthDeg = 162;
      skyUniforms["turbidity"].value = 4.8;
      skyUniforms["rayleigh"].value = 2.2;
      skyUniforms["mieCoefficient"].value = 0.007;
      skyUniforms["mieDirectionalG"].value = 0.86;
      this.sunLight.color.setHex(0xffcb80);
      this.sunLight.intensity = 2.9;
      this.hemiLight.color.setHex(0xffd6a3);
      this.hemiLight.groundColor.setHex(0x4b6b32);
      this.hemiLight.intensity = 1.05;
      this.fillLight.intensity = 0.55;
      this.scene.fog = new THREE.FogExp2(0xead6be, 0.004);
      this.renderer.toneMappingExposure = 1.04;
    } else {
      // overcast_bright
      elevationDeg = 58;
      azimuthDeg = 130;
      skyUniforms["turbidity"].value = 6.8;
      skyUniforms["rayleigh"].value = 0.65;
      skyUniforms["mieCoefficient"].value = 0.012;
      skyUniforms["mieDirectionalG"].value = 0.7;
      this.sunLight.color.setHex(0xf5f9ff);
      this.sunLight.intensity = 1.85;
      this.hemiLight.color.setHex(0xe4effc);
      this.hemiLight.groundColor.setHex(0x678849);
      this.hemiLight.intensity = 1.85;
      this.fillLight.intensity = 0.95;
      this.scene.fog = new THREE.FogExp2(0xdbe5ef, 0.0036);
      this.renderer.toneMappingExposure = 1.1;
    }

    const phi = THREE.MathUtils.degToRad(90 - elevationDeg);
    const theta = THREE.MathUtils.degToRad(azimuthDeg);
    const sunDir = new THREE.Vector3().setFromSphericalCoords(1, phi, theta);
    skyUniforms["sunPosition"].value.copy(sunDir);
    this.sunLight.position.copy(sunDir).multiplyScalar(28);

    // Regenerate real PMREM IBL environment map matching the sky + green turf bounce
    const envScene = new THREE.Scene();
    const envSky = new Sky();
    envSky.scale.setScalar(100);
    envSky.material.uniforms["turbidity"].value = skyUniforms["turbidity"].value;
    envSky.material.uniforms["rayleigh"].value = skyUniforms["rayleigh"].value;
    envSky.material.uniforms["mieCoefficient"].value = skyUniforms["mieCoefficient"].value;
    envSky.material.uniforms["mieDirectionalG"].value = skyUniforms["mieDirectionalG"].value;
    envSky.material.uniforms["sunPosition"].value.copy(sunDir);
    envScene.add(envSky);

    const envGround = new THREE.Mesh(
      new THREE.CircleGeometry(90, 24),
      new THREE.MeshBasicMaterial({ color: mode === "golden_hour" ? 0x4b6330 : 0x557e3a })
    );
    envGround.rotation.x = -Math.PI / 2;
    envGround.position.y = -1;
    envScene.add(envGround);

    if (this.envRT) this.envRT.dispose();
    this.envRT = this.pmrem.fromScene(envScene, 0.02);
    this.scene.environment = this.envRT.texture;
  }

  private buildAirfieldEnvironment() {
    // 1. Wide outer meadow extending smoothly to horizon
    const outerGrassTex = this.textures.grassMap.clone();
    outerGrassTex.repeat.set(42, 42);
    outerGrassTex.needsUpdate = true;
    const outerMeadow = new THREE.Mesh(
      new THREE.PlaneGeometry(360, 360),
      new THREE.MeshStandardMaterial({
        map: outerGrassTex,
        color: 0x9ec480,
        roughness: 0.92,
        metalness: 0.0,
      })
    );
    outerMeadow.rotation.x = -Math.PI / 2;
    outerMeadow.position.y = -0.012;
    outerMeadow.receiveShadow = true;
    this.scene.add(outerMeadow);

    // 2. Crisp mowed racing infield turf (28m x 22m)
    const infield = new THREE.Mesh(
      new THREE.PlaneGeometry(28, 22),
      new THREE.MeshStandardMaterial({
        map: this.textures.grassMap,
        bumpMap: this.textures.grassBump,
        bumpScale: 0.015,
        roughness: 0.88,
        metalness: 0.0,
      })
    );
    infield.rotation.x = -Math.PI / 2;
    infield.receiveShadow = true;
    this.scene.add(infield);

    // White painted sports-field sideline stripes
    const lineMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.65 });
    const addChalkLine = (w: number, d: number, x: number, z: number) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), lineMat);
      m.rotation.x = -Math.PI / 2;
      m.position.set(x, 0.004, z);
      this.scene.add(m);
    };
    addChalkLine(26, 0.1, 0, -9.8);
    addChalkLine(26, 0.1, 0, 9.8);
    addChalkLine(0.1, 19.6, -13, 0);
    addChalkLine(0.1, 19.6, 13, 0);

    // 3. Asphalt FPV Helipad Launch Pad + 4 Orange Traffic Cones (sideline at z = 11.4m)
    const pad = new THREE.Mesh(
      new THREE.PlaneGeometry(3.2, 3.2),
      new THREE.MeshStandardMaterial({
        map: this.textures.asphaltMap,
        roughness: 0.78,
        metalness: 0.06,
      })
    );
    pad.rotation.x = -Math.PI / 2;
    pad.position.set(0, 0.006, 11.6);
    pad.receiveShadow = true;
    this.scene.add(pad);

    const coneMat = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.45 });
    const coneBaseMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 });
    const coneCollarMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.4 });
    for (const [cx, cz] of [
      [-1.75, 9.85],
      [1.75, 9.85],
      [-1.75, 13.35],
      [1.75, 13.35],
    ]) {
      const cg = new THREE.Group();
      cg.position.set(cx, 0, cz);
      const base = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.03, 0.28), coneBaseMat);
      base.position.y = 0.015;
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.42, 14), coneMat);
      cone.position.y = 0.22;
      cone.castShadow = true;
      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.084, 0.09, 14), coneCollarMat);
      collar.position.y = 0.23;
      cg.add(base, cone, collar);
      this.scene.add(cg);
    }

    // 4. Sideline Motorsport Pit Canopy Tent + Pilot Table at (4.5, 0, 12.2)
    const tent = new THREE.Group();
    tent.position.set(4.5, 0, 12.2);
    const poleMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.75, roughness: 0.3 });
    for (const [px, pz] of [
      [-1.4, -1.2],
      [1.4, -1.2],
      [-1.4, 1.2],
      [1.4, 1.2],
    ]) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 2.2, 8), poleMat);
      pole.position.set(px, 1.1, pz);
      pole.castShadow = true;
      tent.add(pole);
    }
    const roof = new THREE.Mesh(
      new THREE.ConeGeometry(2.15, 0.75, 4),
      new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.55 })
    );
    roof.rotation.y = Math.PI / 4;
    roof.position.y = 2.55;
    roof.castShadow = true;
    const valance = new THREE.Mesh(
      new THREE.BoxGeometry(2.92, 0.28, 2.52),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.5 })
    );
    valance.position.y = 2.08;
    valance.castShadow = true;
    const table = new THREE.Mesh(
      new THREE.BoxGeometry(1.5, 0.05, 0.7),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.6 })
    );
    table.position.set(0, 0.76, 0);
    table.castShadow = true;
    tent.add(roof, valance, table);
    this.scene.add(tent);

    // 5. Distant Rolling Green-Blue Hills Ring (r = 95..140m)
    const hillMat = new THREE.MeshStandardMaterial({ color: 0x5c8248, roughness: 0.95 });
    for (let i = 0; i < 24; i++) {
      const ang = (i / 24) * Math.PI * 2;
      const dist = 105 + (i % 3) * 14;
      const rad = 24 + (i % 4) * 7;
      const hill = new THREE.Mesh(
        new THREE.SphereGeometry(rad, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.5),
        hillMat
      );
      hill.scale.set(1.6, 0.32 + (i % 3) * 0.1, 1.2);
      hill.position.set(Math.cos(ang) * dist, -0.5, Math.sin(ang) * dist);
      hill.rotation.y = ang;
      this.scene.add(hill);
    }

    // 6. Parkland Trees strictly outside flying arena (r = 17..46m)
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5c4033, roughness: 0.9 });
    const leafMats = [
      new THREE.MeshStandardMaterial({ color: 0x2e6b34, roughness: 0.85 }),
      new THREE.MeshStandardMaterial({ color: 0x3b7d3b, roughness: 0.85 }),
      new THREE.MeshStandardMaterial({ color: 0x4b8f44, roughness: 0.85 }),
    ];
    for (let i = 0; i < 48; i++) {
      const ang = (i / 48) * Math.PI * 2 + (i % 3) * 0.06;
      const r = 18.5 + ((i * 7) % 24);
      const tx = Math.cos(ang) * r;
      const tz = Math.sin(ang) * r;
      // Keep sideline camera/helipad corridor clear
      if (Math.abs(tx) < 14.5 && Math.abs(tz) < 14.5) continue;

      const tree = new THREE.Group();
      tree.position.set(tx, 0, tz);
      const scale = 0.8 + (i % 5) * 0.18;
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.14 * scale, 0.22 * scale, 1.8 * scale, 8), trunkMat);
      trunk.position.y = 0.9 * scale;
      trunk.castShadow = true;
      tree.add(trunk);

      const leafMat = leafMats[i % leafMats.length];
      if (i % 2 === 0) {
        // Layered pine tree
        for (let tier = 0; tier < 3; tier++) {
          const cone = new THREE.Mesh(
            new THREE.ConeGeometry((1.4 - tier * 0.32) * scale, 1.9 * scale, 10),
            leafMat
          );
          cone.position.y = (2.1 + tier * 1.1) * scale;
          cone.castShadow = true;
          tree.add(cone);
        }
      } else {
        // Broadleaf canopy
        const crown = new THREE.Mesh(new THREE.IcosahedronGeometry(1.45 * scale, 1), leafMat);
        crown.position.y = 2.7 * scale;
        crown.castShadow = true;
        tree.add(crown);
      }
      this.scene.add(tree);
    }

    // 7. Soft Sunlit Cumulus Clouds High in the Sky
    const cloudMat = new THREE.MeshBasicMaterial({
      map: this.textures.cloudMap,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 16; i++) {
      const ang = (i / 16) * Math.PI * 2;
      const r = 65 + (i % 3) * 24;
      const cloud = new THREE.Mesh(new THREE.PlaneGeometry(24 + (i % 4) * 6, 12 + (i % 3) * 3), cloudMat);
      cloud.position.set(Math.cos(ang) * r, 34 + (i % 4) * 5, Math.sin(ang) * r);
      cloud.lookAt(0, cloud.position.y, 0);
      this.cloudsGroup.add(cloud);
    }
  }

  public handleResize = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  public loadTrack(track: TrackSpec) {
    this.currentTrack = track;
    this.gates.buildForTrack(track);
    this.buildArenaCurbs(track);
    this.buildReferenceCurve(track);
    this.clearTrail();

    const ref0 = track.evaluateReference(0);
    const [p0x, p0y, p0z] = physPosToThree(...ref0.pos);
    this.chaseCamPos.set(p0x - 2.6, p0y + 1.5, p0z + 2.4);
    this.chaseLookAt.set(p0x, p0y, p0z);
  }

  public clearTrail() {
    this.trailCount = 0;
    (this.trailLine.geometry as THREE.BufferGeometry).setDrawRange(0, 0);
  }

  public setCameraMode(mode: CameraMode) {
    this.cameraMode = mode;
    this.orbitControls.enabled = mode === "orbit";
    if (mode === "orbit") {
      this.camera.fov = 58;
      this.camera.updateProjectionMatrix();
      this.orbitControls.target.copy(this.drone.root.position);
      this.orbitControls.update();
    } else if (mode === "fpv") {
      this.camera.fov = 94;
      this.camera.updateProjectionMatrix();
    } else {
      this.camera.fov = 62;
      this.camera.updateProjectionMatrix();
    }
  }

  public setShowReference(show: boolean) {
    this.refGroup.visible = show;
    this.refGhost.visible = show;
  }

  public setShowTrail(show: boolean) {
    this.trailLine.visible = show;
  }

  /**
   * Position the live Orbit camera closely in the quadrotor body frame (az=0 -> front nose +X,
   * az=90 -> right +Z, el>0 -> above, el<0 -> underside) and render one crisp inspection frame.
   */
  public renderDroneStudioShot(azimuthDeg: number, elevationDeg: number, dist = 0.56) {
    const az = THREE.MathUtils.degToRad(azimuthDeg);
    const el = THREE.MathUtils.degToRad(THREE.MathUtils.clamp(elevationDeg, -82, 82));
    const offset = new THREE.Vector3(
      dist * Math.cos(el) * Math.cos(az),
      dist * Math.sin(el),
      dist * Math.cos(el) * Math.sin(az)
    ).applyQuaternion(this.drone.root.quaternion);

    const target = this.drone.root.position.clone();
    this.cameraMode = "orbit";
    this.camera.fov = 42;
    this.camera.updateProjectionMatrix();
    this.camera.up.set(0, 1, 0);
    this.orbitControls.target.copy(target);
    this.camera.position.copy(target).add(offset);
    this.orbitControls.update();
    this.renderer.render(this.scene, this.camera);
  }

  public update(dt: number, tel: StepTelemetry, fMin: number, fMax: number) {
    const s = tel.state;
    const [dx, dy, dz] = physPosToThree(s[0], s[1], s[2]);
    this.drone.root.position.set(dx, dy, dz);

    // Update ground contact shadow directly beneath the drone
    this.contactShadow.position.set(dx, 0.012, dz);
    const shadowScale = THREE.MathUtils.clamp(0.75 + dy * 0.22, 0.75, 2.2);
    this.contactShadow.scale.setScalar(shadowScale);
    this.contactShadowMat.opacity = THREE.MathUtils.clamp(0.55 - dy * 0.08, 0.08, 0.55);

    if (tel.crashed && tel.crashThreeQuat) {
      this.drone.root.quaternion.set(
        tel.crashThreeQuat[0],
        tel.crashThreeQuat[1],
        tel.crashThreeQuat[2],
        tel.crashThreeQuat[3]
      );
    } else {
      const basis = physAttitudeToThreeBasis(s[6], s[7], s[8]);
      const mat4 = new THREE.Matrix4().set(
        basis[0], basis[1], basis[2], 0,
        basis[3], basis[4], basis[5], 0,
        basis[6], basis[7], basis[8], 0,
        0, 0, 0, 1
      );
      this.drone.root.quaternion.setFromRotationMatrix(mat4);
    }

    this.drone.updateFromTelemetry(dt, tel.thrusts, fMin, fMax, tel.qpChanged, tel.crashed);

    const [rx, ry, rz] = physPosToThree(...tel.refPos);
    this.refGhost.position.set(rx, ry, rz);
    this.refGhost.rotation.y += dt * 2.4;

    this.pushTrailPoint(dx, dy, dz, tel);
    this.gates.update(dt, tel.time, tel.nextGateIndex);
    this.updateCamera(dt, tel);
    this.renderer.render(this.scene, this.camera);
  }

  private pushTrailPoint(x: number, y: number, z: number, tel: StepTelemetry) {
    if (this.trailCount > 0) {
      const iPrev = (this.trailCount - 1) * 3;
      const dist = Math.hypot(
        x - this.trailPositions[iPrev],
        y - this.trailPositions[iPrev + 1],
        z - this.trailPositions[iPrev + 2]
      );
      if (dist < 0.07) return;
    }

    if (this.trailCount >= TRAIL_MAX_POINTS) {
      this.trailPositions.copyWithin(0, 3);
      this.trailColors.copyWithin(0, 3);
      this.trailCount = TRAIL_MAX_POINTS - 1;
    }

    const idx = this.trailCount * 3;
    this.trailPositions[idx] = x;
    this.trailPositions[idx + 1] = y;
    this.trailPositions[idx + 2] = z;

    // High-contrast daylight trail colors
    if (tel.minPhysicalMargin <= 0) {
      this.trailColors[idx] = 0.88;
      this.trailColors[idx + 1] = 0.1;
      this.trailColors[idx + 2] = 0.22;
    } else if (tel.qpChanged) {
      this.trailColors[idx] = 0.95;
      this.trailColors[idx + 1] = 0.45;
      this.trailColors[idx + 2] = 0.02;
    } else {
      this.trailColors[idx] = 0.02;
      this.trailColors[idx + 1] = 0.68;
      this.trailColors[idx + 2] = 0.38;
    }

    this.trailCount++;
    const geom = this.trailLine.geometry as THREE.BufferGeometry;
    (geom.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (geom.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    geom.setDrawRange(0, this.trailCount);
  }

  private updateCamera(dt: number, tel: StepTelemetry) {
    const dronePos = this.drone.root.position;
    if (this.cameraMode === "orbit") {
      this.orbitControls.update();
      return;
    }

    if (this.cameraMode === "fpv") {
      const worldPos = new THREE.Vector3();
      this.drone.fpvAnchor.getWorldPosition(worldPos);
      this.camera.position.copy(worldPos);

      const fwd = new THREE.Vector3(1, 0.21, 0).applyQuaternion(this.drone.root.quaternion);
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(this.drone.root.quaternion);
      this.camera.up.copy(up);
      this.camera.lookAt(worldPos.clone().add(fwd));
      return;
    }

    this.camera.up.set(0, 1, 0);
    if (this.cameraMode === "gate_cinematic") {
      const g = this.currentTrack.gates[tel.nextGateIndex];
      const [gx, gy, gz] = physPosToThree(...g.center);
      const [nx, ny, nz] = physPosToThree(...g.normal);
      const horizR = Math.hypot(g.normal[1], g.normal[0]) || 1;
      const [rx, ry, rz] = physPosToThree(g.normal[1] / horizR, -g.normal[0] / horizR, 0);
      const desired = new THREE.Vector3(gx, gy, gz)
        .addScaledVector(new THREE.Vector3(nx, ny, nz), 2.8)
        .addScaledVector(new THREE.Vector3(rx, ry, rz), 1.7)
        .add(new THREE.Vector3(0, 0.8, 0));
      desired.y = Math.max(desired.y, 0.95);
      this.camera.position.lerp(desired, 1 - Math.exp(-4.5 * dt));
      this.chaseLookAt.lerp(dronePos, 1 - Math.exp(-8 * dt));
      this.camera.lookAt(this.chaseLookAt);
      return;
    }

    const vx = tel.state[3];
    const vy = tel.state[4];
    const vz = tel.state[5];
    const speedHoriz = Math.hypot(vx, vy);
    const dirPhysX = speedHoriz > 0.5 ? vx / speedHoriz : Math.cos(tel.state[8]);
    const dirPhysY = speedHoriz > 0.5 ? vy / speedHoriz : Math.sin(tel.state[8]);
    const [tx, ty, tz] = physPosToThree(dirPhysX, dirPhysY, vz * 0.08);
    const tangent = new THREE.Vector3(tx, ty, tz).normalize();

    const desiredPos = dronePos
      .clone()
      .addScaledVector(tangent, -2.05)
      .add(new THREE.Vector3(0, 0.92, 0));
    desiredPos.y = Math.max(desiredPos.y, 0.45);

    const desiredLook = dronePos.clone().addScaledVector(tangent, 1.35);
    const alphaPos = 1 - Math.exp(-6.5 * dt);
    const alphaLook = 1 - Math.exp(-10 * dt);
    this.chaseCamPos.lerp(desiredPos, alphaPos);
    this.chaseLookAt.lerp(desiredLook, alphaLook);
    this.camera.position.copy(this.chaseCamPos);
    this.camera.lookAt(this.chaseLookAt);
  }

  private buildReferenceCurve(track: TrackSpec) {
    while (this.refGroup.children.length > 0) {
      const c = this.refGroup.children[0];
      this.refGroup.remove(c);
      if ((c as THREE.Mesh).geometry) (c as THREE.Mesh).geometry.dispose();
    }

    const pts: THREE.Vector3[] = [];
    const nPts = 220;
    for (let i = 0; i <= nPts; i++) {
      const t = (i / nPts) * track.lapDuration;
      const sample = track.evaluateReference(t);
      pts.push(new THREE.Vector3(...physPosToThree(...sample.pos)));
    }
    const curve = new THREE.CatmullRomCurve3(pts, true);
    const tubeGeom = new THREE.TubeGeometry(curve, 240, 0.022, 8, true);
    const tubeMat = new THREE.MeshBasicMaterial({
      color: 0x0284c7,
      transparent: true,
      opacity: 0.52,
    });
    this.refGroup.add(new THREE.Mesh(tubeGeom, tubeMat));
  }

  /**
   * Build red-and-white motorsport track perimeter curbs around the ground footprint of track.arena.
   */
  private buildArenaCurbs(track: TrackSpec) {
    while (this.arenaGroup.children.length > 0) {
      const c = this.arenaGroup.children[0];
      this.arenaGroup.remove(c);
      if ((c as THREE.Mesh).geometry) (c as THREE.Mesh).geometry.dispose();
    }

    const { arena } = track;
    const [minX, , minZ] = physPosToThree(arena.xMin, arena.yMax, arena.zMin);
    const [maxX, , maxZ] = physPosToThree(arena.xMax, arena.yMin, arena.zMax);

    const redMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.6 });
    const whiteMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.55 });
    const curbGeomX = new THREE.BoxGeometry(0.95, 0.09, 0.24);
    const curbGeomZ = new THREE.BoxGeometry(0.24, 0.09, 0.95);

    const xCount = Math.floor(Math.abs(maxX - minX));
    for (let i = 0; i < xCount; i++) {
      const cx = minX + i + 0.5;
      const m1 = new THREE.Mesh(curbGeomX, i % 2 === 0 ? redMat : whiteMat);
      m1.position.set(cx, 0.045, minZ);
      m1.receiveShadow = true;
      const m2 = new THREE.Mesh(curbGeomX, i % 2 === 0 ? whiteMat : redMat);
      m2.position.set(cx, 0.045, maxZ);
      m2.receiveShadow = true;
      this.arenaGroup.add(m1, m2);
    }

    const zCount = Math.floor(Math.abs(maxZ - minZ));
    for (let i = 0; i < zCount; i++) {
      const cz = minZ + i + 0.5;
      const m1 = new THREE.Mesh(curbGeomZ, i % 2 === 0 ? redMat : whiteMat);
      m1.position.set(minX, 0.045, cz);
      m1.receiveShadow = true;
      const m2 = new THREE.Mesh(curbGeomZ, i % 2 === 0 ? whiteMat : redMat);
      m2.position.set(maxX, 0.045, cz);
      m2.receiveShadow = true;
      this.arenaGroup.add(m1, m2);
    }
  }
}
