import * as THREE from 'three';
import {
  BURST_HEIGHT_M,
  BlastState,
  MapId,
  SITES,
  YIELD_KT,
  clamp,
  getPeakOverpressurePsi,
  getShockArrivalTime,
  getShockRadius,
  mulberry32,
  smoothstep,
} from './physics';
import { HIGHWAY_X, getTerrainHeight, getWestCreekZ } from './terrain';
import { VoxelBuilder } from './voxelBuilder';

const HWY_SINGLE_VERT = /* glsl */ `
  attribute vec3 color;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;
  void main() {
    vColor = color;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(modelMatrix) * normal);
    vec4 mv = viewMatrix * wp;
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const HWY_INST_VERT = /* glsl */ `
  attribute vec3 color;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;
  void main() {
    vColor = color;
    #ifdef USE_INSTANCING_COLOR
      vColor *= instanceColor;
    #endif
    vec4 localPos = vec4(position, 1.0);
    vec3 localNorm = normal;
    #ifdef USE_INSTANCING
      localPos = instanceMatrix * localPos;
      localNorm = mat3(instanceMatrix) * localNorm;
    #endif
    vec4 wp = modelMatrix * localPos;
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(modelMatrix) * localNorm);
    vec4 mv = viewMatrix * wp;
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const HWY_FRAG = /* glsl */ `
  uniform float uThermalDose;
  uniform float uAblateRadius;
  uniform float uScorchRadius;
  uniform vec3 uBurstOrigin;
  uniform vec3 uFireballPos;
  uniform vec3 uFireballColor;
  uniform float uFlashIntensity;
  uniform float uVioletGlow;
  uniform float uDawnProgress;
  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;

  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  void main() {
    float ablateGlow = 0.0;
    if (uAblateRadius > 0.5) {
      float dBurst = length(vWorldPos - uBurstOrigin);
      if (dBurst < uAblateRadius) discard;
      float edge = uAblateRadius + max(3.5, uAblateRadius * 0.10);
      ablateGlow = (1.0 - smoothstep(uAblateRadius, edge, dBurst)) * 3.8;
    }

    vec3 N = normalize(vNormal);
    vec3 albedo = vColor;

    float rGZ = length(vWorldPos.xz);
    vec3 toGZ = rGZ > 0.1 ? normalize(vec3(-vWorldPos.x, 0.0, -vWorldPos.z)) : vec3(1.0, 0.0, 0.0);
    float facing = clamp(dot(N, toGZ) * 0.5 + 0.5, 0.0, 1.0);
    float scorch = (1.0 - smoothstep(uScorchRadius * 0.45, max(uScorchRadius * 1.15, 2400.0), rGZ)) * uThermalDose * 0.55 * facing;
    albedo = mix(albedo, albedo * vec3(0.26, 0.22, 0.19), scorch);

    vec3 skyAmb = mix(vec3(0.14, 0.20, 0.34), vec3(0.22, 0.29, 0.43), uDawnProgress);
    vec3 lighting = mix(vec3(0.09, 0.075, 0.065), skyAmb, N.y * 0.5 + 0.5) * 1.45;
    vec3 dawnDir = normalize(vec3(0.92, 0.28, -0.28));
    lighting += vec3(1.0, 0.60, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.34, 0.62, uDawnProgress);

    if (uFlashIntensity > 0.001) {
      vec3 toB = uFireballPos - vWorldPos;
      float dB = length(toB);
      vec3 L = toB / max(dB, 0.001);
      float ndl = clamp(dot(N, L) * 0.92 + 0.14, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 5600.0, 1.42));
      float closeBoost = 1.0 + 1.85 / (1.0 + dB / 700.0);
      lighting += uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 3.05;
      lighting += vec3(0.54, 0.28, 0.88) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.68;
    }

    vec3 col = albedo * lighting + vec3(1.0, 0.88, 0.68) * ablateGlow;
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

interface PoleData {
  x: number;
  y: number;
  z: number;
  distM: number;
  arrivalS: number;
  peakPsi: number;
  outX: number;
  outZ: number;
  fallAxis: THREE.Vector3;
  seed: number;
}

interface WireSpanData {
  x: number;
  y: number;
  z0: number;
  length: number;
  midZ: number;
  distM: number;
  arrivalS: number;
  peakPsi: number;
  snaps: boolean;
  seed: number;
}

interface GuardRailSeg {
  x: number;
  y: number;
  z: number;
  side: 1 | -1;
  distM: number;
  arrivalS: number;
  peakPsi: number;
  seed: number;
}

type VehicleKind = 'sedan' | 'pickup' | 'truck';

interface HighwayVehicle {
  kind: VehicleKind;
  slotIndex: number;
  laneX: number;
  dir: 1 | -1;
  speed: number;
  zMin: number;
  zMax: number;
  z0: number;
  color: THREE.Color;
  seed: number;
  hitTime: number;
  hitZ: number;
  hitDistM: number;
  hitPsi: number;
  headlightZ: number;
}

export interface HighwaySystem {
  group: THREE.Group;
  update: (blast: BlastState, wallTime: number, dawnProgress: number) => void;
  setYield: (yieldKt: number) => void;
  dispose: () => void;
}

function modPos(v: number, span: number): number {
  return ((v % span) + span) % span;
}

function evalCruiseZ(v: HighwayVehicle, t: number): number {
  const span = v.zMax - v.zMin;
  return v.zMin + modPos(v.z0 - v.zMin + v.dir * v.speed * t, span);
}

function solveVehicleHit(v: HighwayVehicle, yieldKt: number): void {
  // Binary search over [0, 340s] for R_s(t) == hypot(laneX, evalCruiseZ(v, t))
  let lo = 0.0;
  let hi = 340.0;
  for (let i = 0; i < 20; i++) {
    const mid = 0.5 * (lo + hi);
    const zMid = evalCruiseZ(v, mid);
    const dMid = Math.hypot(v.laneX, zMid);
    if (getShockRadius(mid, yieldKt) < dMid) lo = mid;
    else hi = mid;
  }
  v.hitTime = 0.5 * (lo + hi);
  v.hitZ = evalCruiseZ(v, v.hitTime);
  v.hitDistM = Math.hypot(v.laneX, v.hitZ);
  v.hitPsi = getPeakOverpressurePsi(v.hitDistM, yieldKt);
}

function buildPoleGeometry(): THREE.BufferGeometry {
  const vb = new VoxelBuilder(8501);
  // Cedar utility pole (8.4 m tall, bottom pivot at y = 0)
  vb.addCentered(0, 0, 0, 0.36, 4.4, 0.36, 0x5c4734, 0.04);
  vb.addCentered(0, 4.4, 0, 0.30, 4.0, 0.30, 0x523f2e, 0.04);
  // Upper & lower crossarms (oriented along X, perpendicular to highway Z)
  vb.addCentered(0, 7.85, 0, 2.55, 0.22, 0.22, 0x4b3929, 0.03);
  vb.addCentered(0, 7.05, 0, 1.95, 0.18, 0.18, 0x4b3929, 0.03);
  // Diagonal brace struts
  vb.addVoxelLine(-0.55, 7.05, 0, 0, 7.85, 0, 0.11, 0x3b4046, 0.72);
  vb.addVoxelLine(0.55, 7.05, 0, 0, 7.85, 0, 0.11, 0x3b4046, 0.72);
  // Aqua glass telephone insulators on upper crossarm
  for (const ix of [-1.05, 0.0, 1.05]) {
    vb.addCentered(ix, 8.07, 0, 0.14, 0.18, 0.14, 0x6ea8b4, 0.02);
  }
  return vb.build();
}

function buildWireSpanGeometry(): THREE.BufferGeometry {
  // Unit-length 3-strand catenary span along +Z [0 .. 1] attached at y = 0, sagging to y = -0.68 at midspan
  const vb = new VoxelBuilder(8502);
  const segs = 10;
  const xOffsets = [-1.05, 0.0, 1.05];
  for (let w = 0; w < xOffsets.length; w++) {
    const xo = xOffsets[w];
    for (let s = 0; s < segs; s++) {
      const u0 = s / segs;
      const u1 = (s + 1) / segs;
      const sag0 = -4.0 * u0 * (1.0 - u0) * 0.68;
      const sag1 = -4.0 * u1 * (1.0 - u1) * 0.68;
      const yMid = 0.5 * (sag0 + sag1);
      const zMid = 0.5 * (u0 + u1);
      const len = u1 - u0 + 0.01;
      vb.addCentered(xo, yMid, zMid, 0.065, 0.065, len, 0x22262c, 0.01);
    }
  }
  return vb.build();
}

function buildSnappedWireHalfGeometry(): THREE.BufferGeometry {
  // Dangling half-span extending +Z [0 .. 0.44] from insulator crossarm
  const vb = new VoxelBuilder(8503);
  const segs = 5;
  for (const xo of [-1.05, 0.0, 1.05]) {
    for (let s = 0; s < segs; s++) {
      const u0 = (s / segs) * 0.44;
      const u1 = ((s + 1) / segs) * 0.44;
      const drop0 = -u0 * u0 * 2.2;
      const drop1 = -u1 * u1 * 2.2;
      vb.addCentered(xo, 0.5 * (drop0 + drop1), 0.5 * (u0 + u1), 0.065, 0.065, (u1 - u0) + 0.01, 0x23272d, 0.01);
    }
  }
  return vb.build();
}

function buildGuardRailGeometry(): THREE.BufferGeometry {
  const vb = new VoxelBuilder(8504);
  // 24 m galvanized W-beam highway guardrail segment with wooden posts
  for (let pz = -10.5; pz <= 10.5; pz += 3.5) {
    vb.addCentered(0, 0, pz, 0.24, 1.05, 0.24, 0x5c4734, 0.04);
  }
  vb.addCentered(0, 0.62, 0, 0.16, 0.34, 23.6, 0x9aa3ad, 0.03);
  return vb.build();
}

function buildSedanGeometry(): THREE.BufferGeometry {
  // Front faces -Z, neutral white-tinted body scaled by instanceColor
  const vb = new VoxelBuilder(8505);
  const tire = 0x1a1c1f;
  for (const tx of [-0.98, 0.98]) {
    for (const tz of [-1.75, 1.75]) {
      vb.addCentered(tx, 0, tz, 0.34, 0.78, 0.78, tire, 0.02);
    }
  }
  vb.addCentered(0, 0.46, 0, 1.92, 0.64, 5.0, 0xd8d8d8, 0.04);
  vb.addCentered(0, 1.10, 0.22, 1.72, 0.72, 2.45, 0xd4d4d4, 0.04);
  // Front & rear windshields (rear +Z / front -Z)
  vb.addCentered(0, 1.12, -1.04, 1.52, 0.56, 0.16, 0x24323d, 0.02);
  vb.addCentered(0, 1.12, 1.48, 1.52, 0.54, 0.16, 0x24323d, 0.02);
  // Chrome bumpers
  vb.addCentered(0, 0.36, -2.56, 1.98, 0.22, 0.18, 0xbec4cc, 0.02);
  vb.addCentered(0, 0.36, 2.56, 1.98, 0.22, 0.18, 0xbec4cc, 0.02);
  return vb.build();
}

function buildPickupGeometry(): THREE.BufferGeometry {
  const vb = new VoxelBuilder(8506);
  const tire = 0x1a1c1f;
  for (const tx of [-1.05, 1.05]) {
    for (const tz of [-1.85, 1.85]) {
      vb.addCentered(tx, 0, tz, 0.38, 0.88, 0.88, tire, 0.02);
    }
  }
  vb.addCentered(0, 0.54, 0, 2.08, 0.62, 5.5, 0xd6d6d6, 0.04);
  vb.addCentered(0, 1.16, -0.85, 1.92, 0.96, 1.65, 0xd2d2d2, 0.04);
  vb.addCentered(0, 1.32, -1.70, 1.68, 0.56, 0.16, 0x23303a, 0.02);
  // Open pickup bed walls
  vb.addCentered(-0.92, 1.14, 1.35, 0.22, 0.62, 2.65, 0xc8c8c8, 0.03);
  vb.addCentered(0.92, 1.14, 1.35, 0.22, 0.62, 2.65, 0xc8c8c8, 0.03);
  vb.addCentered(0, 1.14, 2.62, 2.05, 0.62, 0.22, 0xc8c8c8, 0.03);
  vb.addCentered(0, 0.42, -2.82, 2.1, 0.24, 0.2, 0xbec4cc, 0.02);
  return vb.build();
}

function buildTruckGeometry(): THREE.BufferGeometry {
  const vb = new VoxelBuilder(8507);
  const tire = 0x1a1c1f;
  for (const tx of [-1.15, 1.15]) {
    for (const tz of [-2.45, 1.25, 2.45]) {
      vb.addCentered(tx, 0, tz, 0.42, 0.98, 0.98, tire, 0.02);
    }
  }
  // Heavy chassis + cab
  vb.addCentered(0, 0.64, 0, 2.3, 0.58, 7.2, 0x3b4046, 0.03);
  vb.addCentered(0, 1.22, -2.25, 2.24, 1.48, 2.15, 0xd8d8d8, 0.04);
  vb.addCentered(0, 1.85, -3.35, 1.96, 0.66, 0.16, 0x22303a, 0.02);
  // Box cargo body / stake bed
  vb.addCentered(0, 1.22, 1.15, 2.36, 1.85, 4.45, 0xcac2b4, 0.04);
  return vb.build();
}

export function createHighwaySystem(mapId: MapId = 'desert', initialYieldKt = YIELD_KT): HighwaySystem {
  const group = new THREE.Group();
  group.name = 'HighwayAndWires';

  let activeYieldKt = initialYieldKt;

  const sharedUniforms = {
    uThermalDose: { value: 0 },
    uAblateRadius: { value: 0 },
    uScorchRadius: { value: 740 },
    uBurstOrigin: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFireballPos: { value: new THREE.Vector3(0, 120, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
    uDawnProgress: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
  };

  const singleMat = new THREE.ShaderMaterial({
    vertexShader: HWY_SINGLE_VERT,
    fragmentShader: HWY_FRAG,
    uniforms: sharedUniforms,
  });
  const instMat = new THREE.ShaderMaterial({
    vertexShader: HWY_INST_VERT,
    fragmentShader: HWY_FRAG,
    uniforms: sharedUniforms,
  });
  const headlightMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0xfff1cc).multiplyScalar(1.65),
    toneMapped: false,
  });

  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [singleMat, instMat, headlightMat];

  // ---- 1. Static Culverts & Road Signs ----
  const staticVB = new VoxelBuilder(8510);

  // If river_valley, add sturdy concrete highway bridge over West Timber Creek at (-4000, getWestCreekZ(-4000))
  if (mapId === 'river_valley') {
    const cz = getWestCreekZ(HIGHWAY_X);
    const cy = getTerrainHeight(HIGHWAY_X, cz - 46, mapId);
    staticVB.addCentered(HIGHWAY_X, cy - 0.55, cz, 14.5, 1.2, 66.0, 0x7b7870, 0.04);
    staticVB.addCentered(HIGHWAY_X - 6.8, cy + 0.65, cz, 0.55, 1.0, 66.0, 0x8d8980, 0.03);
    staticVB.addCentered(HIGHWAY_X + 6.8, cy + 0.65, cz, 0.55, 1.0, 66.0, 0x8d8980, 0.03);
    for (const pz of [cz - 18, cz, cz + 18]) {
      staticVB.addCentered(HIGHWAY_X - 5.2, cy - 4.8, pz, 1.4, 4.4, 1.6, 0x625f58, 0.04);
      staticVB.addCentered(HIGHWAY_X + 5.2, cy - 4.8, pz, 1.4, 4.4, 1.6, 0x625f58, 0.04);
    }
  }

  // Highway mileposts every 150 m across the 4 km cut
  for (let mz = -1200; mz <= 1200; mz += 150) {
    const gy = getTerrainHeight(HIGHWAY_X + 7.2, mz, mapId);
    staticVB.addCentered(HIGHWAY_X + 7.2, gy, mz, 0.16, 1.25, 0.16, 0xc8ccd0, 0.02);
    staticVB.addCentered(HIGHWAY_X + 7.2, gy + 1.05, mz, 0.18, 0.25, 0.18, 0xe8b048, 0.02);
  }
  const staticMesh = new THREE.Mesh(staticVB.build(), singleMat);
  staticMesh.frustumCulled = false;
  group.add(staticMesh);
  disposableGeos.push(staticMesh.geometry);

  // Breakable Highway Route Signs ("US-85", distance boards)
  interface BreakSign {
    mesh: THREE.Mesh;
    basePos: THREE.Vector3;
    baseQuat: THREE.Quaternion;
    axis: THREE.Vector3;
    outX: number;
    outZ: number;
    distM: number;
    arrivalS: number;
    peakPsi: number;
    minPsi: number;
  }
  const signs: BreakSign[] = [];
  const signCoords: Array<[number, number, number, number]> = [
    [HIGHWAY_X - 7.8, -68, 2.2, 0.65],
    [HIGHWAY_X + 7.8, 52, 2.2, 0.65],
    [HIGHWAY_X - 7.8, -420, 2.4, 0.65],
    [HIGHWAY_X + 7.8, 410, 2.4, 0.65],
    [HIGHWAY_X - 7.8, SITES.co_starkville.z + 240, 2.4, 0.65],
    [HIGHWAY_X - 7.8, SITES.co_salida.z - 240, 2.4, 0.65],
    [HIGHWAY_X - 7.8, SITES.co_silverton.z + 240, 2.4, 0.65],
    [HIGHWAY_X - 7.8, SITES.co_trinidad.z + 240, 2.4, 0.65],
  ];
  for (let i = 0; i < signCoords.length; i++) {
    const [sx, sz, sw, minPsi] = signCoords[i];
    const sy = getTerrainHeight(sx, sz, mapId);
    const svb = new VoxelBuilder(8520 + i);
    svb.addCentered(-sw * 0.3, 0, 0, 0.16, 2.8, 0.16, 0x5c4836, 0.03);
    svb.addCentered(sw * 0.3, 0, 0, 0.16, 2.8, 0.16, 0x5c4836, 0.03);
    svb.addCentered(0, 2.4, 0, sw, 1.15, 0.14, 0xd8d2c2, 0.02);
    svb.addCentered(0, 2.4, 0.09, sw * 0.78, 0.22, 0.05, 0x26292e, 0.01);
    svb.addCentered(0, 2.05, 0.09, sw * 0.62, 0.18, 0.05, 0x26292e, 0.01);
    const mesh = new THREE.Mesh(svb.build(), singleMat);
    mesh.position.set(sx, sy, sz);
    group.add(mesh);
    disposableGeos.push(mesh.geometry);
    const dM = Math.hypot(sx, sz);
    const ox = sx / dM;
    const oz = sz / dM;
    signs.push({
      mesh,
      basePos: mesh.position.clone(),
      baseQuat: mesh.quaternion.clone(),
      axis: new THREE.Vector3(-oz, 0, ox).normalize(),
      outX: ox,
      outZ: oz,
      distM: dM,
      arrivalS: getShockArrivalTime(dM, activeYieldKt),
      peakPsi: getPeakOverpressurePsi(dM, activeYieldKt),
      minPsi,
    });
  }

  // ---- 2. Guardrails along 4 km Highway Cut ----
  const guardGeo = buildGuardRailGeometry();
  disposableGeos.push(guardGeo);
  const guardRails: GuardRailSeg[] = [];
  const rand = mulberry32(85041945);
  for (let gz = -720; gz <= 720; gz += 24) {
    if (mapId === 'city' && (Math.abs(gz) % 120 < 22 || Math.abs(Math.abs(gz) - 480) < 22)) continue;
    for (const side of [-1, 1] as Array<-1 | 1>) {
      const gx = HIGHWAY_X + side * 7.6;
      const gy = getTerrainHeight(gx, gz, mapId);
      const dM = Math.hypot(gx, gz);
      guardRails.push({
        x: gx,
        y: gy,
        z: gz,
        side,
        distM: dM,
        arrivalS: getShockArrivalTime(dM, activeYieldKt),
        peakPsi: getPeakOverpressurePsi(dM, activeYieldKt),
        seed: rand(),
      });
    }
  }
  const guardMesh = new THREE.InstancedMesh(guardGeo, instMat, guardRails.length);
  guardMesh.frustumCulled = false;
  guardMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  group.add(guardMesh);

  // ---- 3. Telephone Poles & 3D Sagging Catenary Wires ----
  const poleX = HIGHWAY_X - 10.6;
  const poleZs: number[] = [];
  // Dense 45 m pole spacing through the 4 km cut [-1350 .. +1350]
  for (let pz = -1350; pz <= 1350; pz += 45) poleZs.push(pz);
  // Sparse connector runs + dense pole spans past each Colorado town
  for (const townZ of [
    SITES.co_starkville.z,
    SITES.co_salida.z,
    SITES.co_silverton.z,
    SITES.co_trinidad.z,
  ]) {
    for (let pz = townZ - 360; pz <= townZ + 360; pz += 45) poleZs.push(pz);
  }
  poleZs.sort((a, b) => a - b);

  const poles: PoleData[] = [];
  for (let i = 0; i < poleZs.length; i++) {
    const pz = poleZs[i];
    const py = getTerrainHeight(poleX, pz, mapId);
    const dM = Math.hypot(poleX, pz);
    const outX = poleX / dM;
    const outZ = pz / dM;
    poles.push({
      x: poleX,
      y: py,
      z: pz,
      distM: dM,
      arrivalS: getShockArrivalTime(dM, activeYieldKt),
      peakPsi: getPeakOverpressurePsi(dM, activeYieldKt),
      outX,
      outZ,
      fallAxis: new THREE.Vector3(-outZ, 0, outX).normalize(),
      seed: rand(),
    });
  }

  const poleGeo = buildPoleGeometry();
  disposableGeos.push(poleGeo);
  const poleMesh = new THREE.InstancedMesh(poleGeo, instMat, poles.length);
  poleMesh.frustumCulled = false;
  poleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  group.add(poleMesh);

  // Build spans between consecutive nearby poles (span <= 60 m)
  const spans: WireSpanData[] = [];
  for (let i = 0; i < poles.length - 1; i++) {
    const a = poles[i];
    const b = poles[i + 1];
    const dz = b.z - a.z;
    if (dz > 60) continue;
    const midZ = 0.5 * (a.z + b.z);
    const dM = Math.hypot(poleX, midZ);
    const peakPsi = getPeakOverpressurePsi(dM, activeYieldKt);
    spans.push({
      x: poleX,
      y: 0.5 * (a.y + b.y) + 8.05,
      z0: a.z,
      length: dz,
      midZ,
      distM: dM,
      arrivalS: getShockArrivalTime(dM, activeYieldKt),
      peakPsi,
      snaps: peakPsi >= 1.35 || a.peakPsi >= 2.2 || b.peakPsi >= 2.2,
      seed: rand(),
    });
  }

  const wireWholeGeo = buildWireSpanGeometry();
  const wireSnapGeo = buildSnappedWireHalfGeometry();
  disposableGeos.push(wireWholeGeo, wireSnapGeo);

  const wireWholeMesh = new THREE.InstancedMesh(wireWholeGeo, instMat, spans.length);
  wireWholeMesh.frustumCulled = false;
  wireWholeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  group.add(wireWholeMesh);

  const wireSnapMesh = new THREE.InstancedMesh(wireSnapGeo, instMat, spans.length * 2);
  wireSnapMesh.frustumCulled = false;
  wireSnapMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  group.add(wireSnapMesh);

  // ---- 4. Live Moving 1940s Highway Traffic (Sedans, Pickups, Cargo Trucks) ----
  const carPalette = [
    0x334154, 0x6b2f2c, 0x454f44, 0x2c3036, 0x5d4c3b, 0x3b4d48, 0x765a3c, 0x4a3b4f,
  ];
  const vehicles: HighwayVehicle[] = [];
  const kindCounts: Record<VehicleKind, number> = { sedan: 0, pickup: 0, truck: 0 };

  const pushVehicle = (kind: VehicleKind, zMin: number, zMax: number, z0: number, dir: 1 | -1) => {
    const laneX = dir === -1 ? HIGHWAY_X + 3.0 : HIGHWAY_X - 3.0;
    const v: HighwayVehicle = {
      kind,
      slotIndex: kindCounts[kind]++,
      laneX,
      dir,
      speed: kind === 'truck' ? 16.5 + rand() * 4.5 : 21.0 + rand() * 7.5,
      zMin,
      zMax,
      z0,
      color: new THREE.Color(carPalette[Math.floor(rand() * carPalette.length)]),
      seed: rand(),
      hitTime: 0,
      hitZ: z0,
      hitDistM: Math.hypot(laneX, z0),
      hitPsi: 0,
      headlightZ: kind === 'truck' ? -3.38 : kind === 'pickup' ? -2.76 : -2.52,
    };
    solveVehicleHit(v, activeYieldKt);
    vehicles.push(v);
  };

  // 26 cars actively cruising past the 4 km showcase (z in [-1800, +1800])
  for (let i = 0; i < 26; i++) {
    const kind: VehicleKind = i % 5 === 0 ? 'truck' : i % 3 === 0 ? 'pickup' : 'sedan';
    const dir: 1 | -1 = i % 2 === 0 ? -1 : 1;
    const z0 = -1650 + (i / 26) * 3300 + (rand() - 0.5) * 60;
    pushVehicle(kind, -1800, 1800, z0, dir);
  }
  // Traffic passing the 4 Colorado towns (14 km, 28 km, 54 km, 86 km)
  for (const tz of [
    SITES.co_starkville.z,
    SITES.co_salida.z,
    SITES.co_silverton.z,
    SITES.co_trinidad.z,
  ]) {
    for (let i = 0; i < 4; i++) {
      const kind: VehicleKind = i === 0 ? 'truck' : i === 1 ? 'pickup' : 'sedan';
      const dir: 1 | -1 = i % 2 === 0 ? -1 : 1;
      pushVehicle(kind, tz - 800, tz + 800, tz - 520 + i * 340, dir);
    }
  }

  const sedanGeo = buildSedanGeometry();
  const pickupGeo = buildPickupGeometry();
  const truckGeo = buildTruckGeometry();
  const hlGeo = new THREE.BoxGeometry(0.24, 0.20, 0.14);
  disposableGeos.push(sedanGeo, pickupGeo, truckGeo, hlGeo);

  const sedanMesh = new THREE.InstancedMesh(sedanGeo, instMat, Math.max(1, kindCounts.sedan));
  const pickupMesh = new THREE.InstancedMesh(pickupGeo, instMat, Math.max(1, kindCounts.pickup));
  const truckMesh = new THREE.InstancedMesh(truckGeo, instMat, Math.max(1, kindCounts.truck));
  const headlightMesh = new THREE.InstancedMesh(hlGeo, headlightMat, vehicles.length * 2);

  for (const m of [sedanMesh, pickupMesh, truckMesh, headlightMesh]) {
    m.frustumCulled = false;
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    group.add(m);
  }

  for (let i = 0; i < vehicles.length; i++) {
    const v = vehicles[i];
    const targetMesh =
      v.kind === 'sedan' ? sedanMesh : v.kind === 'pickup' ? pickupMesh : truckMesh;
    targetMesh.setColorAt(v.slotIndex, v.color);
  }
  if (sedanMesh.instanceColor) sedanMesh.instanceColor.needsUpdate = true;
  if (pickupMesh.instanceColor) pickupMesh.instanceColor.needsUpdate = true;
  if (truckMesh.instanceColor) truckMesh.instanceColor.needsUpdate = true;

  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    for (let i = 0; i < signs.length; i++) {
      const s = signs[i];
      s.arrivalS = getShockArrivalTime(s.distM, activeYieldKt);
      s.peakPsi = getPeakOverpressurePsi(s.distM, activeYieldKt);
    }
    for (let i = 0; i < guardRails.length; i++) {
      const g = guardRails[i];
      g.arrivalS = getShockArrivalTime(g.distM, activeYieldKt);
      g.peakPsi = getPeakOverpressurePsi(g.distM, activeYieldKt);
    }
    for (let i = 0; i < poles.length; i++) {
      const p = poles[i];
      p.arrivalS = getShockArrivalTime(p.distM, activeYieldKt);
      p.peakPsi = getPeakOverpressurePsi(p.distM, activeYieldKt);
    }
    for (let i = 0; i < spans.length; i++) {
      const sp = spans[i];
      sp.arrivalS = getShockArrivalTime(sp.distM, activeYieldKt);
      sp.peakPsi = getPeakOverpressurePsi(sp.distM, activeYieldKt);
      const endLeftPsi = poles[i]?.peakPsi ?? sp.peakPsi;
      const endRightPsi = poles[i + 1]?.peakPsi ?? sp.peakPsi;
      sp.snaps = sp.peakPsi >= 1.35 || endLeftPsi >= 2.2 || endRightPsi >= 2.2;
    }
    for (let i = 0; i < vehicles.length; i++) {
      solveVehicleHit(vehicles[i], activeYieldKt);
    }
  };

  // Pre-allocated scratch objects (zero allocations in update())
  const _pos = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _q2 = new THREE.Quaternion();
  const _scale = new THREE.Vector3();
  const _mat = new THREE.Matrix4();
  const _zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
  const _axisX = new THREE.Vector3(1, 0, 0);
  const _axisY = new THREE.Vector3(0, 1, 0);
  const _axisZ = new THREE.Vector3(0, 0, 1);
  const _hlLocal = new THREE.Vector3();

  const update = (blast: BlastState, wallTime: number, dawnProgress: number) => {
    if (Math.abs(blast.yieldKt - activeYieldKt) > 1e-4) {
      setYield(blast.yieldKt);
    }

    const t = blast.t;
    const ablateR = blast.detonated && blast.yieldKt > 30 ? blast.earlyFireballRadius * 1.02 : 0;
    sharedUniforms.uThermalDose.value = blast.thermalDose;
    sharedUniforms.uAblateRadius.value = ablateR;
    sharedUniforms.uScorchRadius.value = blast.scorchRadius;
    sharedUniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    sharedUniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    sharedUniforms.uFlashIntensity.value = blast.flashIntensity;
    sharedUniforms.uVioletGlow.value = blast.violetGlow;
    sharedUniforms.uDawnProgress.value = dawnProgress;

    // 1. Update breakable signs
    for (let i = 0; i < signs.length; i++) {
      const s = signs[i];
      if (ablateR > s.distM) {
        s.mesh.visible = false;
        continue;
      }
      s.mesh.visible = true;
      const dt = t - s.arrivalS;
      if (dt <= 0 || s.peakPsi < s.minPsi) {
        s.mesh.position.copy(s.basePos);
        s.mesh.quaternion.copy(s.baseQuat);
      } else {
        const f = smoothstep(0, 0.85, dt);
        const lean = s.peakPsi >= 1.6 ? Math.PI * 0.48 : clamp(s.peakPsi * 0.28, 0.12, 0.72);
        s.mesh.quaternion.setFromAxisAngle(s.axis, f * lean).multiply(s.baseQuat);
        s.mesh.position.set(
          s.basePos.x + s.outX * Math.sin(f * lean) * 0.35,
          s.basePos.y,
          s.basePos.z + s.outZ * Math.sin(f * lean) * 0.35
        );
      }
    }

    // 2. Update 4 km guardrails
    for (let i = 0; i < guardRails.length; i++) {
      const g = guardRails[i];
      if (ablateR > g.distM) {
        guardMesh.setMatrixAt(i, _zeroMat);
        continue;
      }
      const dt = t - g.arrivalS;
      _pos.set(g.x, g.y, g.z);
      _quat.identity();
      _scale.set(1, 1, 1);
      if (dt > 0 && g.peakPsi >= 1.6) {
        const f = smoothstep(0, 0.65, dt);
        const twist = (0.35 + g.seed * 0.65) * clamp((g.peakPsi - 1.4) * 0.18, 0.18, 1.35);
        _pos.x -= f * (0.45 + g.seed * 1.4);
        _quat.setFromAxisAngle(_axisZ, f * twist);
      }
      _mat.compose(_pos, _quat, _scale);
      guardMesh.setMatrixAt(i, _mat);
    }
    guardMesh.instanceMatrix.needsUpdate = true;

    // 3. Update Telephone Poles
    for (let i = 0; i < poles.length; i++) {
      const p = poles[i];
      if (ablateR > p.distM) {
        poleMesh.setMatrixAt(i, _zeroMat);
        continue;
      }
      const dt = t - p.arrivalS;
      _pos.set(p.x, p.y, p.z);
      _scale.set(1, 1, 1);
      if (dt <= 0 || p.peakPsi < 0.38) {
        _quat.identity();
      } else if (p.peakPsi >= 2.2) {
        // Pole snaps outward away from Ground Zero with ground bounce
        const f = smoothstep(0, 1.05, dt);
        const bounce = Math.exp(-dt * 3.4) * Math.sin(dt * 9.5) * 0.08 * smoothstep(0.55, 0.95, dt);
        const ang = f * Math.PI * 0.47 - bounce;
        _quat.setFromAxisAngle(p.fallAxis, ang);
      } else {
        // Light-to-moderate blast: pole whips & sways then holds slight lean
        const amp = clamp((p.peakPsi - 0.35) * 0.14, 0.04, 0.34);
        const permLean = p.peakPsi >= 0.95 ? amp * 0.45 : amp * 0.12;
        const sway = permLean + Math.exp(-dt * 1.35) * Math.sin(dt * 6.5 + p.seed * 4.0) * amp;
        _quat.setFromAxisAngle(p.fallAxis, sway);
      }
      _mat.compose(_pos, _quat, _scale);
      poleMesh.setMatrixAt(i, _mat);
    }
    poleMesh.instanceMatrix.needsUpdate = true;

    // 4. Update 3D Sagging & Snapping Telephone Wires
    for (let i = 0; i < spans.length; i++) {
      const sp = spans[i];
      if (ablateR > sp.distM) {
        wireWholeMesh.setMatrixAt(i, _zeroMat);
        wireSnapMesh.setMatrixAt(i * 2, _zeroMat);
        wireSnapMesh.setMatrixAt(i * 2 + 1, _zeroMat);
        continue;
      }
      const dt = t - sp.arrivalS;
      if (dt <= 0 || !sp.snaps) {
        // Intact span (whips dynamically if light/moderate blast passes)
        wireSnapMesh.setMatrixAt(i * 2, _zeroMat);
        wireSnapMesh.setMatrixAt(i * 2 + 1, _zeroMat);

        _pos.set(sp.x, sp.y, sp.z0);
        let whipRoll = 0;
        let sagMul = 1.0;
        if (dt > 0 && sp.peakPsi >= 0.36) {
          const amp = clamp(sp.peakPsi * 0.38, 0.14, 0.72);
          whipRoll = Math.exp(-dt * 1.15) * Math.sin(dt * 9.5 + sp.seed * 5.0) * amp;
          sagMul = 1.0 + Math.exp(-dt * 1.2) * Math.sin(dt * 7.2) * 0.42;
        }
        _quat.setFromAxisAngle(_axisZ, whipRoll);
        _scale.set(1, sagMul, sp.length);
        _mat.compose(_pos, _quat, _scale);
        wireWholeMesh.setMatrixAt(i, _mat);
      } else {
        // Snapped span: hide intact span, drop & whip the two broken half-wires!
        wireWholeMesh.setMatrixAt(i, _zeroMat);

        const fDrop = smoothstep(0, 0.9, dt);
        const flutter = Math.exp(-dt * 0.8) * Math.sin(dt * 8.5 + sp.seed * 6.0) * 0.22;
        const dropPitch = fDrop * 1.38 + flutter * 0.35;

        // First half-span attached at z0 extending +Z
        _pos.set(sp.x, sp.y, sp.z0);
        _quat.setFromAxisAngle(_axisX, dropPitch);
        _q2.setFromAxisAngle(_axisY, -fDrop * 0.42 + flutter);
        _quat.multiply(_q2);
        _scale.set(1, 1, sp.length);
        _mat.compose(_pos, _quat, _scale);
        wireSnapMesh.setMatrixAt(i * 2, _mat);

        // Second half-span attached at z0 + length extending -Z
        _pos.set(sp.x, sp.y, sp.z0 + sp.length);
        _quat.setFromAxisAngle(_axisY, Math.PI + fDrop * 0.42 - flutter);
        _q2.setFromAxisAngle(_axisX, dropPitch);
        _quat.multiply(_q2);
        _scale.set(1, 1, sp.length);
        _mat.compose(_pos, _quat, _scale);
        wireSnapMesh.setMatrixAt(i * 2 + 1, _mat);
      }
    }
    wireWholeMesh.instanceMatrix.needsUpdate = true;
    wireSnapMesh.instanceMatrix.needsUpdate = true;

    // 5. Update Live Moving & Blast-Damaged 1940s Highway Vehicles
    for (let i = 0; i < vehicles.length; i++) {
      const v = vehicles[i];
      const targetMesh =
        v.kind === 'sedan' ? sedanMesh : v.kind === 'pickup' ? pickupMesh : truckMesh;

      if (ablateR > v.hitDistM && t >= v.hitTime - 0.5) {
        targetMesh.setMatrixAt(v.slotIndex, _zeroMat);
        headlightMesh.setMatrixAt(i * 2, _zeroMat);
        headlightMesh.setMatrixAt(i * 2 + 1, _zeroMat);
        continue;
      }

      const baseYaw = v.dir === -1 ? 0 : Math.PI;
      let wx = v.laneX;
      let wz = v.hitZ;
      let wy = getTerrainHeight(wx, wz, mapId);
      let yaw = baseYaw;
      let roll = 0;
      let pitch = 0;
      let headlightsOn = true;

      if (!blast.detonated || t < v.hitTime) {
        wz = evalCruiseZ(v, t);
        wy = getTerrainHeight(wx, wz, mapId);
        // Subtle gentle suspension bounce on highway joints
        wy += Math.abs(Math.sin(wz * 0.14)) * 0.025;
      } else {
        const dt = t - v.hitTime;
        const hitBaseY = getTerrainHeight(v.laneX, v.hitZ, mapId);
        if (v.hitPsi >= 3.8) {
          // Heavy blast: car hurled sideways off the road, tumbling into the ditch
          const f = smoothstep(0, 1.85, dt);
          const toss = clamp(Math.sqrt(v.hitPsi / 3.8) * 14.0, 12.0, 34.0);
          wx = v.laneX - f * toss;
          wz = v.hitZ + v.dir * (1 - Math.exp(-dt * 1.4)) * 9.0 + (v.seed - 0.5) * f * 8.0;
          const arc = Math.sin(Math.min(f * 1.15, 1) * Math.PI) * clamp(v.hitPsi * 0.55, 1.8, 5.5);
          const bounce = Math.abs(Math.sin(dt * 3.8)) * Math.exp(-dt * 1.9) * 0.9;
          wy = getTerrainHeight(wx, wz, mapId) + arc + bounce + 0.35 * f;
          yaw = baseYaw + f * (1.2 + v.seed * 2.4);
          roll = f * (Math.PI * (v.seed > 0.5 ? 1.0 : 0.52) + (v.seed - 0.5) * 0.4);
          pitch = Math.sin(f * Math.PI) * 0.45;
          headlightsOn = dt < 0.25;
        } else if (v.hitPsi >= 1.1) {
          // Moderate blast: car skids sideways onto shoulder & spins
          const drag = 1 - Math.exp(-dt * 1.15);
          const skid = clamp((v.hitPsi - 0.8) * 3.6, 3.8, 12.0);
          wx = v.laneX - drag * skid;
          wz = v.hitZ + v.dir * (1 - Math.exp(-dt * 1.6)) * 12.0;
          const hop = Math.abs(Math.sin(dt * 4.8)) * Math.exp(-dt * 2.1) * 0.55;
          wy = Math.max(hitBaseY, getTerrainHeight(wx, wz, mapId)) + hop;
          yaw = baseYaw + drag * ((v.seed > 0.5 ? 1 : -1) * (0.65 + v.seed * 1.15));
          roll = Math.exp(-dt * 1.8) * Math.sin(dt * 7.5) * 0.28 + drag * 0.09;
          headlightsOn = v.hitPsi < 2.2 || dt < 0.35;
        } else if (v.hitPsi >= 0.38) {
          // Light blast (e.g. 50 Mt at 86 km Trinidad ~0.53 psi): car swerves & rocks on suspension, keeps rolling
          const swerveEnv = Math.exp(-dt * 0.85) * Math.sin(dt * 3.2);
          const rock = Math.exp(-dt * 1.9) * Math.sin(dt * 9.5) * clamp(v.hitPsi * 0.26, 0.08, 0.22);
          const brakeLag = 1.8 * (1 - Math.exp(-dt * 0.9));
          wz = evalCruiseZ(v, t - brakeLag * 0.35);
          wx = v.laneX - clamp(swerveEnv * 1.35, -1.6, 1.8);
          wy = getTerrainHeight(wx, wz, mapId);
          yaw = baseYaw + swerveEnv * 0.14;
          roll = rock;
        } else {
          wz = evalCruiseZ(v, t);
          wy = getTerrainHeight(wx, wz, mapId);
        }
      }

      _pos.set(wx, wy, wz);
      _quat.setFromAxisAngle(_axisY, yaw);
      if (Math.abs(roll) > 0.001) {
        _q2.setFromAxisAngle(_axisZ, roll);
        _quat.multiply(_q2);
      }
      if (Math.abs(pitch) > 0.001) {
        _q2.setFromAxisAngle(_axisX, pitch);
        _quat.multiply(_q2);
      }
      _scale.set(1, 1, 1);
      _mat.compose(_pos, _quat, _scale);
      targetMesh.setMatrixAt(v.slotIndex, _mat);

      if (headlightsOn) {
        const hlY = v.kind === 'truck' ? 0.88 : 0.62;
        const hlX = v.kind === 'truck' ? 0.78 : 0.64;
        for (let hSide = 0; hSide < 2; hSide++) {
          _hlLocal.set(hSide === 0 ? -hlX : hlX, hlY, v.headlightZ).applyQuaternion(_quat).add(_pos);
          _mat.compose(_hlLocal, _quat, _scale);
          headlightMesh.setMatrixAt(i * 2 + hSide, _mat);
        }
      } else {
        headlightMesh.setMatrixAt(i * 2, _zeroMat);
        headlightMesh.setMatrixAt(i * 2 + 1, _zeroMat);
      }
    }
    sedanMesh.instanceMatrix.needsUpdate = true;
    pickupMesh.instanceMatrix.needsUpdate = true;
    truckMesh.instanceMatrix.needsUpdate = true;
    headlightMesh.instanceMatrix.needsUpdate = true;

    void wallTime;
  };

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
  };

  return { group, update, setYield, dispose };
}
