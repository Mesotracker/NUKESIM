import * as THREE from 'three';
import {
  BURST_HEIGHT_M,
  BlastState,
  MapId,
  SITES,
  TOWER_HEIGHT_M,
  YIELD_KT,
  clamp,
  getPeakOverpressurePsi,
  getRecordingCamerasForMap,
  getShockArrivalTime,
  lerp,
  mulberry32,
  resolveRecordingCamera,
  smoothstep,
} from './physics';
import { getTerrainHeight } from './terrain';
import { VoxelBuilder } from './voxelBuilder';

/**
 * Deterministic orbital pose for the two B-29 observation bombers.
 * Aircraft 0 carries CAM-07 (B-29 BELLY CAM) at ~5.6 km altitude and ~13.8 km standoff radius.
 */
export function getB29OrbitPose(
  index: number,
  simTime: number,
  yieldKt: number,
  outPos: THREE.Vector3,
  outDir?: THREE.Vector3
): void {
  const isLead = index === 0;
  const radius = isLead ? 13800 : 19200;
  const baseAlt = isLead ? 5600 : 7400;
  const baseAz = isLead ? Math.atan2(9750, -9750) : Math.atan2(9750, -9750) + 1.85;
  const omega = isLead ? 0.0115 : -0.0086; // ~160-165 m/s (~315 kt) realistic bomber cruise
  const az = baseAz + simTime * omega;
  const slantDist = Math.hypot(radius, baseAlt);
  const shockArr = getShockArrivalTime(slantDist, yieldKt);
  const dtShock = simTime - shockArr;
  const psi = getPeakOverpressurePsi(slantDist, yieldKt);
  const bump =
    dtShock > 0 && dtShock < 3.5
      ? Math.exp(-dtShock * 2.2) * Math.sin(dtShock * 11.0) * clamp(psi * 14.0, 4.0, 65.0)
      : 0;

  const px = Math.cos(az) * radius;
  const pz = Math.sin(az) * radius;
  const py = baseAlt + Math.sin(simTime * 0.25 + index) * 14.0 + bump;
  outPos.set(px, py, pz);

  if (outDir) {
    // Tangent forward vector along orbit
    const sgn = omega >= 0 ? 1 : -1;
    outDir.set(-Math.sin(az) * sgn, 0, Math.cos(az) * sgn).normalize();
  }
}

const STRUCT_VERT = /* glsl */ `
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

const STRUCT_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uAblateRadius;
  uniform float uEnableAblation;
  uniform float uScorchRadius;
  uniform vec3 uBurstOrigin;
  uniform float uFloodlightsOn;
  uniform float uDawnProgress;
  uniform float uThermalDose;

  uniform vec3 uFireballPos;
  uniform vec3 uFireballColor;
  uniform float uFlashIntensity;
  uniform float uVioletGlow;

  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;
  uniform float uCityMode;

  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  void main() {
    float ablateGlow = 0.0;
    if (uEnableAblation > 0.5 && uAblateRadius > 0.1) {
      float dBurst = length(vWorldPos - uBurstOrigin);
      if (dBurst < uAblateRadius) discard;
      float edge = uAblateRadius + max(1.8, uAblateRadius * 0.12);
      ablateGlow = (1.0 - smoothstep(uAblateRadius, edge, dBurst)) * 3.6;
    }

    vec3 N = normalize(vNormal);
    vec3 albedo = vColor;

    // Thermal scorching scaled by weapon yield
    float rGZ = length(vWorldPos.xz);
    float scorch = (1.0 - smoothstep(uScorchRadius * 0.25, max(uScorchRadius * 1.15, 920.0), rGZ)) * uThermalDose * 0.52;
    albedo = mix(albedo, albedo * vec3(0.28, 0.23, 0.20), scorch);

    // Pre-dawn hemisphere + eastern dawn sun
    vec3 skyAmb = mix(vec3(0.14, 0.20, 0.34), vec3(0.22, 0.29, 0.43), uDawnProgress);
    vec3 gndAmb = vec3(0.09, 0.075, 0.065);
    vec3 lighting = mix(gndAmb, skyAmb, N.y * 0.5 + 0.5) * 1.45;

    vec3 dawnDir = normalize(vec3(0.92, 0.28, -0.28));
    lighting += vec3(1.0, 0.60, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.34, 0.62, uDawnProgress);

    // Blazing radial nuclear flash illumination
    if (uFlashIntensity > 0.001) {
      vec3 toB = uFireballPos - vWorldPos;
      float dB = length(toB);
      vec3 L = toB / max(dB, 0.001);
      float ndl = clamp(dot(N, L) * 0.92 + 0.14, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 5200.0, 1.42));
      float closeBoost = 1.0 + 1.9 / (1.0 + dB / 700.0);
      lighting += uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 3.05;
      lighting += vec3(0.54, 0.28, 0.88) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.68;
    }

    // Warm tungsten floodlights on Shot Tower before detonation
    if (uFloodlightsOn > 0.01 && rGZ < 115.0) {
      float radFade = exp(-pow(max(0.0001, rGZ) / 46.0, 1.7));
      float upFade = 1.0 - smoothstep(26.0, 42.0, vWorldPos.y);
      float upBounce = 0.55 + 0.45 * max(0.0, -N.y * 0.5 + 0.5);
      lighting += vec3(1.25, 0.86, 0.46) * radFade * upFade * upBounce * uFloodlightsOn * 1.15;
      // Extra warm tungsten bounce right around the top Gadget cab
      float dCab = length(vWorldPos - vec3(0.0, 29.0, 0.0));
      lighting += vec3(1.25, 0.88, 0.48) * exp(-dCab / 8.5) * uFloodlightsOn * 1.05;
    }

    // Warm local lights at S-10000, McDonald Ranch, and Jumbo
    float dS10 = length(vWorldPos.xz - vec2(0.0, 9144.0));
    if (dS10 < 72.0) {
      lighting += vec3(1.15, 0.78, 0.40) * exp(-pow(max(0.0001, dS10) / 26.0, 1.75)) * 0.88;
    }
    if (uCityMode < 0.5) {
      float dRanch = length(vWorldPos.xz - vec2(1420.0, 2888.0));
      if (dRanch < 52.0) {
        lighting += vec3(1.1, 0.72, 0.34) * exp(-pow(max(0.0001, dRanch) / 22.0, 1.75)) * 0.62;
      }
      float dJumbo = length(vWorldPos.xz - vec2(-518.0, -518.0));
      if (dJumbo < 48.0) {
        lighting += vec3(1.15, 0.80, 0.42) * exp(-pow(max(0.0001, dJumbo) / 20.0, 1.75)) * 0.72 * (1.0 - smoothstep(0.95, 1.15, uTime));
      }
    }

    vec3 col = albedo * lighting + vec3(1.0, 0.92, 0.76) * ablateGlow;

    // Matching directional aerial perspective
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 22500.0, 1.48)), 0.0, 0.92);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

// Helper: add a crisp WWII Willys Jeep (centered at cx, cz, resting on y, facing +Z or yawed)
function addWillysJeep(vb: VoxelBuilder, cx: number, y: number, cz: number, facing: 'N' | 'S' | 'E' | 'W' = 'N'): void {
  const rot = facing === 'N' ? 0 : facing === 'S' ? Math.PI : facing === 'E' ? -Math.PI / 2 : Math.PI / 2;
  const cos = Math.round(Math.cos(rot));
  const sin = Math.round(Math.sin(rot));
  const box = (lx: number, ly: number, lz: number, w: number, h: number, d: number, col: number) => {
    const rx = lx * cos - lz * sin;
    const rz = lx * sin + lz * cos;
    const rw = cos !== 0 ? w : d;
    const rd = cos !== 0 ? d : w;
    vb.addCentered(cx + rx, y + ly, cz + rz, rw, h, rd, col, 0.04);
  };
  const od = 0x4c563f;
  const odDark = 0x3b4331;
  const tire = 0x1d1f21;
  // 4 tires
  box(-0.76, 0, -1.05, 0.34, 0.68, 0.68, tire);
  box(0.76, 0, -1.05, 0.34, 0.68, 0.68, tire);
  box(-0.76, 0, 1.05, 0.34, 0.68, 0.68, tire);
  box(0.76, 0, 1.05, 0.34, 0.68, 0.68, tire);
  // Lower chassis & fenders
  box(0, 0.38, 0, 1.56, 0.56, 3.2, odDark);
  // Hood (front is -Z in local frame)
  box(0, 0.90, -0.78, 1.44, 0.42, 1.38, od);
  // Front grille slats
  box(0, 0.88, -1.48, 1.18, 0.38, 0.14, 0x2c3225);
  // Windshield frame
  box(0, 1.30, -0.10, 1.44, 0.58, 0.14, od);
  box(0, 1.38, -0.10, 1.24, 0.40, 0.18, 0x24303a);
  // Rear cargo tub & seats
  box(-0.62, 0.90, 0.72, 0.24, 0.44, 1.62, od);
  box(0.62, 0.90, 0.72, 0.24, 0.44, 1.62, od);
  box(0, 0.90, 1.45, 1.48, 0.44, 0.22, od);
  box(-0.34, 0.92, 0.35, 0.46, 0.46, 0.46, 0x625a46);
  box(0.34, 0.92, 0.35, 0.46, 0.46, 0.46, 0x625a46);
  // Spare tire on back
  box(0, 0.68, 1.68, 0.64, 0.64, 0.28, tire);
  // Whip antenna
  box(0.64, 1.32, 1.42, 0.08, 1.55, 0.08, 0x2a2c2e);
}

// Helper: add a microvoxel human observer figure (optional Oppenheimer porkpie hat!)
function addObserver(
  vb: VoxelBuilder,
  cx: number,
  y: number,
  cz: number,
  coatHex: number,
  isOppenheimer = false
): void {
  // Boots / legs
  vb.addCentered(cx - 0.13, y, cz, 0.20, 0.82, 0.22, 0x3b362d, 0.03);
  vb.addCentered(cx + 0.13, y, cz, 0.20, 0.82, 0.22, 0x3b362d, 0.03);
  // Coat / torso
  vb.addCentered(cx, y + 0.80, cz, 0.54, 0.68, 0.30, coatHex, 0.04);
  // Raised arms holding dark welder's glass toward north (-Z)
  vb.addCentered(cx - 0.28, y + 1.18, cz - 0.16, 0.16, 0.38, 0.36, coatHex, 0.03);
  vb.addCentered(cx + 0.28, y + 1.18, cz - 0.16, 0.16, 0.38, 0.36, coatHex, 0.03);
  // Welder's glass plate
  vb.addCentered(cx, y + 1.50, cz - 0.36, 0.46, 0.28, 0.06, 0x16241b, 0.02);
  // Head
  vb.addCentered(cx, y + 1.48, cz, 0.28, 0.28, 0.28, 0xc79e82, 0.03);
  if (isOppenheimer) {
    // Iconic pale porkpie hat!
    vb.addCentered(cx, y + 1.74, cz, 0.52, 0.08, 0.52, 0xc9bea6, 0.02);
    vb.addCentered(cx, y + 1.82, cz, 0.32, 0.12, 0.32, 0xc2b69c, 0.02);
    vb.addCentered(cx, y + 1.81, cz, 0.34, 0.05, 0.34, 0x2b2824, 0.01);
  } else {
    vb.addCentered(cx, y + 1.74, cz, 0.32, 0.10, 0.34, 0x4c483d, 0.03);
  }
}

// Helper: add a WWII 2.5-ton CCKW cargo truck
function addCargoTruck(vb: VoxelBuilder, cx: number, y: number, cz: number, facing: 'N' | 'S' | 'E' | 'W' = 'N'): void {
  const rot = facing === 'N' ? 0 : facing === 'S' ? Math.PI : facing === 'E' ? -Math.PI / 2 : Math.PI / 2;
  const cos = Math.round(Math.cos(rot));
  const sin = Math.round(Math.sin(rot));
  const box = (lx: number, ly: number, lz: number, w: number, h: number, d: number, col: number) => {
    const rx = lx * cos - lz * sin;
    const rz = lx * sin + lz * cos;
    const rw = cos !== 0 ? w : d;
    const rd = cos !== 0 ? d : w;
    vb.addCentered(cx + rx, y + ly, cz + rz, rw, h, rd, col, 0.04);
  };
  const od = 0x4c563f;
  const odD = 0x3b4331;
  for (const tz of [-2.2, 0.85, 2.15]) {
    box(-1.05, 0, tz, 0.44, 0.94, 0.94, 0x1a1c1e);
    box(1.05, 0, tz, 0.44, 0.94, 0.94, 0x1a1c1e);
  }
  box(0, 0.56, 0, 2.1, 0.68, 6.2, odD);
  box(0, 1.24, -2.05, 1.9, 0.85, 1.7, od);
  box(0, 1.24, -0.75, 2.0, 1.48, 1.25, od);
  box(0, 1.98, -1.35, 1.65, 0.56, 0.16, 0x202b34);
  box(0, 1.24, 1.45, 2.2, 0.76, 3.6, od);
  box(0, 2.0, 1.45, 2.15, 1.18, 3.45, 0x6b674f);
}

interface DebrisPiece {
  origin: THREE.Vector3;
  vel: THREE.Vector3;
  rotAxis: THREE.Vector3;
  rotSpeed: number;
  scale: THREE.Vector3;
  color: THREE.Color;
  siteDistM: number;
  offsetS: number;
  minPsi: number;
  spawnTime: number;
  groundY: number;
  drag: number;
  maxLife: number;
}

interface PoleEntry {
  group: THREE.Group;
  distM: number;
  arrivalS: number;
  dirX: number;
  dirZ: number;
  snapStrength: number;
  vaporized: boolean;
}

interface BridgeEntry {
  group: THREE.Group;
  superstructure: THREE.Object3D;
  distM: number;
  arrivalS: number;
  outX: number;
  outZ: number;
  minPsi: number;
}

export interface B29FlightOverride {
  pos: THREE.Vector3;
  yaw: number;
  pitch: number;
  roll: number;
  hideModel?: boolean;
}

export interface StructuresSystem {
  group: THREE.Group;
  guyWireAnchors: Array<{ top: THREE.Vector3; bottom: THREE.Vector3; dir: THREE.Vector3; length: number }>;
  update: (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    b29Flight?: B29FlightOverride | null
  ) => void;
  setYield: (yieldKt: number) => void;
  dispose: () => void;
}

export function createStructuresSystem(
  mapId: MapId = 'desert',
  initialYieldKt = YIELD_KT
): StructuresSystem {
  const group = new THREE.Group();
  group.name = 'TrinityStructures';
  let activeYieldKt = initialYieldKt;

  const sharedUniforms = {
    uTime: { value: -3.0 },
    uAblateRadius: { value: 0.0 },
    uEnableAblation: { value: 0.0 },
    uScorchRadius: { value: 740.0 },
    uBurstOrigin: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFloodlightsOn: { value: 1.0 },
    uDawnProgress: { value: 0.0 },
    uThermalDose: { value: 0.0 },
    uFireballPos: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0.0 },
    uVioletGlow: { value: 0.0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
    uCityMode: { value: mapId === 'city' ? 1.0 : 0.0 },
  };

  const structMat = new THREE.ShaderMaterial({
    vertexShader: STRUCT_VERT,
    fragmentShader: STRUCT_FRAG,
    uniforms: sharedUniforms,
  });

  // Ablating variant for Ground Zero tower & inner fixtures that vaporize inside the fireball
  const ablateUniforms = {
    ...sharedUniforms,
    uAblateRadius: { value: 0.0 },
    uEnableAblation: { value: 1.0 },
  };
  const ablateMat = new THREE.ShaderMaterial({
    vertexShader: STRUCT_VERT,
    fragmentShader: STRUCT_FRAG,
    uniforms: ablateUniforms,
  });

  // Reusable microvoxel architectural helpers
  const addGableBuilding = (
    vb: VoxelBuilder,
    cx: number,
    y: number,
    cz: number,
    w: number,
    h: number,
    d: number,
    wallPalette: number[],
    roofPalette: number[],
    voxelSize = 0.65,
    opts?: {
      roofSteps?: number;
      chimney?: boolean;
      porchSide?: 'N' | 'S' | 'E' | 'W';
      litWindows?: Array<{ x: number; y: number; z: number; sx: number; sy: number; sz: number }>;
      winMat?: THREE.Material;
      parent?: THREE.Group;
      ridgeAlongX?: boolean;
    }
  ) => {
    // Foundation slab
    vb.addCentered(cx, y - 0.35, cz, w + 0.6, 0.55, d + 0.6, 0x7c776e, 0.04);
    const t = Math.min(0.45, voxelSize * 0.68);
    // 4 walls
    vb.addVoxelWall(cx - w * 0.5, y + 0.18, cz - d * 0.5, w, h, t, voxelSize, wallPalette);
    vb.addVoxelWall(cx - w * 0.5, y + 0.18, cz + d * 0.5 - t, w, h, t, voxelSize, wallPalette);
    vb.addVoxelWall(cx - w * 0.5, y + 0.18, cz - d * 0.5 + t, t, h, d - t * 2, voxelSize, wallPalette);
    vb.addVoxelWall(cx + w * 0.5 - t, y + 0.18, cz - d * 0.5 + t, t, h, d - t * 2, voxelSize, wallPalette);

    // Pitched stepped gable roof
    const steps = opts?.roofSteps ?? 5;
    const ridgeX = opts?.ridgeAlongX ?? (w >= d);
    const roofY = y + 0.18 + h;
    for (let s = 0; s < steps; s++) {
      const f = s / steps;
      const rw = ridgeX ? w + 0.9 : Math.max(0.55, (w + 1.0) * (1 - f * 0.88));
      const rd = ridgeX ? Math.max(0.55, (d + 1.0) * (1 - f * 0.88)) : d + 0.9;
      vb.addCentered(cx, roofY + s * 0.34, cz, rw, 0.36, rd, roofPalette[s % roofPalette.length], 0.04);
    }

    // Dark recessed doorway on south or north face
    const doorZ = opts?.porchSide === 'N' ? cz - d * 0.5 - 0.06 : cz + d * 0.5 + 0.06;
    vb.addCentered(cx, y + 0.18, doorZ, 1.15, Math.min(2.25, h * 0.72), 0.22, 0x3b2f24, 0.03);

    // Recessed window bays along long sides
    const numWins = Math.max(1, Math.floor((ridgeX ? w : d) / 3.4));
    for (let i = 0; i < numWins; i++) {
      const off = (i - (numWins - 1) * 0.5) * 3.1;
      if (ridgeX) {
        if (Math.abs(off) < 1.3) continue;
        vb.addCentered(cx + off, y + h * 0.42, cz + d * 0.5 + 0.05, 1.1, 1.05, 0.18, 0x182129, 0.02);
        vb.addCentered(cx + off, y + h * 0.42, cz - d * 0.5 - 0.05, 1.1, 1.05, 0.18, 0x182129, 0.02);
        if (opts?.parent && opts?.winMat && i % 2 === 0) {
          const wg = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.9, 0.12), opts.winMat);
          wg.position.set(cx + off, y + h * 0.42 + 0.45, cz + d * 0.5 + 0.09);
          opts.parent.add(wg);
        }
      } else {
        vb.addCentered(cx + w * 0.5 + 0.05, y + h * 0.42, cz + off, 0.18, 1.05, 1.1, 0x182129, 0.02);
        vb.addCentered(cx - w * 0.5 - 0.05, y + h * 0.42, cz + off, 0.18, 1.05, 1.1, 0x182129, 0.02);
        if (opts?.parent && opts?.winMat && i % 2 === 0) {
          const wg = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.9, 0.95), opts.winMat);
          wg.position.set(cx - w * 0.5 - 0.09, y + h * 0.42 + 0.45, cz + off);
          opts.parent.add(wg);
        }
      }
    }

    if (opts?.chimney) {
      vb.addCentered(cx + w * 0.25, roofY + steps * 0.26, cz - d * 0.2, 0.65, 1.9, 0.65, 0x7e4637, 0.04);
    }

    if (opts?.porchSide === 'N' || opts?.porchSide === 'S') {
      const sgn = opts.porchSide === 'S' ? 1 : -1;
      const pz = cz + sgn * (d * 0.5 + 1.15);
      vb.addCentered(cx, y, pz, w - 0.8, 0.28, 2.3, 0x6f5a45, 0.04);
      vb.addCentered(cx, y + h - 0.25, pz, w - 0.4, 0.24, 2.6, roofPalette[0], 0.04);
      for (const px of [-w * 0.38, -w * 0.14, w * 0.14, w * 0.38]) {
        vb.addCentered(cx + px, y + 0.28, cz + sgn * (d * 0.5 + 2.1), 0.24, h - 0.52, 0.24, 0x5c4836, 0.03);
      }
    }
  };

  const addQuonsetHut = (
    vb: VoxelBuilder,
    cx: number,
    y: number,
    cz: number,
    length: number,
    radius: number,
    alongX = true,
    palette = [0x606870, 0x50575e]
  ) => {
    const segs = 10;
    for (let i = 0; i <= segs; i++) {
      const ang = (i / segs) * Math.PI;
      const off = Math.cos(ang) * radius;
      const hy = Math.sin(ang) * (radius * 1.08);
      if (alongX) {
        vb.addCentered(cx, y + hy, cz + off, length, 0.42, 0.62, palette[i % palette.length], 0.04);
      } else {
        vb.addCentered(cx + off, y + hy, cz, 0.62, 0.42, length, palette[i % palette.length], 0.04);
      }
    }
    if (alongX) {
      vb.addVoxelWall(cx - length * 0.5, y, cz - radius * 0.88, 0.38, radius * 0.92, radius * 1.76, 0.55, [0x585f66, 0x4b5258]);
      vb.addVoxelWall(cx + length * 0.5 - 0.38, y, cz - radius * 0.88, 0.38, radius * 0.92, radius * 1.76, 0.55, [0x585f66, 0x4b5258]);
    } else {
      vb.addVoxelWall(cx - radius * 0.88, y, cz - length * 0.5, radius * 1.76, radius * 0.92, 0.38, 0.55, [0x585f66, 0x4b5258]);
      vb.addVoxelWall(cx - radius * 0.88, y, cz + length * 0.5 - 0.38, radius * 1.76, radius * 0.92, 0.38, 0.55, [0x585f66, 0x4b5258]);
    }
  };

  const addWaterTower = (
    vb: VoxelBuilder,
    cx: number,
    y: number,
    cz: number,
    legH = 9.0,
    tankR = 2.6,
    tankH = 4.2
  ) => {
    const legHalf = tankR * 0.85;
    for (const [sx, sz] of corners) {
      vb.addVoxelLine(
        cx + sx * (legHalf * 1.25), y, cz + sz * (legHalf * 1.25),
        cx + sx * legHalf, y + legH, cz + sz * legHalf,
        0.34, 0x5c4734, 0.78
      );
    }
    for (let ly = legH * 0.33; ly < legH; ly += legH * 0.33) {
      const h = lerp(legHalf * 1.25, legHalf, ly / legH);
      for (let c = 0; c < 4; c++) {
        const [ax, az] = corners[c];
        const [bx, bz] = corners[(c + 1) % 4];
        vb.addVoxelLine(cx + ax * h, y + ly, cz + az * h, cx + bx * h, y + ly, cz + bz * h, 0.22, 0x6b543e);
      }
    }
    vb.addCentered(cx, y + legH, cz, tankR * 2.35, 0.38, tankR * 2.35, 0x524030, 0.04);
    vb.addCylinder(cx, y + legH + 0.35, cz, tankR, tankH, 0.48, [0x8b765b, 0x7a664d, 0x978266], false);
    // Steel hoops around wooden tank
    for (const hy of [0.9, 2.1, 3.3]) {
      vb.addCylinder(cx, y + legH + 0.35 + hy, cz, tankR + 0.14, 0.22, 0.44, [0x454c54], true, 0.38);
    }
    // Conical stepped roof
    for (let s = 0; s < 5; s++) {
      const r = tankR * 1.15 * (1 - s * 0.18);
      vb.addCylinder(cx, y + legH + 0.35 + tankH + s * 0.36, cz, Math.max(0.35, r), 0.38, 0.44, [0x5a626a, 0x4b525a], false);
    }
    // Vertical standpipe
    vb.addCentered(cx, y, cz, 0.52, legH + 0.4, 0.52, 0x4a5057, 0.03);
  };

  // Emissive HDR materials for warm tungsten lights, beacons, and windows
  const makeGlowMat = (hex: number, intensity = 2.0) => {
    const c = new THREE.Color(hex).multiplyScalar(intensity);
    return new THREE.MeshBasicMaterial({ color: c, toneMapped: false });
  };

  const beaconRedMat = makeGlowMat(0xff2a1a, 2.45);
  const beaconAmberMat = makeGlowMat(0xffa629, 1.95);
  const floodHeadMat = makeGlowMat(0xffd28a, 2.1);
  const warmWindowMat = makeGlowMat(0xffb454, 1.55);
  const cabGlowMat = makeGlowMat(0xffc970, 1.85);

  const debrisList: DebrisPiece[] = [];
  const rand = mulberry32(450716);

  const spawnDebrisCluster = (
    cx: number,
    cy: number,
    cz: number,
    groundY: number,
    count: number,
    outDirX: number,
    outDirZ: number,
    speedMin: number,
    speedMax: number,
    liftMin: number,
    liftMax: number,
    spread: number,
    sizeMin: number,
    sizeMax: number,
    palette: number[],
    siteDistM: number,
    flatRatio = 0.45,
    minPsi = 0.8
  ) => {
    const baseArrival = getShockArrivalTime(siteDistM, activeYieldKt);
    for (let i = 0; i < count; i++) {
      const angJitter = (rand() - 0.5) * 1.15;
      const ca = Math.cos(angJitter);
      const sa = Math.sin(angJitter);
      const dx = outDirX * ca - outDirZ * sa;
      const dz = outDirX * sa + outDirZ * ca;
      const spd = lerp(speedMin, speedMax, rand());
      const sx = lerp(sizeMin, sizeMax, rand());
      const sy = sx * lerp(flatRatio, 1.0, rand());
      const sz = sx * lerp(0.55, 1.65, rand());
      const axis = new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize();
      const offsetS = rand() * 0.28;
      debrisList.push({
        origin: new THREE.Vector3(
          cx + (rand() - 0.5) * spread,
          cy + rand() * spread * 0.55,
          cz + (rand() - 0.5) * spread
        ),
        vel: new THREE.Vector3(dx * spd, lerp(liftMin, liftMax, rand()), dz * spd),
        rotAxis: axis,
        rotSpeed: lerp(2.5, 14.0, rand()),
        scale: new THREE.Vector3(sx, sy, sz),
        color: new THREE.Color(palette[Math.floor(rand() * palette.length)]),
        siteDistM,
        offsetS,
        minPsi,
        spawnTime: baseArrival + offsetS,
        groundY,
        drag: lerp(0.28, 0.72, rand()),
        maxLife: lerp(9.0, 24.0, rand()),
      });
    }
  };

  // =========================================================================
  // 1. GROUND ZERO — 100-FT (30.48 m) STEEL SHOT TOWER & "THE GADGET"
  // =========================================================================
  const gzY = getTerrainHeight(0, 0, mapId);
  const gzGroup = new THREE.Group();
  gzGroup.position.set(0, gzY, 0);
  group.add(gzGroup);

  // Surviving 4 concrete foundation piers (remain in Trinitite crater!)
  const piersVB = new VoxelBuilder(101);
  const baseHalf = 3.5;
  const topHalf = 1.6;
  const deckY = 27.6;
  const corners: Array<[number, number]> = [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];
  for (const [sx, sz] of corners) {
    const px = sx * baseHalf;
    const pz = sz * baseHalf;
    piersVB.addCentered(px, -3.5, pz, 1.9, 4.3, 1.9, 0x7e7a72, 0.05);
    piersVB.addCentered(px, 0.8, pz, 1.35, 0.75, 1.35, 0x8d887e, 0.04);
    // Stub bent rebar rods remaining after vaporization
    piersVB.addVoxelLine(px, 1.5, pz, px + sx * 0.6, 2.35, pz + sz * 0.5, 0.16, 0x3b3530);
    piersVB.addVoxelLine(px - sx * 0.25, 1.5, pz, px + sx * 0.2, 2.15, pz - sz * 0.2, 0.14, 0x2e2a27);
  }
  // Guy wire deadman anchor concrete blocks (survive too!)
  const guyWireAnchors: StructuresSystem['guyWireAnchors'] = [];
  for (const [sx, sz] of corners) {
    const ax = sx * 25.0;
    const az = sz * 25.0;
    piersVB.addCentered(ax, -2.5, az, 1.8, 3.1, 1.8, 0x78746c, 0.05);
    const top = new THREE.Vector3(sx * topHalf, gzY + deckY - 0.6, sz * topHalf);
    const bottom = new THREE.Vector3(ax, gzY + 0.5, az);
    const dir = bottom.clone().sub(top).normalize();
    guyWireAnchors.push({ top, bottom, dir, length: top.distanceTo(bottom) });
  }
  const piersMesh = new THREE.Mesh(piersVB.build(), structMat);
  gzGroup.add(piersMesh);

  // Vaporizable 100-ft steel lattice tower, Gadget cab, Gadget sphere, guy wires & winch shed
  const towerVB = new VoxelBuilder(102);
  const steelDark = 0x454d55;
  const steelMid = 0x5c6670;
  const steelLight = 0x747f8a;
  const zincCab = [0xbac0c5, 0xa8afb6, 0xc6cbd0, 0x9aa2aa];

  // 4 tapered corner legs
  for (const [sx, sz] of corners) {
    towerVB.addVoxelLine(
      sx * baseHalf, 1.3, sz * baseHalf,
      sx * topHalf, deckY, sz * topHalf,
      0.34, steelMid, 0.72
    );
  }

  // 8 horizontal tiers & criss-cross X-bracing
  const tiers = 8;
  for (let i = 0; i <= tiers; i++) {
    const f0 = i / tiers;
    const y0 = lerp(1.6, deckY, f0);
    const h0 = lerp(baseHalf, topHalf, f0);
    for (let c = 0; c < 4; c++) {
      const [ax, az] = corners[c];
      const [bx, bz] = corners[(c + 1) % 4];
      towerVB.addVoxelLine(ax * h0, y0, az * h0, bx * h0, y0, bz * h0, 0.24, steelDark, 0.78);
    }
    if (i < tiers) {
      const f1 = (i + 1) / tiers;
      const y1 = lerp(1.6, deckY, f1);
      const h1 = lerp(baseHalf, topHalf, f1);
      for (let c = 0; c < 4; c++) {
        const [ax, az] = corners[c];
        const [bx, bz] = corners[(c + 1) % 4];
        towerVB.addVoxelLine(ax * h0, y0, az * h0, bx * h1, y1, bz * h1, 0.16, steelLight, 0.85);
        towerVB.addVoxelLine(bx * h0, y0, bz * h0, ax * h1, y1, az * h1, 0.16, steelLight, 0.85);
      }
    }
  }

  // Interior hoist rails & vertical steel ladder
  towerVB.addVoxelLine(-0.55, 0.4, -0.55, -0.55, deckY, -0.55, 0.16, steelDark, 0.85);
  towerVB.addVoxelLine(0.55, 0.4, -0.55, 0.55, deckY, -0.55, 0.16, steelDark, 0.85);
  for (let ly = 1.0; ly < deckY; ly += 0.9) {
    towerVB.addPrism(-0.55, ly, -0.60, 1.1, 0.12, 0.12, steelLight, 0.02);
  }

  // Observation deck platform & railing at y = 27.6 m
  towerVB.addCentered(0, deckY, 0, 4.6, 0.34, 4.6, 0x6b5c49, 0.05);
  for (let c = 0; c < 4; c++) {
    const [ax, az] = corners[c];
    const [bx, bz] = corners[(c + 1) % 4];
    towerVB.addVoxelLine(ax * 2.2, deckY + 1.1, az * 2.2, bx * 2.2, deckY + 1.1, bz * 2.2, 0.12, steelLight);
    towerVB.addCentered(ax * 2.2, deckY + 0.3, az * 2.2, 0.14, 0.9, 0.14, steelDark);
  }

  // Corrugated zinc "Gadget Cab" ("White House") with open south hoist bay
  const cabY = deckY + 0.34;
  towerVB.addVoxelWall(-1.7, cabY, -1.7, 3.4, 3.0, 0.24, 0.42, zincCab); // North back wall
  towerVB.addVoxelWall(-1.7, cabY, -1.5, 0.24, 3.0, 3.0, 0.42, zincCab); // West wall
  towerVB.addVoxelWall(1.46, cabY, -1.5, 0.24, 3.0, 3.0, 0.42, zincCab); // East wall
  towerVB.addVoxelWall(-1.7, cabY + 2.35, 1.46, 3.4, 0.65, 0.24, 0.42, zincCab); // South lintel
  // Flat slight-overhang corrugated roof
  towerVB.addVoxelWall(-1.95, cabY + 3.0, -1.95, 3.9, 0.26, 3.9, 0.48, [0x9ea5ad, 0x8b939c]);
  // Protruding hoist jib beam
  towerVB.addCentered(0, cabY + 2.75, 2.2, 0.28, 0.28, 2.2, 0x5c4632, 0.04);
  // Lightning rod & beacon mast atop tower
  towerVB.addCentered(0, cabY + 3.25, 0, 0.14, 2.2, 0.14, steelLight, 0.02);

  // "The Gadget" plutonium implosion sphere suspended inside the cab!
  towerVB.addSphere(0, cabY + 1.38, 0.05, 0.78, 0.24, [0x6e757c, 0x585f66, 0x838a91], 0.05);
  // Tiny brass detonator bosses on Gadget sphere
  towerVB.addCentered(0.45, cabY + 1.55, 0.55, 0.22, 0.22, 0.22, 0xb69c5d, 0.02);
  towerVB.addCentered(-0.42, cabY + 1.52, 0.58, 0.22, 0.22, 0.22, 0xb69c5d, 0.02);
  towerVB.addCentered(0.0, cabY + 0.98, 0.68, 0.22, 0.22, 0.22, 0xb69c5d, 0.02);

  // 4 taut diagonal steel guy cables
  for (const gw of guyWireAnchors) {
    towerVB.addVoxelLine(
      gw.top.x, gw.top.y - gzY, gw.top.z,
      gw.bottom.x, gw.bottom.y - gzY, gw.bottom.z,
      0.11, 0x7d858d, 0.95, 0.02
    );
  }

  // Ground-level winch shed, wooden crates & cable reels near tower base
  towerVB.addVoxelWall(9.0, 0, -2.2, 3.6, 2.4, 4.4, 0.45, [0x8b765b, 0x7a674f, 0x978166]);
  towerVB.addCentered(10.8, 2.4, 0, 4.1, 0.28, 4.9, 0x5d646b, 0.04);
  towerVB.addCentered(-7.5, 0, 6.2, 1.6, 1.1, 1.4, 0x8e724d, 0.05);
  towerVB.addCentered(-9.2, 0, 5.4, 1.2, 0.9, 1.2, 0x7e6443, 0.05);
  towerVB.addCylinder(6.8, 0, 7.6, 0.85, 1.1, 0.28, [0x7e674c, 0x26282b]); // Cable spool

  // 4 floodlight stanchions ringing the tower at r ~ 26 m
  const floodPos: Array<[number, number]> = [
    [-20, 17],
    [20, 17],
    [-20, -17],
    [20, -17],
  ];
  const floodLightGroup = new THREE.Group();
  gzGroup.add(floodLightGroup);

  const coneGeo = new THREE.ConeGeometry(13.5, 42, 18, 1, true);
  coneGeo.translate(0, -21, 0);
  coneGeo.rotateX(Math.PI); // apex at origin pointing +Y
  const coneMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uOpacity: { value: 0.09 },
      uColor: { value: new THREE.Color(0xffcf88) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      void main() {
        vUv = uv;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        vNormalV = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacity;
      uniform vec3 uColor;
      varying vec2 vUv;
      varying vec3 vNormalV;
      varying vec3 vViewPos;
      void main() {
        float distFade = pow(max(0.0001, 1.0 - vUv.y), 1.65);
        float tipFade = smoothstep(0.0, 0.08, vUv.y);
        float fresnel = pow(max(0.0001, abs(dot(normalize(vNormalV), normalize(vViewPos)))), 1.4);
        float a = distFade * tipFade * fresnel * uOpacity;
        gl_FragColor = vec4(uColor, a);
      }
    `,
  });

  for (const [fx, fz] of floodPos) {
    towerVB.addCentered(fx, 0, fz, 0.42, 6.2, 0.42, 0x4b4640, 0.04);
    towerVB.addCentered(fx, 6.1, fz, 1.6, 0.32, 0.42, 0x3b3f44, 0.03);
    const head = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.55, 0.55), floodHeadMat);
    head.position.set(fx, 6.55, fz);
    head.lookAt(0, gzY + 21, 0);
    floodLightGroup.add(head);

    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.position.set(fx, 6.55, fz);
    // Point +Y axis toward tower mid-upper frame
    const targetDir = new THREE.Vector3(-fx, 16.5, -fz).normalize();
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), targetDir);
    floodLightGroup.add(cone);
  }

  // Glowing Gadget cab interior & red blinking aviation beacon
  const cabLamp = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.28, 2.2), cabGlowMat);
  cabLamp.position.set(0, cabY + 2.55, 0.15);
  floodLightGroup.add(cabLamp);

  const towerBeacon = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.46, 0.46), beaconRedMat);
  towerBeacon.position.set(0, TOWER_HEIGHT_M + 2.85, 0);
  floodLightGroup.add(towerBeacon);

  // Close-in armored W-100 Fastax camera bunker & radial blast-gauge tripods
  const fx = -52;
  const fz = 66;
  towerVB.addVoxelWall(fx - 3.0, 0, fz - 2.2, 6.0, 2.2, 4.4, 0.55, [0x7c7870, 0x6e6a63, 0x89847b]);
  towerVB.addCentered(fx, 2.2, fz, 6.8, 0.55, 5.2, 0x8a7966, 0.05); // earth cap
  towerVB.addCentered(fx + 0.6, 1.3, fz - 2.25, 2.4, 0.42, 0.2, 0x181c20, 0.01); // quartz slit
  // Blast-gauge tripods & calibration posts leading away from GZ
  for (let i = 1; i <= 5; i++) {
    const gx = -12 - i * 16;
    const gz = 14 + i * 18;
    towerVB.addCentered(gx, 0, gz, 0.28, 2.8, 0.28, 0xbab4a6, 0.03);
    towerVB.addCentered(gx, 2.75, gz, 0.72, 0.26, 0.48, 0x3b4046, 0.02);
  }
  // Abandoned wooden close-in instrument shed
  towerVB.addVoxelWall(-34, 0, 38, 4.2, 2.8, 3.6, 0.48, [0x9b8262, 0x887053, 0xa88f6f]);
  towerVB.addCentered(-31.9, 2.8, 39.8, 4.8, 0.34, 4.2, 0x565c62, 0.04);

  // Additional Ground Zero Precinct structures (vaporized outward by fireball!)
  // East timing-relay barn & cable vault
  addGableBuilding(towerVB, 34, 0, -16, 10.5, 3.4, 6.6, [0x9a8264, 0x877054, 0xa68e6f], [0x585f66, 0x4b5258], 0.58, {
    roofSteps: 5, chimney: true, parent: floodLightGroup, winMat: warmWindowMat,
  });
  // Generator house & twin diesel fuel tanks (NW-SW flanking tower)
  addGableBuilding(towerVB, -29, 0, 18, 6.6, 3.0, 5.2, [0x757c83, 0x666d74], [0x4c5258, 0x42474d], 0.55, { roofSteps: 4 });
  towerVB.addCylinder(-36.5, 0, 17.5, 1.35, 3.6, 0.4, [0x8b9298, 0x767d84], false);
  towerVB.addCylinder(-36.5, 0, 21.2, 1.35, 3.6, 0.4, [0x8b9298, 0x767d84], false);
  towerVB.addCentered(-29.0, 3.8, 16.0, 0.42, 2.6, 0.42, 0x3b4046, 0.02); // exhaust stack
  // North calibration shack
  addGableBuilding(towerVB, -12, 0, -56, 8.2, 3.0, 5.4, [0xa89274, 0x957f63], [0x5a6168, 0x4d535a], 0.58, { roofSteps: 4 });
  // South road guard post / checkpoint gatehouse & wooden barrier bar
  addGableBuilding(towerVB, 16, 0, 62, 5.4, 2.9, 4.6, [0x9a8468, 0x877358], [0x585d63, 0x4a4f55], 0.52, {
    roofSteps: 4, porchSide: 'S', parent: floodLightGroup, winMat: warmWindowMat,
  });
  towerVB.addVoxelWall(12.2, 0, 58.2, 0.9, 1.3, 4.6, 0.45, [0xa7967a, 0x96856a]); // sandbags
  towerVB.addCentered(6.5, 0, 62.0, 0.35, 1.3, 0.35, 0x5c4734, 0.02); // gate pivot
  towerVB.addCentered(0.8, 1.12, 62.0, 11.4, 0.22, 0.22, 0xc8c0b0, 0.03); // crossing arm
  // Field latrine & storage crates
  towerVB.addVoxelWall(27.5, 0, 64.5, 2.2, 2.4, 2.2, 0.44, [0x8b7458, 0x7b654b]);
  towerVB.addCentered(28.6, 2.4, 65.6, 2.7, 0.28, 2.7, 0x4c5258, 0.03);
  // Two earth-bermed armored spectrograph bunkers facing Ground Zero
  for (const [bx2, bz2] of [[56, 42], [-46, -42]]) {
    towerVB.addVoxelWall(bx2 - 4.2, 0, bz2 - 3.2, 8.4, 2.6, 6.4, 0.65, [0x7e7a72, 0x706c65, 0x8a857c]);
    towerVB.addCentered(bx2, 2.6, bz2, 9.4, 0.75, 7.4, 0x867461, 0.05);
    towerVB.addCentered(bx2, 1.4, bz2 - (bz2 > 0 ? 3.28 : -3.28), 3.4, 0.48, 0.25, 0x161a1e, 0.01);
  }
  // Low concrete cable trench leading south from Shot Tower
  for (let zt = 8; zt <= 56; zt += 4.5) {
    towerVB.addCentered(4.4, 0, zt, 0.95, 0.42, 4.3, 0x7c776f, 0.03);
  }

  const towerMesh = new THREE.Mesh(towerVB.build(), ablateMat);
  gzGroup.add(towerMesh);

  // =========================================================================
  // 2. WOODEN TELEGRAPH / POWER POLE LINES (Individual Shockwave Snapping!)
  // =========================================================================
  const poleVB = new VoxelBuilder(201);
  poleVB.addCentered(0, 0, 0, 0.36, 7.6, 0.36, 0x5c4734, 0.05);
  poleVB.addCentered(0, 6.75, 0, 2.6, 0.28, 0.26, 0x69523d, 0.04);
  poleVB.addCentered(-1.05, 7.0, 0, 0.18, 0.22, 0.18, 0xc7d2d4, 0.02);
  poleVB.addCentered(0, 7.0, 0, 0.18, 0.22, 0.18, 0xc7d2d4, 0.02);
  poleVB.addCentered(1.05, 7.0, 0, 0.18, 0.22, 0.18, 0xc7d2d4, 0.02);
  const poleGeo = poleVB.build();

  const poles: PoleEntry[] = [];
  if (mapId !== 'city') {
    const addPole = (x: number, z: number, yaw = 0) => {
      const r = Math.hypot(x, z);
      const pg = new THREE.Group();
      pg.position.set(x, getTerrainHeight(x, z, mapId) - 0.1, z);
      pg.rotation.y = yaw;
      const m = new THREE.Mesh(poleGeo, r < 240 ? ablateMat : structMat);
      pg.add(m);
      group.add(pg);
      const pPsi = getPeakOverpressurePsi(r, activeYieldKt);
      poles.push({
        group: pg,
        distM: r,
        arrivalS: getShockArrivalTime(r, activeYieldKt),
        dirX: x / Math.max(1, r),
        dirZ: z / Math.max(1, r),
        snapStrength: clamp(Math.log10(Math.max(0.2, pPsi / 1.4)) * 0.85, 0.1, 1.0),
        vaporized: r < 225,
      });
    };
    // South line along main road (extended toward Relay & S-10000)
    for (let d = 95; d <= 4400; d += 140) addPole(7.5, d, 0);
    // North line along main road toward North Rail Siding
    for (let d = 140; d <= 4400; d += 160) addPole(-7.5, -d, 0);
    // West line toward West Highway Truck Stop
    for (let d = 110; d <= 4200; d += 160) addPole(-d, 7.5, Math.PI / 2);
    // SE line toward Test Sheds
    for (let d = 240; d <= 1180; d += 160) addPole(d * 0.707 + 7, d * 0.707 - 7, Math.PI / 4);
  }

  // =========================================================================
  // 3. "JUMBO" 214-TON FORGED STEEL VESSEL & COLLAPSIBLE GANTRY (732 m NW)
  // =========================================================================
  const jx = SITES.jumbo.x;
  const jz = SITES.jumbo.z;
  const jOutX = jx / SITES.jumbo.distanceM;
  const jOutZ = jz / SITES.jumbo.distanceM;
  let jumboRoot: THREE.Group | null = null;
  let jumboVessel: THREE.Mesh | null = null;
  let jumboGantry: THREE.Mesh | null = null;
  let jumboShack: THREE.Mesh | null = null;
  let jumboLantern: THREE.Mesh | null = null;

  const sx = SITES.sheds.x;
  const sz = SITES.sheds.z;
  const sOutX = sx / SITES.sheds.distanceM;
  const sOutZ = sz / SITES.sheds.distanceM;
  let shedsRoot: THREE.Group | null = null;
  let shedsWalls: THREE.Mesh | null = null;
  let shedsRoof: THREE.Mesh | null = null;
  let shedsQuonset: THREE.Mesh | null = null;
  let shedsBrickWall: THREE.Mesh | null = null;
  let shedsTruck: THREE.Mesh | null = null;
  let shedsCanopy: THREE.Mesh | null = null;
  let shedsTwoStory: THREE.Mesh | null = null;
  let shedsObsTower: THREE.Mesh | null = null;

  const rx = SITES.ranch.x;
  const rz = SITES.ranch.z;
  const rOutX = rx / SITES.ranch.distanceM;
  const rOutZ = rz / SITES.ranch.distanceM;
  let ranchRoot: THREE.Group | null = null;
  let ranchStructures: THREE.Mesh | null = null;
  let windmillWheel: THREE.Group | null = null;
  let ranchLitWindow: THREE.Mesh | null = null;
  let ranchLitWindowW: THREE.Mesh | null = null;

  if (mapId !== 'city') {
    const jy = getTerrainHeight(jx, jz, mapId) + 0.14;
    jumboRoot = new THREE.Group();
    jumboRoot.position.set(jx, jy, jz);
    group.add(jumboRoot);

    // Concrete saddle pad
    const jPadVB = new VoxelBuilder(301);
    jPadVB.addCentered(0, -0.5, 0, 12.5, 0.9, 12.5, 0x827d74, 0.04);
    jPadVB.addCentered(0, 0.4, 0, 4.8, 0.9, 4.8, 0x706c65, 0.04);
    jumboRoot.add(new THREE.Mesh(jPadVB.build(), structMat));

    // Jumbo vessel itself (survives intact upright!)
    const jVesselVB = new VoxelBuilder(302);
    const steelJumbo = [0x4c555d, 0x5c666f, 0x434b53, 0x667079];
    jVesselVB.addCylinder(0, 2.2, 0, 1.95, 5.8, 0.42, steelJumbo, false);
    // Heavy riveted hemispherical end caps
    jVesselVB.addSphere(0, 2.35, 0, 1.9, 0.42, steelJumbo);
    jVesselVB.addSphere(0, 7.9, 0, 1.9, 0.42, steelJumbo);
    // Thick banded forged-steel reinforcing rings
    for (const ry of [3.2, 5.1, 7.0]) {
      jVesselVB.addCylinder(0, ry, 0, 2.15, 0.44, 0.42, [0x6e7881, 0x5a636b], true, 0.48);
    }
    jumboVessel = new THREE.Mesh(jVesselVB.build(), structMat);
    jumboRoot.add(jumboVessel);

    // Heavy 14.5 m steel gantry tower (collapses violently outward at t = 1.00 s!)
    const jGantryVB = new VoxelBuilder(303);
    const rustSteel = 0x6b5848;
    const rustDark = 0x504237;
    const gh = 4.6;
    for (const [sx2, sz2] of corners) {
      jGantryVB.addCentered(sx2 * gh, 0.4, sz2 * gh, 0.68, 13.8, 0.68, rustSteel, 0.05);
      // Diagonal gussets
      jGantryVB.addVoxelLine(sx2 * gh, 0.8, sz2 * gh, sx2 * gh, 7.2, -sz2 * gh, 0.28, rustDark, 0.85);
      jGantryVB.addVoxelLine(sx2 * gh, 7.2, sz2 * gh, -sx2 * gh, 13.4, sz2 * gh, 0.28, rustDark, 0.85);
    }
    // Top overhead bridge girder & hoist
    jGantryVB.addCentered(0, 13.8, -gh, 10.2, 0.95, 0.88, rustSteel, 0.04);
    jGantryVB.addCentered(0, 13.8, gh, 10.2, 0.95, 0.88, rustSteel, 0.04);
    jGantryVB.addCentered(-gh, 13.8, 0, 0.88, 0.95, 10.2, rustSteel, 0.04);
    jGantryVB.addCentered(gh, 13.8, 0, 0.88, 0.95, 10.2, rustSteel, 0.04);
    jGantryVB.addCentered(0, 14.1, 0, 1.4, 1.15, 9.6, 0x444b52, 0.04);
    jumboGantry = new THREE.Mesh(jGantryVB.build(), structMat);
    jumboRoot.add(jumboGantry);

    // Side wooden/corrugated tool shack (shatters at t = 1.00 s)
    const jShackVB = new VoxelBuilder(304);
    jShackVB.addVoxelWall(-11.5, 0, 2.5, 4.4, 2.9, 5.2, 0.48, [0x927c60, 0x7f6b52, 0xa18a6d]);
    jShackVB.addCentered(-9.3, 2.9, 5.1, 5.0, 0.34, 5.8, 0x5d646b, 0.04);
    // Rigging warehouse & transport crane shed
    addGableBuilding(jShackVB, -18.5, 0, -13.5, 11.5, 4.2, 7.2, [0x6e757c, 0x5e656c, 0x7c838a], [0x4c5258, 0x41464b], 0.65, { roofSteps: 5 });
    // Generator shed & steel fuel drums
    addGableBuilding(jShackVB, 15.0, 0, 12.0, 7.2, 3.1, 5.2, [0x968166, 0x836f56], [0x545b62, 0x484e54], 0.58, { roofSteps: 4 });
    for (let i = 0; i < 4; i++) {
      jShackVB.addCylinder(10.5 + i * 1.15, 0, 14.5, 0.45, 1.15, 0.25, [0x4d5a42, 0x6f4d3b], false);
    }
    jumboShack = new THREE.Mesh(jShackVB.build(), structMat);
    jumboRoot.add(jumboShack);

    // Heavy surviving concrete instrument pillbox & parked Jeep / flatbed trailer
    const jBunkVB = new VoxelBuilder(305);
    jBunkVB.addVoxelWall(12.0, 0, -18.0, 8.6, 2.8, 6.8, 0.65, [0x827e75, 0x736f67, 0x8e8980]);
    jBunkVB.addCentered(16.3, 2.8, -14.6, 9.6, 0.8, 7.8, 0x857462, 0.05);
    jBunkVB.addCentered(16.3, 1.5, -11.15, 3.8, 0.52, 0.28, 0x161b20, 0.01);
    // Heavy transport flatbed trailer
    jBunkVB.addCentered(-14.5, 0.72, 16.0, 3.4, 0.45, 9.2, 0x4a5056, 0.04);
    for (const tz of [12.5, 14.0, 18.2, 19.6]) {
      jBunkVB.addCentered(-16.0, 0, tz, 0.45, 0.92, 0.92, 0x1b1d1f, 0.02);
      jBunkVB.addCentered(-13.0, 0, tz, 0.45, 0.92, 0.92, 0x1b1d1f, 0.02);
    }
    addWillysJeep(jBunkVB, 4.5, 0, -16.5, 'S');
    addCargoTruck(jBunkVB, -14.0, 0, -4.0, 'E');
    jBunkVB.addCylinder(8.0, 0, -9.0, 0.85, 1.1, 0.28, [0x7e674c, 0x26282b]);
    jumboRoot.add(new THREE.Mesh(jBunkVB.build(), structMat));

    // Small work lantern on Jumbo gantry (extinguished on blast)
    jumboLantern = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.45, 0.45), warmWindowMat);
    jumboLantern.position.set(gh, 8.8, -gh);
    jumboRoot.add(jumboLantern);

    spawnDebrisCluster(
      jx, jy + 7.5, jz, jy, 260, jOutX, jOutZ,
      22, 68, 8, 32, 10.5, 0.45, 1.75,
      [0x6b5848, 0x504237, 0x444b52, 0x927c60, 0x5d646b],
      SITES.jumbo.distanceM, 0.25, 3.5
    );

    // =========================================================================
    // 4. BLAST-EFFECT TEST SHEDS & WWII ARMY TRUCK (1,200 m SE)
    // =========================================================================
    const sy = getTerrainHeight(sx, sz, mapId) + 0.14;
    shedsRoot = new THREE.Group();
    shedsRoot.position.set(sx, sy, sz);
    group.add(shedsRoot);

    // Foundation slabs & sandbag wall (survive)
    const sBaseVB = new VoxelBuilder(401);
    sBaseVB.addCentered(0, -0.3, 0, 9.2, 0.65, 7.2, 0x847f76, 0.04);
    sBaseVB.addCentered(-11.5, -0.3, 6.5, 8.2, 0.6, 5.8, 0x7e7971, 0.04);
    sBaseVB.addVoxelWall(10.0, 0, -5.0, 1.2, 1.8, 6.4, 0.45, [0xa7967a, 0x96856a, 0xb2a186]); // sandbags
    shedsRoot.add(new THREE.Mesh(sBaseVB.build(), structMat));

    // Timber clapboard instrumentation house walls
    const sHouseWallsVB = new VoxelBuilder(402);
    const woodTan = [0xa88f6c, 0x967e5d, 0xb59c78, 0x8d7556];
    sHouseWallsVB.addVoxelWall(-4.2, 0.35, -3.2, 8.4, 3.6, 0.35, 0.45, woodTan);
    sHouseWallsVB.addVoxelWall(-4.2, 0.35, 2.85, 8.4, 3.6, 0.35, 0.45, woodTan);
    sHouseWallsVB.addVoxelWall(-4.2, 0.35, -2.85, 0.35, 3.6, 5.7, 0.45, woodTan);
    sHouseWallsVB.addVoxelWall(3.85, 0.35, -2.85, 0.35, 3.6, 5.7, 0.45, woodTan);
    // Dark window frames
    sHouseWallsVB.addCentered(-2.1, 1.6, 3.05, 1.4, 1.3, 0.25, 0x1a222a, 0.02);
    sHouseWallsVB.addCentered(2.1, 1.6, 3.05, 1.4, 1.3, 0.25, 0x1a222a, 0.02);
    sHouseWallsVB.addCentered(0, 0.35, 3.05, 1.2, 2.4, 0.25, 0x4f3d2b, 0.03);
    shedsWalls = new THREE.Mesh(sHouseWallsVB.build(), structMat);
    shedsRoot.add(shedsWalls);

    // Stepped gabled roof (lifts & flips off at t = 2.20 s!)
    const sRoofVB = new VoxelBuilder(403);
    for (let step = 0; step < 7; step++) {
      const rw = 9.4;
      const rd = 7.4 - step * 0.98;
      if (rd <= 0.3) break;
      sRoofVB.addCentered(0, 3.9 + step * 0.34, 0, rw, 0.36, rd, step % 2 === 0 ? 0x5c646c : 0x6c747c, 0.04);
    }
    shedsRoof = new THREE.Mesh(sRoofVB.build(), structMat);
    shedsRoot.add(shedsRoof);

    // Curved stepped Quonset hut
    const sQuonVB = new VoxelBuilder(404);
    for (let i = 0; i <= 10; i++) {
      const ang = (i / 10) * Math.PI;
      const qz = 6.5 + Math.cos(ang) * 2.55;
      const qy = 0.3 + Math.sin(ang) * 2.85;
      sQuonVB.addCentered(-11.5, qy, qz, 7.6, 0.42, 0.56, i % 2 === 0 ? 0x626a72 : 0x535a61, 0.04);
    }
    sQuonVB.addVoxelWall(-15.3, 0.3, 4.2, 0.35, 2.6, 4.6, 0.45, [0x585f66, 0x4b5258]);
    sQuonVB.addVoxelWall(-7.7, 0.3, 4.2, 0.35, 2.6, 4.6, 0.45, [0x585f66, 0x4b5258]);
    shedsQuonset = new THREE.Mesh(sQuonVB.build(), structMat);
    shedsRoot.add(shedsQuonset);

    // Brick blast-test wall
    const sBrickVB = new VoxelBuilder(405);
    sBrickVB.addVoxelWall(11.0, 0, 4.0, 0.65, 5.8, 5.2, 0.45, [0x924d3b, 0x824232, 0xa25946, 0x763b2d]);
    shedsBrickWall = new THREE.Mesh(sBrickVB.build(), structMat);
    shedsRoot.add(shedsBrickWall);

    // Parked WWII 2.5-ton CCKW Army Truck (skids & rolls sideways on impact!)
    const sTruckVB = new VoxelBuilder(406);
    const od = 0x4c563f;
    const odD = 0x3b4331;
    // 6 heavy tires
    for (const tz of [-2.2, 0.85, 2.15]) {
      sTruckVB.addCentered(-1.05, 0, tz, 0.46, 0.96, 0.96, 0x1a1c1e, 0.02);
      sTruckVB.addCentered(1.05, 0, tz, 0.46, 0.96, 0.96, 0x1a1c1e, 0.02);
    }
    sTruckVB.addCentered(0, 0.56, 0, 2.1, 0.68, 6.2, odD, 0.04);
    sTruckVB.addCentered(0, 1.24, -2.05, 1.9, 0.85, 1.7, od, 0.04); // hood
    sTruckVB.addCentered(0, 1.24, -0.75, 2.0, 1.48, 1.25, od, 0.04); // cab
    sTruckVB.addCentered(0, 1.98, -1.35, 1.65, 0.56, 0.16, 0x202b34, 0.02); // windshield
    sTruckVB.addCentered(0, 1.24, 1.45, 2.2, 0.76, 3.6, od, 0.04); // cargo bed
    shedsTruck = new THREE.Mesh(sTruckVB.build(), structMat);
    shedsTruck.position.set(1.5, 0, -10.5);
    shedsTruck.rotation.y = 0.65;
    shedsRoot.add(shedsTruck);

    // Canvas canopy (rips off truck separately!)
    const sCanopyVB = new VoxelBuilder(407);
    sCanopyVB.addCentered(0, 2.0, 1.45, 2.25, 1.25, 3.55, 0x6f6c53, 0.05);
    shedsCanopy = new THREE.Mesh(sCanopyVB.build(), structMat);
    shedsCanopy.position.copy(shedsTruck.position);
    shedsCanopy.rotation.copy(shedsTruck.rotation);
    shedsRoot.add(shedsCanopy);

    // Nearby Willys Jeep
    const sJeepVB = new VoxelBuilder(408);
    addWillysJeep(sJeepVB, -9.5, 0, -8.5, 'E');
    const shedsJeep = new THREE.Mesh(sJeepVB.build(), structMat);
    shedsRoot.add(shedsJeep);

    // Additional Test-Yard buildings!
    // 2-story timber framing test house positioned cleanly on left flank (collapses violently outward at 2.23 s!)
    const sTwoStoryVB = new VoxelBuilder(409);
    addGableBuilding(sTwoStoryVB, -6.5, 0, 18.0, 9.2, 6.2, 7.6, [0xb09878, 0x9d8667, 0xbc9f7f], [0x615044, 0x52443a], 0.65, {
      roofSteps: 6, chimney: true, porchSide: 'N',
    });
    shedsTwoStory = new THREE.Mesh(sTwoStoryVB.build(), structMat);
    shedsRoot.add(shedsTwoStory);

    // Second Quonset hut & cinderblock garage + brick test garage + extra 2.5t truck
    const sExtrasVB = new VoxelBuilder(410);
    addQuonsetHut(sExtrasVB, -18.5, 0, -15.5, 10.5, 3.1, false);
    addGableBuilding(sExtrasVB, -22.0, 0, 16.0, 8.8, 3.6, 6.8, [0x88847c, 0x7a766e, 0x949088], [0x545b62, 0x484e54], 0.62, { roofSteps: 4 });
    addGableBuilding(sExtrasVB, 14.0, 0, 10.5, 9.6, 3.5, 6.4, [0x8c4e3c, 0x7b4232, 0x9b5a46], [0x4c5258, 0x40454b], 0.62, { roofSteps: 4, chimney: true });
    addWaterTower(sExtrasVB, 13.5, 0, 23.0, 7.5, 2.2, 3.4);
    addCargoTruck(sExtrasVB, -18.0, 0, 4.0, 'N');
    // 15 m steel telemetry mast
    sExtrasVB.addCentered(18.0, 0, -6.0, 0.45, 15.0, 0.45, 0x6b737b, 0.03);
    sExtrasVB.addCentered(18.0, 13.2, -6.0, 3.6, 0.18, 0.18, 0x8a939c, 0.02);
    shedsRoot.add(new THREE.Mesh(sExtrasVB.build(), structMat));

    // Tall wooden camera/observation tower (11 m, leans hard on impact!)
    const sObsTowerVB = new VoxelBuilder(411);
    const otx = 22.0, otz = -14.5;
    for (const [cx, cz] of corners) {
      sObsTowerVB.addVoxelLine(otx + cx * 2.1, 0, otz + cz * 2.1, otx + cx * 1.15, 8.6, otz + cz * 1.15, 0.28, 0x6b543c, 0.8);
    }
    for (const ty of [2.8, 5.6, 8.4]) {
      const h = lerp(2.1, 1.15, ty / 8.6);
      for (let c = 0; c < 4; c++) {
        const [ax, az] = corners[c];
        const [bx, bz] = corners[(c + 1) % 4];
        sObsTowerVB.addVoxelLine(otx + ax * h, ty, otz + az * h, otx + bx * h, ty, otz + bz * h, 0.2, 0x5c4732);
      }
    }
    sObsTowerVB.addCentered(otx, 8.6, otz, 3.4, 0.34, 3.4, 0x6b553f, 0.04);
    sObsTowerVB.addCentered(otx, 8.94, otz, 2.8, 2.4, 2.8, 0x8f795c, 0.04);
    sObsTowerVB.addCentered(otx, 11.34, otz, 3.8, 0.35, 3.8, 0x4f555c, 0.04);
    shedsObsTower = new THREE.Mesh(sObsTowerVB.build(), structMat);
    shedsRoot.add(shedsObsTower);

    spawnDebrisCluster(
      sx, sy + 2.6, sz, sy, 380, sOutX, sOutZ,
      18, 56, 5, 24, 11.5, 0.38, 1.6,
      [0xa88f6c, 0x967e5d, 0x5c646c, 0x924d3b, 0x6f6c53, 0x4f3d2b],
      SITES.sheds.distanceM, 0.22, 3.0
    );
    spawnDebrisCluster(
      sx - 11.5, sy + 2.0, sz + 6.5, sy, 120, sOutX, sOutZ,
      14, 42, 4, 18, 6.5, 0.4, 1.35,
      [0x626a72, 0x535a61, 0x7b838a],
      SITES.sheds.distanceM, 0.2, 3.5
    );
    spawnDebrisCluster(
      sx - 6.5, sy + 4.0, sz + 18.0, sy, 180, sOutX, sOutZ,
      16, 48, 6, 22, 9.5, 0.42, 1.45,
      [0xb09878, 0x9d8667, 0x615044, 0x52443a],
      SITES.sheds.distanceM, 0.22, 3.5
    );

    // =========================================================================
    // 5. McDONALD RANCH HOUSE & AEROMOTOR WINDMILL (3,218 m SSE)
    // =========================================================================
    const ry = getTerrainHeight(rx, rz, mapId) + 0.14;
    ranchRoot = new THREE.Group();
    ranchRoot.position.set(rx, ry, rz);
    group.add(ranchRoot);

    const rHouseVB = new VoxelBuilder(501);
    const adobe = [0xb69a78, 0xa48867, 0xc3a98a, 0x997e5f];
    // Main stone/adobe farmhouse (14 m x 10.5 m x 4.2 m)
    rHouseVB.addVoxelWall(-7.0, 0, -5.2, 14.0, 4.2, 10.4, 0.65, adobe);
    // Hipped pitched roof
    for (let step = 0; step < 6; step++) {
      rHouseVB.addCentered(0, 4.2 + step * 0.42, 0, 15.2 - step * 1.4, 0.44, 11.6 - step * 1.4, step % 2 === 0 ? 0x645244 : 0x56463a, 0.04);
    }
    // Brick chimney
    rHouseVB.addVoxelWall(2.6, 5.8, -1.8, 1.2, 2.8, 1.2, 0.4, [0x8e4c3a, 0x7c4030]);
    // Shaded west/south front porch & timber columns
    rHouseVB.addCentered(0, 0, 6.8, 12.6, 0.35, 3.2, 0x78614c, 0.04);
    rHouseVB.addCentered(0, 3.15, 6.8, 13.0, 0.32, 3.5, 0x5c4b3e, 0.04);
    for (const px of [-5.8, -2.0, 2.0, 5.8]) {
      rHouseVB.addCentered(px, 0.35, 8.1, 0.28, 2.85, 0.28, 0x66503c, 0.03);
    }
    // Window recesses
    for (const wx2 of [-4.2, 0.0, 4.2]) {
      rHouseVB.addCentered(wx2, 1.65, 5.25, 1.45, 1.55, 0.25, 0x182028, 0.02);
      rHouseVB.addCentered(wx2, 1.65, -5.25, 1.45, 1.55, 0.25, 0x182028, 0.02);
    }
    rHouseVB.addCentered(-7.05, 1.65, -1.5, 0.25, 1.55, 1.45, 0x182028, 0.02);
    rHouseVB.addCentered(-7.05, 1.65, 2.0, 0.25, 1.55, 1.45, 0x182028, 0.02);

    // Detached stone icehouse / barn
    rHouseVB.addVoxelWall(12.5, 0, -4.5, 6.4, 3.4, 5.6, 0.58, [0x9f876b, 0x8e775d, 0xab9275]);
    for (let step = 0; step < 4; step++) {
      rHouseVB.addCentered(15.7, 3.4 + step * 0.36, -1.7, 7.2 - step * 0.6, 0.38, 6.4 - step * 1.1, 0x5c4c40, 0.04);
    }

    // Wide galvanized circular water stock tank (scientists' swimming pool!)
    rHouseVB.addCylinder(-13.5, 0, -3.5, 3.8, 1.9, 0.45, [0x889198, 0x778087, 0x969fa6], true, 0.45);
    rHouseVB.addCylinder(-13.5, 0, -3.5, 3.35, 1.45, 0.55, [0x26444b, 0x2f5159, 0x203b41], false);

    // Aeromotor Windmill lattice tower (11.5 m tall)
    const wx = -15.5;
    const wz = 4.2;
    for (const [cx, cz] of corners) {
      rHouseVB.addVoxelLine(wx + cx * 1.4, 0, wz + cz * 1.4, wx + cx * 0.35, 11.4, wz + cz * 0.35, 0.18, 0x767f87, 0.85);
    }
    for (let ty = 2.4; ty <= 10.2; ty += 2.6) {
      const h = lerp(1.4, 0.35, ty / 11.4);
      for (let c = 0; c < 4; c++) {
        const [ax, az] = corners[c];
        const [bx, bz] = corners[(c + 1) % 4];
        rHouseVB.addVoxelLine(wx + ax * h, ty, wz + az * h, wx + bx * h, ty, wz + bz * h, 0.12, 0x616970);
      }
    }
    // Split-rail wooden corral fences
    for (let fx2 = -20; fx2 <= 22; fx2 += 3.5) {
      rHouseVB.addCentered(fx2, 0, -13.5, 0.24, 1.45, 0.24, 0x6b5642, 0.04);
    }
    rHouseVB.addCentered(1, 0.65, -13.5, 42, 0.16, 0.14, 0x78614b, 0.03);
    rHouseVB.addCentered(1, 1.18, -13.5, 42, 0.16, 0.14, 0x78614b, 0.03);

    // Long timber bunkhouse / barracks shed
    addGableBuilding(rHouseVB, -26.0, 0, -13.0, 16.5, 3.4, 6.2, [0x9e8566, 0x8b7457, 0xaa9171], [0x585049, 0x4a433d], 0.65, {
      roofSteps: 5, chimney: true, porchSide: 'S', parent: ranchRoot, winMat: warmWindowMat,
    });
    // Open-sided hay barn & equipment lean-to
    addGableBuilding(rHouseVB, 19.5, 0, 16.5, 11.8, 4.4, 8.2, [0x8c7154, 0x7b6349, 0x997d5e], [0x5c4f46, 0x4f433b], 0.68, { roofSteps: 6 });
    // Stone smokehouse / well house & carriage garage
    addGableBuilding(rHouseVB, -24.5, 0, 13.5, 5.4, 2.9, 5.0, [0xa68e71, 0x947d62], [0x5c4e42, 0x4f4238], 0.56, {
      roofSteps: 4, chimney: true,
    });
    addGableBuilding(rHouseVB, 26.5, 0, -12.5, 9.5, 3.5, 6.4, [0x9e8769, 0x8b765b], [0x565c62, 0x484e54], 0.62, { roofSteps: 4 });
    addGableBuilding(rHouseVB, 2.0, 0, -21.0, 8.2, 3.2, 5.6, [0xb09675, 0x9d8464], [0x5c4c40, 0x4f4036], 0.6, { roofSteps: 4 });
    // Windmill pump house & cattle shelter + haystacks
    addGableBuilding(rHouseVB, -15.5, 0, 8.8, 3.6, 2.4, 3.4, [0x9b8265, 0x887054], [0x585f66], 0.48, { roofSteps: 3 });
    addGableBuilding(rHouseVB, -10.5, 0, -19.5, 9.2, 3.0, 5.4, [0x8b7153, 0x7a6248], [0x5c4c40], 0.6, { roofSteps: 4 });
    rHouseVB.addCentered(-18.5, 0, -20.0, 3.2, 2.1, 2.4, 0xb89c5e, 0.06);
    rHouseVB.addCentered(-22.2, 0, -19.6, 2.8, 1.8, 2.2, 0xab8f52, 0.06);
    // Second & third parked vehicles
    addWillysJeep(rHouseVB, 19.0, 0, -11.0, 'W');
    addWillysJeep(rHouseVB, 7.5, 0, 12.0, 'N');
    addCargoTruck(rHouseVB, 11.5, 0, 15.0, 'W');

    // Map-appropriate ranch trees (pines in river valley, cottonwoods in desert)
    const treeCoords: Array<[number, number, number]> = [
      [-11.5, 11.0, 1.0],
      [12.5, 9.5, 1.15],
      [20.5, 2.0, 0.9],
    ];
    for (const [tx, tz, sc] of treeCoords) {
      if (mapId === 'river_valley') {
        rHouseVB.addCentered(tx, 0, tz, 0.6 * sc, 5.0 * sc, 0.6 * sc, 0x4b3828, 0.05);
        for (let tier = 0; tier < 4; tier++) {
          rHouseVB.addCylinder(tx, (2.6 + tier * 1.75) * sc, tz, (2.5 - tier * 0.45) * sc, 1.3 * sc, 0.62, [0x243b24, 0x2b462b], false);
        }
      } else {
        rHouseVB.addCentered(tx, 0, tz, 0.72 * sc, 4.4 * sc, 0.72 * sc, 0x564638, 0.05);
        rHouseVB.addSphere(tx, 5.6 * sc, tz, 2.7 * sc, 0.72, [0x4c5d3a, 0x596b44, 0x3e4d30, 0x64754d], 0.06);
        rHouseVB.addSphere(tx + 1.2 * sc, 4.8 * sc, tz - 0.8 * sc, 1.8 * sc, 0.68, [0x4c5d3a, 0x596b44, 0x3e4d30], 0.06);
      }
    }
    ranchStructures = new THREE.Mesh(rHouseVB.build(), structMat);
    ranchRoot.add(ranchStructures);

    // Spinning windmill turbine wheel
    const wheelVB = new VoxelBuilder(502);
    wheelVB.addCentered(0, -0.2, 0, 0.45, 0.45, 0.45, 0x4b5258);
    for (let b = 0; b < 8; b++) {
      const a = (b / 8) * Math.PI * 2;
      wheelVB.addVoxelLine(0, 0, 0, Math.cos(a) * 2.1, Math.sin(a) * 2.1, 0, 0.24, 0x9aa4ac, 0.78);
    }
    wheelVB.addCentered(0, -0.1, 1.8, 0.14, 1.25, 2.6, 0x8b4a3a, 0.03);
    windmillWheel = new THREE.Group();
    windmillWheel.position.set(wx, 11.6, wz);
    windmillWheel.add(new THREE.Mesh(wheelVB.build(), structMat));
    ranchRoot.add(windmillWheel);

    // Warm lit assembly-room window (master bedroom)
    ranchLitWindow = new THREE.Mesh(new THREE.BoxGeometry(1.3, 1.4, 0.18), warmWindowMat);
    ranchLitWindow.position.set(-4.2, 2.4, 5.32);
    ranchRoot.add(ranchLitWindow);
    ranchLitWindowW = new THREE.Mesh(new THREE.BoxGeometry(0.18, 1.4, 1.3), warmWindowMat);
    ranchLitWindowW.position.set(-7.12, 2.4, 2.0);
    ranchRoot.add(ranchLitWindowW);

    spawnDebrisCluster(
      rx, ry + 2.4, rz, ry, 160, rOutX, rOutZ,
      6, 22, 2, 10, 12.0, 0.22, 0.58,
      [0xc5dce6, 0x9bb7c4, 0x8e4c3a, 0xb69a78],
      SITES.ranch.distanceM, 0.15, 0.65
    );
  }

  // =========================================================================
  // 6. SOUTH-10000 CONTROL BUNKER — OPPENHEIMER'S COMMAND POST (9,144 m S)
  // =========================================================================
  const bx = SITES.s10000.x;
  const bz = SITES.s10000.z;
  const by = getTerrainHeight(bx, bz, mapId) + 0.14;
  const s10Root = new THREE.Group();
  s10Root.position.set(bx, by, bz);
  group.add(s10Root);

  const s10VB = new VoxelBuilder(601);
  const conc = [0x8c877e, 0x7e7a72, 0x979288];
  const earth = [0x826d5a, 0x756150, 0x8e7863];
  const sandbag = [0xa8977b, 0x98886d, 0xb4a387];

  // Broad stepped earth-bermed bunker mound
  s10VB.addVoxelWall(-11.0, 0, -5.5, 22.0, 1.4, 14.0, 1.2, earth);
  s10VB.addVoxelWall(-9.5, 1.4, -4.5, 19.0, 1.4, 12.0, 1.1, earth);
  s10VB.addVoxelWall(-8.2, 2.8, -3.5, 16.4, 1.1, 10.2, 1.0, earth);

  // Reinforced poured-concrete north-facing blast facade (-Z)
  s10VB.addVoxelWall(-7.6, 0, -5.9, 15.2, 4.1, 1.1, 0.65, conc);
  // Slanted observation parapet & heavy overhang roof slab
  s10VB.addCentered(0, 4.0, -4.8, 16.0, 0.56, 3.2, 0x78746c, 0.04);
  // Heavy timber porch overhang beams facing north
  for (const tx of [-6.0, -3.0, 0, 3.0, 6.0]) {
    s10VB.addCentered(tx, 0, -7.8, 0.38, 3.85, 0.38, 0x5c4734, 0.04);
    s10VB.addCentered(tx, 3.7, -6.9, 0.36, 0.36, 2.4, 0x5c4734, 0.04);
  }
  s10VB.addCentered(0, 4.02, -7.0, 14.0, 0.24, 2.2, 0x6b5642, 0.04);

  // Sandbag blast parapet flanking the observation apron
  s10VB.addVoxelWall(-10.5, 0, -9.5, 6.2, 1.5, 1.1, 0.48, sandbag);
  s10VB.addVoxelWall(4.3, 0, -9.5, 6.2, 1.5, 1.1, 0.48, sandbag);

  // 16 m steel dipole radio antenna mast
  const mx = -14.5;
  const mz = -1.5;
  for (const [cx, cz] of corners) {
    s10VB.addVoxelLine(mx + cx * 0.9, 0, mz + cz * 0.9, mx + cx * 0.22, 16.0, mz + cz * 0.22, 0.16, 0x6e767e, 0.85);
  }
  s10VB.addCentered(mx, 14.8, mz, 5.2, 0.16, 0.16, 0x8d969e, 0.02);
  s10VB.addCentered(mx, 12.6, mz, 3.8, 0.16, 0.16, 0x8d969e, 0.02);

  // Generator shed & cable spools
  s10VB.addVoxelWall(13.0, 0, -1.5, 4.8, 2.9, 5.2, 0.52, [0x6e757c, 0x5e656c]);
  s10VB.addCylinder(10.5, 0, -5.8, 0.9, 1.1, 0.28, [0x7e674c, 0x26282b]);

  // Two parked Willys Jeeps
  addWillysJeep(s10VB, 12.2, 0, -12.5, 'N');
  addWillysJeep(s10VB, -12.8, 0, -13.5, 'N');

  // Two tripod-mounted Fastax/Mitchell high-speed cameras
  for (const cx of [-2.4, 2.4]) {
    s10VB.addCentered(cx, 0, -11.2, 0.18, 1.55, 0.18, 0x4b4238, 0.03);
    s10VB.addCentered(cx, 1.55, -11.2, 0.48, 0.42, 0.72, 0x2a2e33, 0.02);
    s10VB.addCentered(cx, 1.78, -11.58, 0.22, 0.22, 0.34, 0x16181b, 0.01);
  }

  // ---- South-10000 1945 Los Alamos Base Camp Complex (behind & flanking bunker!) ----
  const barracksWall = [0xa89275, 0x968165, 0xb29d80, 0x8e795e];
  const tarRoof = [0x4c5056, 0x41454b, 0x565a60];
  // Four WWII wooden barracks huts with glowing pre-dawn windows & brick chimneys
  addGableBuilding(s10VB, -30, 0, 26, 19.0, 3.6, 6.8, barracksWall, tarRoof, 0.72, {
    roofSteps: 5, chimney: true, porchSide: 'N', parent: s10Root, winMat: warmWindowMat,
  });
  addGableBuilding(s10VB, 30, 0, 26, 19.0, 3.6, 6.8, barracksWall, tarRoof, 0.72, {
    roofSteps: 5, chimney: true, porchSide: 'N', parent: s10Root, winMat: warmWindowMat,
  });
  addGableBuilding(s10VB, -30, 0, 46, 19.0, 3.6, 6.8, barracksWall, tarRoof, 0.72, {
    roofSteps: 5, chimney: true, parent: s10Root, winMat: warmWindowMat,
  });
  addGableBuilding(s10VB, 30, 0, 46, 19.0, 3.6, 6.8, barracksWall, tarRoof, 0.72, {
    roofSteps: 5, chimney: true, parent: s10Root, winMat: warmWindowMat,
  });
  // Central Mess Hall & Operations Center
  addGableBuilding(s10VB, 0, 0, 35, 22.0, 4.4, 9.5, [0x9f886b, 0x8e785d, 0xab9477], [0x50555c, 0x44494f], 0.76, {
    roofSteps: 6, chimney: true, porchSide: 'N', parent: s10Root, winMat: warmWindowMat,
  });
  // Iconic 14 m elevated wooden desert water tower
  addWaterTower(s10VB, -41, 0, 14, 10.5, 2.9, 4.5);
  // Motor Pool Quonset garage + parked WWII truck
  addQuonsetHut(s10VB, 35, 0, 10, 12.5, 3.6, false);
  // Guard checkpost & weather/radio shack near bunker entrance + infirmary & trucks
  addGableBuilding(s10VB, 21, 0, -10.5, 5.2, 2.9, 4.4, barracksWall, tarRoof, 0.55, {
    roofSteps: 4, parent: s10Root, winMat: warmWindowMat,
  });
  addGableBuilding(s10VB, 0, 0, 56, 20.0, 3.8, 7.2, barracksWall, tarRoof, 0.72, {
    roofSteps: 5, chimney: true, porchSide: 'N', parent: s10Root, winMat: warmWindowMat,
  });
  addGableBuilding(s10VB, -24, 0, -4.0, 6.2, 3.0, 5.0, barracksWall, tarRoof, 0.56, {
    roofSteps: 4, parent: s10Root, winMat: warmWindowMat,
  });
  addCargoTruck(s10VB, -22, 0, -16, 'N');
  addCargoTruck(s10VB, 24, 0, -15, 'N');

  s10Root.add(new THREE.Mesh(s10VB.build(), structMat));

  // Articulated observer silhouettes (Oppenheimer in porkpie hat + 5 colleagues holding welder's glass)
  const obsVB = new VoxelBuilder(602);
  addObserver(obsVB, 0.0, 0, -13.0, 0x7c7462, true);
  addObserver(obsVB, -1.6, 0, -12.4, 0x525a44, false);
  addObserver(obsVB, 1.7, 0, -12.6, 0x6f6858, false);
  addObserver(obsVB, -3.8, 0, -11.6, 0x5e5c52, false);
  addObserver(obsVB, 3.9, 0, -11.8, 0x4b533e, false);
  addObserver(obsVB, 5.5, 0, -10.8, 0x6c6556, false);
  const s10Observers = new THREE.Mesh(obsVB.build(), structMat);
  s10Root.add(s10Observers);

  const slitGlow = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.55, 0.22), warmWindowMat);
  slitGlow.position.set(0, 2.55, -6.42);
  s10Root.add(slitGlow);
  const doorGlow = new THREE.Mesh(new THREE.BoxGeometry(1.4, 2.3, 0.22), warmWindowMat);
  doorGlow.position.set(-4.8, 1.2, -6.42);
  s10Root.add(doorGlow);

  for (const jpx of [12.2, -12.8]) {
    const jpz = jpx > 0 ? -12.5 : -13.5;
    const hl1 = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.24, 0.14), floodHeadMat);
    hl1.position.set(jpx - 0.5, 1.05, jpz - 1.56);
    const hl2 = hl1.clone();
    hl2.position.x = jpx + 0.5;
    s10Root.add(hl1, hl2);
  }

  const s10Beacon = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.55, 0.55), beaconAmberMat);
  s10Beacon.position.set(mx, 16.4, mz);
  s10Root.add(s10Beacon);

  spawnDebrisCluster(
    bx, by + 1.2, bz - 10, by, 70, 0, 1,
    3, 11, 1, 5, 14.0, 0.18, 0.42,
    [0xb4a387, 0xd8d2c4, 0x8e7863],
    SITES.s10000.distanceM, 0.12, 0.22
  );

  // =========================================================================
  // 7. DISTANT W-10000, N-10000, WEST STOP, NORTH SIDING & SOUTH RADAR COMPOUNDS
  // =========================================================================
  const remoteBeacons: THREE.Mesh[] = [];
  for (const site of [SITES.w10000, SITES.n10000]) {
    const ry2 = getTerrainHeight(site.x, site.z, mapId) + 0.14;
    const g = new THREE.Group();
    g.position.set(site.x, ry2, site.z);
    group.add(g);

    const rvb = new VoxelBuilder(700 + Math.abs(site.x) + Math.abs(site.z));
    // Earth-bermed concrete camera bunker facing Ground Zero
    rvb.addVoxelWall(-9.0, 0, -5.5, 18.0, 3.6, 11.0, 0.85, [0x827e76, 0x736f67, 0x8e8980]);
    rvb.addCentered(0, 3.6, 0, 19.6, 0.75, 12.6, 0x837260, 0.05);
    // Generator Quonset & barracks hut
    addQuonsetHut(rvb, -18.0, 0, 4.0, 10.0, 3.0, false);
    addGableBuilding(rvb, 18.0, 0, 6.0, 14.0, 3.4, 6.2, [0xa48e72, 0x927c61], [0x4c5158, 0x41454b], 0.7, {
      roofSteps: 5, chimney: true, parent: g, winMat: warmWindowMat,
    });
    addWaterTower(rvb, 17.5, 0, -10.5, 8.0, 2.2, 3.4);
    addWillysJeep(rvb, -12.0, 0, -11.0, 'E');
    addCargoTruck(rvb, 4.0, 0, -13.0, 'N');
    // 16 m steel antenna mast
    rvb.addCentered(-8, 0, -14, 0.55, 16.0, 0.55, 0x6b737b, 0.03);
    rvb.addCentered(-8, 14.2, -14, 4.2, 0.18, 0.18, 0x8a939c, 0.02);
    g.add(new THREE.Mesh(rvb.build(), structMat));

    const b = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.1, 1.1), beaconAmberMat);
    b.position.set(-8, 16.5, -14);
    g.add(b);
    remoteBeacons.push(b);
  }

  // ---- West Highway Truck Stop (-4,200 m W) & North Rail Siding (4,400 m N) ----
  if (mapId !== 'city') {
    {
      const wx = SITES.weststop.x;
      const wz = SITES.weststop.z;
      const wy = getTerrainHeight(wx, wz, mapId) + 0.14;
      const wGroup = new THREE.Group();
      wGroup.position.set(wx, wy, wz);
      group.add(wGroup);

      const wvb = new VoxelBuilder(740);
      addGableBuilding(wvb, -6.0, 0, 15.0, 15.0, 3.8, 7.6, [0xa88f6e, 0x957d5e, 0xb49c7b], [0x614f43, 0x524237], 0.68, {
        roofSteps: 5, chimney: true, porchSide: 'N', parent: wGroup, winMat: warmWindowMat,
      });
      wvb.addCentered(-6.0, 3.6, 5.2, 9.5, 0.35, 3.8, 0x944b3c, 0.04);
      wvb.addCentered(-9.8, 0, 5.2, 0.32, 3.6, 0.32, 0xc8c0b0, 0.03);
      wvb.addCentered(-2.2, 0, 5.2, 0.32, 3.6, 0.32, 0xc8c0b0, 0.03);
      wvb.addCentered(-7.2, 0, 5.2, 0.65, 1.65, 0.65, 0xa8382c, 0.03);
      wvb.addCentered(-4.8, 0, 5.2, 0.65, 1.65, 0.65, 0xa8382c, 0.03);
      addGableBuilding(wvb, 14.0, 0, 16.0, 11.5, 4.0, 7.0, [0x82878c, 0x73787d], [0x4b5157], 0.68, { roofSteps: 4 });
      addWaterTower(wvb, 18.0, 0, 3.5, 7.5, 2.1, 3.2);
      addCargoTruck(wvb, -16.0, 0, 6.0, 'E');
      addCargoTruck(wvb, 5.5, 0, 8.5, 'W');
      addWillysJeep(wvb, -1.0, 0, 10.5, 'N');
      wGroup.add(new THREE.Mesh(wvb.build(), structMat));
    }

    {
      const nx = SITES.northsiding.x;
      const nz = SITES.northsiding.z;
      const ny = getTerrainHeight(nx, nz, mapId) + 0.14;
      const nGroup = new THREE.Group();
      nGroup.position.set(nx, ny, nz);
      group.add(nGroup);

      const nvb = new VoxelBuilder(755);
      for (let tx = -38; tx <= 38; tx += 1.6) {
        nvb.addCentered(tx, 0.06, -12.0, 0.36, 0.16, 2.8, 0x4c3b2c, 0.03);
      }
      nvb.addCentered(0, 0.18, -12.9, 76, 0.14, 0.14, 0x5c646c, 0.02);
      nvb.addCentered(0, 0.18, -11.1, 76, 0.14, 0.14, 0x5c646c, 0.02);
      nvb.addCentered(-10.0, 0.6, -12.0, 14.0, 2.9, 2.8, 0x874436, 0.05);
      nvb.addCentered(-10.0, 3.55, -12.0, 14.3, 0.3, 3.0, 0x4f5459, 0.03);
      nvb.addCentered(14.0, 0.45, -7.5, 16.0, 0.9, 4.2, 0x6c5844, 0.04);
      addGableBuilding(nvb, 14.0, 0.9, -2.0, 15.0, 3.8, 7.2, [0x9e886b, 0x8d785d], [0x584c42, 0x4b4037], 0.68, {
        roofSteps: 5, chimney: true, porchSide: 'N', parent: nGroup, winMat: warmWindowMat,
      });
      addGableBuilding(nvb, 16.0, 0, 14.0, 14.0, 3.4, 6.4, [0xa49074, 0x927f64], [0x4c5157], 0.68, {
        roofSteps: 4, parent: nGroup, winMat: warmWindowMat,
      });
      addWaterTower(nvb, -20.0, 0, 6.0, 9.0, 2.4, 3.8);
      addCargoTruck(nvb, 28.0, 0, -6.0, 'S');
      addWillysJeep(nvb, 18.0, 0, 5.5, 'W');
      nGroup.add(new THREE.Mesh(nvb.build(), structMat));
    }
  }

  // ---- South Range Radar Post (14,500 m S) ----
  let radarDish: THREE.Group | null = null;
  {
    const sx2 = SITES.southstation.x;
    const sz2 = SITES.southstation.z;
    const sy2 = getTerrainHeight(sx2, sz2, mapId) + 0.14;
    const srGroup = new THREE.Group();
    srGroup.position.set(sx2, sy2, sz2);
    group.add(srGroup);

    const srvb = new VoxelBuilder(770);
    // Radar operations blockhouse & lattice tower
    srvb.addVoxelWall(-6.5, 0, -5.0, 13.0, 3.6, 10.0, 0.78, [0x827e76, 0x747068]);
    srvb.addCentered(0, 3.6, 0, 14.0, 0.65, 11.0, 0x7a766e, 0.04);
    for (const [cx, cz] of corners) {
      srvb.addVoxelLine(cx * 2.2, 4.2, cz * 2.2, cx * 1.1, 14.0, cz * 1.1, 0.24, 0x626b73, 0.8);
    }
    addQuonsetHut(srvb, 18.0, 0, 4.0, 11.0, 3.1, false);
    addGableBuilding(srvb, -18.5, 0, 6.0, 14.0, 3.5, 6.4, [0x9c876c, 0x8a765c], [0x4b5056], 0.7, {
      roofSteps: 5, parent: srGroup, winMat: warmWindowMat,
    });
    addCargoTruck(srvb, 12.0, 0, -12.0, 'N');
    addWillysJeep(srvb, -10.0, 0, -12.5, 'N');
    srGroup.add(new THREE.Mesh(srvb.build(), structMat));

    const dishVB = new VoxelBuilder(771);
    dishVB.addCentered(0, 0, 0, 4.4, 2.4, 0.38, 0x9aa4ac, 0.04);
    dishVB.addCentered(0, 0, -0.9, 0.25, 0.25, 1.8, 0x454d55, 0.02);
    radarDish = new THREE.Group();
    radarDish.position.set(0, 15.6, 0);
    radarDish.add(new THREE.Mesh(dishVB.build(), structMat));
    srGroup.add(radarDish);

    const rb = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.95, 0.95), beaconAmberMat);
    rb.position.set(0, 17.5, 0);
    srGroup.add(rb);
    remoteBeacons.push(rb);
  }

  // ---- Physical Microvoxel Archival Recording Camera Stations ----
  {
    const camVB = new VoxelBuilder(785);
    for (const cam of getRecordingCamerasForMap(mapId)) {
      if (cam.isAerial || cam.trackMode === 'chopper_orbit') continue;
      const resolved = resolveRecordingCamera(cam, mapId);
      const [cx, hOffset, cz] = resolved.pos;
      const gy = getTerrainHeight(cx, cz, mapId) + hOffset;
      const toGzYaw = Math.atan2(resolved.lookAt[0] - cx, resolved.lookAt[2] - cz);
      const cs = Math.cos(toGzYaw);
      const sn = Math.sin(toGzYaw);
      // Tripod legs / concrete pedestal
      camVB.addCentered(cx, gy - Math.min(1.6, hOffset * 0.7), cz, 0.28, Math.min(1.6, hOffset * 0.7), 0.28, 0x494036, 0.03);
      // Olive drab camera housing & matte hood pointing toward lookAt
      camVB.addCentered(cx, gy - 0.18, cz, 0.56, 0.44, 0.68, 0x3b4437, 0.03);
      camVB.addCentered(cx + sn * 0.44, gy - 0.14, cz + cs * 0.44, 0.24, 0.24, 0.36, 0x1b1f24, 0.02);
      const tally = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.14, 0.14), beaconRedMat);
      tally.position.set(cx, gy + 0.14, cz);
      group.add(tally);
    }
    group.add(new THREE.Mesh(camVB.build(), structMat));
  }

  // ---- Mid-Range Relay Camp (x=-120, z=4600), East-1600 & North-800 Outposts ----
  const fieldOutposts: Array<{ x: number; z: number; seed: number; hasBarracks?: boolean }> =
    mapId === 'city'
      ? []
      : [
          { x: -120, z: 4600, seed: 801, hasBarracks: true },
          { x: 1580, z: -320, seed: 802 },
          { x: 0, z: -800, seed: 803 },
        ];
  for (const op of fieldOutposts) {
    const oy = getTerrainHeight(op.x, op.z, mapId);
    const opGroup = new THREE.Group();
    opGroup.position.set(op.x, oy, op.z);
    group.add(opGroup);
    const ovb = new VoxelBuilder(op.seed);
    ovb.addVoxelWall(-5.5, 0, -4.0, 11.0, 3.1, 8.0, 0.72, [0x827e76, 0x747068, 0x8f8a82]);
    ovb.addCentered(0, 3.1, 0, 12.2, 0.65, 9.2, 0x847260, 0.05);
    ovb.addCentered(-9.5, 0, 0, 0.45, 13.5, 0.45, 0x6b737b, 0.03);
    ovb.addCentered(-9.5, 11.6, 0, 4.2, 0.2, 0.2, 0x8a939c, 0.02);
    addWillysJeep(ovb, 6.0, 0, -10.0, 'N');
    if (op.hasBarracks) {
      addGableBuilding(ovb, 18, 0, 4, 15.0, 3.6, 6.4, [0xa28c70, 0x907b60], [0x4c5157, 0x41454b], 0.72, {
        roofSteps: 5, chimney: true, parent: opGroup, winMat: warmWindowMat,
      });
      addGableBuilding(ovb, 18, 0, -12, 13.5, 3.5, 6.0, [0x9c8669, 0x8a755a], [0x4c5157, 0x41454b], 0.72, {
        roofSteps: 5,
      });
      addWaterTower(ovb, -18, 0, 12, 8.5, 2.3, 3.8);
      addQuonsetHut(ovb, -22, 0, -10, 10.5, 3.1, true);
      addCargoTruck(ovb, -8, 0, -14, 'W');
    } else {
      addGableBuilding(ovb, 12, 0, 1.5, 8.4, 3.0, 5.4, [0x9c866a, 0x89745a], [0x52575e, 0x464b51], 0.62, {
        roofSteps: 4, parent: opGroup, winMat: warmWindowMat,
      });
    }
    opGroup.add(new THREE.Mesh(ovb.build(), structMat));
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.85, 0.85, 0.85), beaconAmberMat);
    b.position.set(-9.5, 14.0, 0);
    opGroup.add(b);
    remoteBeacons.push(b);
  }

  // ---- Two Animated Orbiting B-29 Observation Bombers (2.4 km & 3.6 km alt) ----
  const b29Aircraft: Array<{ root: THREE.Group; props: THREE.Mesh[] }> = [];
  {
    const planeVB = new VoxelBuilder(845);
    const alu = [0xbcc4cc, 0xa8b1ba, 0xd0d7de];
    const darkAlu = 0x626b74;
    // Fuselage (+Z nose)
    planeVB.addCentered(0, -0.8, 0, 2.8, 2.8, 28.0, alu[0], 0.04);
    planeVB.addCentered(0, -0.5, 14.5, 2.2, 2.1, 3.6, 0x2a3642, 0.02); // glazed cockpit nose
    // Swept main wings
    planeVB.addCentered(0, 0.0, 1.8, 42.0, 0.75, 5.2, alu[1], 0.04);
    planeVB.addCentered(0, 0.0, -1.0, 34.0, 0.65, 2.4, alu[2], 0.04);
    // Horizontal stabilizer & tall vertical tail fin
    planeVB.addCentered(0, 0.2, -12.5, 13.0, 0.55, 2.8, alu[1], 0.03);
    planeVB.addCentered(0, 0.8, -12.2, 0.65, 5.6, 3.8, darkAlu, 0.04);
    // 4 radial engine nacelles
    const nacelleX = [-12.0, -5.8, 5.8, 12.0];
    for (const nx of nacelleX) {
      planeVB.addCentered(nx, -0.35, 3.6, 1.5, 1.5, 4.4, darkAlu, 0.03);
    }
    const planeGeo = planeVB.build();
    const propGeo = new THREE.BoxGeometry(3.2, 0.22, 0.14);

    for (let idx = 0; idx < 2; idx++) {
      const pRoot = new THREE.Group();
      pRoot.add(new THREE.Mesh(planeGeo, structMat));
      const props: THREE.Mesh[] = [];
      for (const nx of nacelleX) {
        const pm = new THREE.Mesh(propGeo, structMat);
        pm.position.set(nx, 0.4, 6.0);
        pRoot.add(pm);
        props.push(pm);
      }
      const navLight = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), beaconRedMat);
      navLight.position.set(0, 6.5, -12.2);
      pRoot.add(navLight);
      group.add(pRoot);
      b29Aircraft.push({ root: pRoot, props });
    }
  }

  // =========================================================================
  // 7B. TIMBERLINE RIVER VALLEY BRIDGES & RIVERSIDE SAWMILL / WATCHTOWER
  // =========================================================================
  const bridges: BridgeEntry[] = [];
  let sawmillTop: THREE.Mesh | null = null;
  let waterWheel: THREE.Group | null = null;
  const sawmillDistM = Math.hypot(-325, 155);
  let sawmillArrival = getShockArrivalTime(sawmillDistM, activeYieldKt);
  let sawmillPsi = getPeakOverpressurePsi(sawmillDistM, activeYieldKt);

  if (mapId === 'river_valley') {
    const addBridge = (
      cx: number,
      cz: number,
      yaw: number,
      spanLen: number,
      width: number,
      steelTruss: boolean,
      seedBase: number,
      minPsi: number
    ) => {
      const bRoot = new THREE.Group();
      bRoot.position.set(cx, 0, cz);
      bRoot.rotation.y = yaw;
      group.add(bRoot);

      const halfL = spanLen * 0.5;
      const halfW = width * 0.5;

      // Stone bank abutments & concrete river piers
      const abutVB = new VoxelBuilder(seedBase);
      const stone = [0x6e6a62, 0x5f5c55, 0x7a766d];
      abutVB.addVoxelWall(-halfL - 3.5, -5.0, -halfW - 0.8, 5.5, 5.4, width + 1.6, 0.9, stone);
      abutVB.addVoxelWall(halfL - 2.0, -5.0, -halfW - 0.8, 5.5, 5.4, width + 1.6, 0.9, stone);
      abutVB.addVoxelWall(-halfL * 0.36 - 1.2, -5.8, -halfW, 2.4, 5.8, width, 0.85, stone);
      abutVB.addVoxelWall(halfL * 0.36 - 1.2, -5.8, -halfW, 2.4, 5.8, width, 0.85, stone);
      bRoot.add(new THREE.Mesh(abutVB.build(), structMat));

      // Breakable deck + truss/timber superstructure
      const deckVB = new VoxelBuilder(seedBase + 1);
      deckVB.addCentered(0, 0.15, 0, spanLen + 2.0, 0.55, width, 0x5b4634, 0.04);
      if (steelTruss) {
        const trussH = 4.6;
        const trussCol = 0x454d56;
        const bays = 6;
        const bayW = spanLen / bays;
        for (const sz of [-halfW + 0.35, halfW - 0.35]) {
          deckVB.addCentered(0, trussH + 0.7, sz, spanLen, 0.42, 0.42, trussCol, 0.03);
          for (let i = 0; i <= bays; i++) {
            const x0 = -halfL + i * bayW;
            deckVB.addCentered(x0, 0.7, sz, 0.42, trussH, 0.42, trussCol, 0.03);
            if (i < bays) {
              const x1 = x0 + bayW;
              if (i % 2 === 0) {
                deckVB.addVoxelLine(x0, 0.7, sz, x1, trussH + 0.7, sz, 0.32, 0x555e68);
              } else {
                deckVB.addVoxelLine(x0, trussH + 0.7, sz, x1, 0.7, sz, 0.32, 0x555e68);
              }
            }
          }
        }
        // Overhead cross struts
        for (let i = 1; i < bays; i++) {
          const x0 = -halfL + i * bayW;
          deckVB.addCentered(x0, trussH + 0.75, 0, 0.36, 0.36, width - 0.4, trussCol, 0.02);
        }
      } else {
        // Timber side guardrails
        for (const sz of [-halfW + 0.3, halfW - 0.3]) {
          deckVB.addCentered(0, 1.25, sz, spanLen, 0.24, 0.24, 0x6a533e, 0.03);
          for (let px = -halfL + 1.5; px <= halfL - 1.5; px += 4.5) {
            deckVB.addCentered(px, 0.45, sz, 0.28, 1.0, 0.28, 0x584432, 0.03);
          }
        }
      }
      const superMesh = new THREE.Mesh(deckVB.build(), structMat);
      bRoot.add(superMesh);

      const bDist = Math.hypot(cx, cz);
      bridges.push({
        group: bRoot,
        superstructure: superMesh,
        distM: bDist,
        arrivalS: getShockArrivalTime(bDist, activeYieldKt),
        outX: cx / Math.max(1, bDist),
        outZ: cz / Math.max(1, bDist),
        minPsi,
      });
    };

    // Bridge #1: West Road over Main River
    addBridge(-260, 0, 0, 68, 9.6, true, 900, 12.0);
    // Bridge #2: Town Road over East Pine Creek
    addBridge(440, -440, Math.PI * 0.25, 52, 9.6, true, 910, 7.5);
    // Bridge #3: North Road over East Pine Creek
    addBridge(0, -286, Math.PI * 0.5, 44, 8.2, false, 920, 10.0);
    // Bridge #4: SW Perimeter Road over West Timber Creek
    addBridge(-4772, 4372, -Math.PI * 0.25, 56, 8.4, false, 925, 5.5);

    // Riverside Sawmill & Ranger Watchtower at (-325, 155)
    const smX = -325;
    const smZ = 155;
    const smY = getTerrainHeight(smX, smZ, mapId) + 0.14;
    const smRoot = new THREE.Group();
    smRoot.position.set(smX, smY, smZ);
    group.add(smRoot);

    const smVB = new VoxelBuilder(930);
    addGableBuilding(smVB, -4, 0, -2, 14.5, 4.4, 9.0, [0x7e6549, 0x6d563e, 0x8b7153], [0x4c5158, 0x3f444a], 0.68, {
      roofSteps: 5, chimney: true, porchSide: 'S', parent: smRoot, winMat: warmWindowMat,
    });
    // Log stacks & lumber piles
    for (let li = 0; li < 4; li++) {
      smVB.addCylinder(-16.0, 0.55, -5.0 + li * 1.4, 0.55, 8.5, 0.45, [0x58422f, 0x4b3827], false);
    }
    smVB.addCentered(-15.5, 0, 6.5, 5.2, 1.6, 3.2, 0x9b7e58, 0.05);
    addCargoTruck(smVB, 12.0, 0, 8.5, 'S');
    addWillysJeep(smVB, 12.0, 0, -7.5, 'N');
    // Ranger Fire Lookout Tower frame (13.5 m)
    const rtx = 18.0;
    const rtz = -16.0;
    for (const [cx, cz] of corners) {
      smVB.addVoxelLine(rtx + cx * 2.2, 0, rtz + cz * 2.2, rtx + cx * 1.2, 10.5, rtz + cz * 1.2, 0.28, 0x5c4632, 0.8);
    }
    for (const ty of [3.4, 6.8, 10.2]) {
      const h = lerp(2.2, 1.2, ty / 10.5);
      for (let c = 0; c < 4; c++) {
        const [ax, az] = corners[c];
        const [bx, bz] = corners[(c + 1) % 4];
        smVB.addVoxelLine(rtx + ax * h, ty, rtz + az * h, rtx + bx * h, ty, rtz + bz * h, 0.2, 0x6b533c);
      }
    }
    smRoot.add(new THREE.Mesh(smVB.build(), structMat));

    const lookoutVB = new VoxelBuilder(935);
    lookoutVB.addCentered(0, 0, 0, 3.8, 0.35, 3.8, 0x6b553f, 0.04);
    lookoutVB.addCentered(0, 0.35, 0, 3.0, 2.5, 3.0, 0x8f7758, 0.04);
    lookoutVB.addCentered(0, 2.85, 0, 4.1, 0.38, 4.1, 0x4f555c, 0.04);
    sawmillTop = new THREE.Mesh(lookoutVB.build(), structMat);
    sawmillTop.position.set(rtx, 10.5, rtz);
    smRoot.add(sawmillTop);

    // Mill waterwheel on bank side (+X)
    const wwVB = new VoxelBuilder(938);
    wwVB.addCylinder(0, 0, 0, 2.4, 0.9, 0.4, [0x5d4732, 0x4d3a28], true, 0.5);
    for (let p = 0; p < 8; p++) {
      const a = (p / 8) * Math.PI * 2;
      wwVB.addVoxelLine(0, 0, 0, Math.cos(a) * 2.5, Math.sin(a) * 2.5, 0, 0.24, 0x6b533c);
    }
    waterWheel = new THREE.Group();
    waterWheel.position.set(5.2, 1.4, -2.0);
    waterWheel.add(new THREE.Mesh(wwVB.build(), structMat));
    smRoot.add(waterWheel);
  }

  // =========================================================================
  // 8. DETERMINISTIC TUMBLING MICROVOXEL DEBRIS POOL
  // =========================================================================
  const debrisGeo = new THREE.BoxGeometry(1, 1, 1);
  const debrisMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const debrisMesh = new THREE.InstancedMesh(debrisGeo, debrisMat, debrisList.length);
  debrisMesh.frustumCulled = false;
  debrisMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < debrisList.length; i++) {
    debrisMesh.setMatrixAt(i, zeroMat);
    debrisMesh.setColorAt(i, debrisList[i].color);
  }
  debrisMesh.instanceMatrix.needsUpdate = true;
  if (debrisMesh.instanceColor) debrisMesh.instanceColor.needsUpdate = true;
  group.add(debrisMesh);

  let arrivalJ = getShockArrivalTime(SITES.jumbo.distanceM, activeYieldKt);
  let psiJ = getPeakOverpressurePsi(SITES.jumbo.distanceM, activeYieldKt);
  let arrivalS = getShockArrivalTime(SITES.sheds.distanceM, activeYieldKt);
  let psiS = getPeakOverpressurePsi(SITES.sheds.distanceM, activeYieldKt);
  let arrivalR = getShockArrivalTime(SITES.ranch.distanceM, activeYieldKt);
  let psiR = getPeakOverpressurePsi(SITES.ranch.distanceM, activeYieldKt);
  let arrival10 = getShockArrivalTime(SITES.s10000.distanceM, activeYieldKt);
  let psi10 = getPeakOverpressurePsi(SITES.s10000.distanceM, activeYieldKt);

  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    arrivalJ = getShockArrivalTime(SITES.jumbo.distanceM, activeYieldKt);
    psiJ = getPeakOverpressurePsi(SITES.jumbo.distanceM, activeYieldKt);
    arrivalS = getShockArrivalTime(SITES.sheds.distanceM, activeYieldKt);
    psiS = getPeakOverpressurePsi(SITES.sheds.distanceM, activeYieldKt);
    arrivalR = getShockArrivalTime(SITES.ranch.distanceM, activeYieldKt);
    psiR = getPeakOverpressurePsi(SITES.ranch.distanceM, activeYieldKt);
    arrival10 = getShockArrivalTime(SITES.s10000.distanceM, activeYieldKt);
    psi10 = getPeakOverpressurePsi(SITES.s10000.distanceM, activeYieldKt);
    sawmillArrival = getShockArrivalTime(sawmillDistM, activeYieldKt);
    sawmillPsi = getPeakOverpressurePsi(sawmillDistM, activeYieldKt);

    for (let i = 0; i < poles.length; i++) {
      const p = poles[i];
      p.arrivalS = getShockArrivalTime(p.distM, activeYieldKt);
      const pPsi = getPeakOverpressurePsi(p.distM, activeYieldKt);
      p.snapStrength = clamp(Math.log10(Math.max(0.2, pPsi / 1.4)) * 0.85, 0.1, 1.0);
    }
    for (let i = 0; i < bridges.length; i++) {
      bridges[i].arrivalS = getShockArrivalTime(bridges[i].distM, activeYieldKt);
    }
    for (let i = 0; i < debrisList.length; i++) {
      const d = debrisList[i];
      d.spawnTime = getShockArrivalTime(d.siteDistM, activeYieldKt) + d.offsetS;
    }
  };

  // Scratch objects for update loop (zero allocations per frame)
  const _pos = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _scale = new THREE.Vector3();
  const _mat = new THREE.Matrix4();
  const _up = new THREE.Vector3(0, 1, 0);
  const _axis = new THREE.Vector3();
  const _litTint = new THREE.Color();
  const _b29Pos = new THREE.Vector3();
  const _b29Dir = new THREE.Vector3();

  const update = (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    b29Flight?: B29FlightOverride | null
  ) => {
    if (Math.abs(blast.yieldKt - activeYieldKt) > 1e-4) {
      setYield(blast.yieldKt);
    }

    const t = blast.t;
    const ablateR = blast.detonated ? blast.fireballRadius * 1.04 : 0;
    const earlyAblateR = blast.detonated && blast.yieldKt > 30 ? blast.earlyFireballRadius * 1.02 : 0;

    // Update shared shader uniforms
    sharedUniforms.uTime.value = t;
    sharedUniforms.uFloodlightsOn.value = blast.detonated ? Math.max(0, 1 - t * 400) : 1.0;
    sharedUniforms.uDawnProgress.value = dawnProgress;
    sharedUniforms.uThermalDose.value = blast.thermalDose;
    sharedUniforms.uScorchRadius.value = blast.scorchRadius;
    sharedUniforms.uEnableAblation.value = earlyAblateR > 2.0 ? 1.0 : 0.0;
    sharedUniforms.uAblateRadius.value = earlyAblateR;
    sharedUniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    sharedUniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    sharedUniforms.uFlashIntensity.value = blast.flashIntensity;
    sharedUniforms.uVioletGlow.value = blast.violetGlow;
    sharedUniforms.uFogHorizonWest.value.copy(fogWest);
    sharedUniforms.uFogHorizonEast.value.copy(fogEast);

    ablateUniforms.uAblateRadius.value = ablateR;
    towerMesh.visible = ablateR < Math.max(210, blast.craterRadius * 1.25);
    piersMesh.visible = !blast.detonated || blast.yieldKt < 1000 || ablateR < 260;

    // Shot tower floodlights, cab lamp & blinking red aviation beacon
    const towerAlive = !blast.detonated || ablateR < 3.0;
    floodLightGroup.visible = towerAlive;
    if (towerAlive) {
      const blinkFreq = t > -3.0 && t < 0 ? 4.2 : 1.15;
      const blink = Math.sin(wallTime * blinkFreq * Math.PI * 2) > -0.1 ? 1.0 : 0.14;
      beaconRedMat.color.setRGB(2.45 * blink, 0.48 * blink, 0.30 * blink);
    }

    // Distant amber marker beacons
    const ambBlink = Math.sin(wallTime * 1.8 * Math.PI) > 0.1 ? 1.0 : 0.18;
    beaconAmberMat.color.setRGB(1.95 * ambBlink, 1.28 * ambBlink, 0.36 * ambBlink);
    for (const b of remoteBeacons) b.visible = true;

    // Radar dish rotation at South Radar Post
    if (radarDish) {
      radarDish.rotation.y = wallTime * 0.65;
    }

    // Orbiting / Player-Piloted B-29 observation bombers
    for (let i = 0; i < b29Aircraft.length; i++) {
      const ac = b29Aircraft[i];
      if (i === 0 && b29Flight) {
        ac.root.visible = !b29Flight.hideModel;
        ac.root.position.copy(b29Flight.pos);
        ac.root.rotation.set(-b29Flight.pitch, b29Flight.yaw, b29Flight.roll, 'YXZ');
      } else {
        ac.root.visible = true;
        getB29OrbitPose(i, t, activeYieldKt, _b29Pos, _b29Dir);
        ac.root.position.copy(_b29Pos);
        const yaw = Math.atan2(_b29Dir.x, _b29Dir.z);
        const bank = i === 0 ? -0.14 : 0.11;
        ac.root.rotation.set(0, yaw, bank, 'YXZ');
      }
      for (let p = 0; p < ac.props.length; p++) {
        ac.props[p].rotation.z = wallTime * 48.0 + p * 1.2;
      }
    }

    // ---- Telegraph poles individual snapping ----
    for (let i = 0; i < poles.length; i++) {
      const p = poles[i];
      if ((p.vaporized && ablateR > 210) || (earlyAblateR > p.distM)) {
        p.group.visible = false;
        continue;
      }
      p.group.visible = true;
      const dt = t - p.arrivalS;
      if (dt <= 0) {
        p.group.quaternion.identity();
        continue;
      }
      _axis.set(-p.dirZ, 0, p.dirX).normalize();
      if (p.snapStrength > 0.45) {
        const fall = smoothstep(0, 0.85, dt) * (Math.PI * 0.47 * p.snapStrength);
        const bounce = Math.exp(-dt * 4.5) * Math.sin(dt * 14.0) * 0.08 * smoothstep(0.55, 0.9, dt);
        p.group.quaternion.setFromAxisAngle(_axis, fall - bounce);
      } else {
        const sway = Math.exp(-dt * 2.2) * Math.sin(dt * 7.5) * 0.34 * p.snapStrength;
        p.group.quaternion.setFromAxisAngle(_axis, sway);
      }
    }

    // ---- JUMBO (732 m) ----
    if (jumboRoot && jumboVessel && jumboGantry && jumboShack && jumboLantern) {
      const dtJ = t - arrivalJ;
      const jumboEngulfed = earlyAblateR > SITES.jumbo.distanceM;
      jumboRoot.visible = !jumboEngulfed;
      _axis.set(-jOutZ, 0, jOutX).normalize();
      if (dtJ <= 0 || psiJ < 1.2) {
        jumboVessel.quaternion.identity();
        jumboGantry.position.set(0, 0, 0);
        jumboGantry.quaternion.identity();
        jumboGantry.scale.set(1, 1, 1);
        jumboShack.position.set(0, 0, 0);
        jumboShack.quaternion.identity();
        jumboShack.scale.set(1, 1, 1);
        jumboLantern.visible = true;
      } else if (psiJ < 4.0) {
        const sway = Math.exp(-dtJ * 2.5) * Math.sin(dtJ * 10.0) * 0.14;
        jumboGantry.quaternion.setFromAxisAngle(_axis, sway);
        jumboGantry.position.set(0, 0, 0);
        jumboGantry.scale.set(1, 1, 1);
        jumboShack.position.set(0, 0, 0);
        jumboShack.quaternion.identity();
        jumboShack.scale.set(1, 1, 1);
        jumboVessel.quaternion.identity();
        jumboLantern.visible = false;
      } else {
        const lean = smoothstep(0, 0.5, dtJ) * 0.036 + Math.exp(-dtJ * 5.0) * Math.sin(dtJ * 24) * 0.02;
        jumboVessel.quaternion.setFromAxisAngle(_axis, lean);

        const f = smoothstep(0, 1.35, dtJ);
        jumboGantry.position.set(jOutX * f * 18.5, Math.sin(f * Math.PI) * 3.8 - f * 2.4, jOutZ * f * 18.5);
        jumboGantry.quaternion.setFromAxisAngle(_axis, f * Math.PI * 0.49);
        jumboGantry.scale.set(1 + f * 0.14, 1 - f * 0.38, 1 + f * 0.14);

        const fs = smoothstep(0, 0.55, dtJ);
        jumboShack.position.set(jOutX * fs * 11.0, -fs * 1.1, jOutZ * fs * 11.0);
        jumboShack.quaternion.setFromAxisAngle(_axis, fs * 1.35);
        jumboShack.scale.set(1 + fs * 0.25, Math.max(0.08, 1 - fs * 0.88), 1 + fs * 0.25);
        jumboLantern.visible = false;
      }
    }

    // ---- TEST SHEDS (1,200 m) ----
    if (
      shedsRoot &&
      shedsWalls &&
      shedsRoof &&
      shedsQuonset &&
      shedsBrickWall &&
      shedsTruck &&
      shedsCanopy &&
      shedsTwoStory &&
      shedsObsTower
    ) {
      const dtS = t - arrivalS;
      const shedsEngulfed = earlyAblateR > SITES.sheds.distanceM;
      shedsRoot.visible = !shedsEngulfed;
      _axis.set(-sOutZ, 0, sOutX).normalize();
      if (dtS <= 0 || psiS < 2.2) {
        shedsWalls.position.set(0, 0, 0);
        shedsWalls.quaternion.identity();
        shedsWalls.scale.set(1, 1, 1);
        shedsRoof.position.set(0, 0, 0);
        shedsRoof.quaternion.identity();
        shedsQuonset.position.set(0, 0, 0);
        shedsQuonset.quaternion.identity();
        shedsQuonset.scale.set(1, 1, 1);
        shedsBrickWall.position.set(0, 0, 0);
        shedsBrickWall.quaternion.identity();
        shedsTruck.position.set(1.5, 0, -10.5);
        shedsTruck.rotation.set(0, 0.65, 0);
        shedsCanopy.position.set(1.5, 0, -10.5);
        shedsCanopy.rotation.set(0, 0.65, 0);
        shedsCanopy.visible = true;
        shedsTwoStory.position.set(0, 0, 0);
        shedsTwoStory.quaternion.identity();
        shedsTwoStory.scale.set(1, 1, 1);
        shedsObsTower.position.set(0, 0, 0);
        shedsObsTower.quaternion.identity();
      } else {
        const sBoost = clamp(Math.sqrt(psiS / 5.5), 0.75, 2.5);
        const fw = smoothstep(0, 0.68, dtS);
        shedsWalls.position.set(sOutX * fw * 9.5 * sBoost, -fw * 1.4, sOutZ * fw * 9.5 * sBoost);
        shedsWalls.quaternion.setFromAxisAngle(_axis, fw * 1.25);
        shedsWalls.scale.set(1 + fw * 0.35, Math.max(0.12, 1 - fw * 0.86), 1 + fw * 0.35);

        const fr = smoothstep(0, 1.9, dtS);
        shedsRoof.position.set(sOutX * fr * 29.0 * sBoost, Math.sin(fr * Math.PI) * 11.5 - fr * 3.8, sOutZ * fr * 29.0 * sBoost);
        shedsRoof.quaternion.setFromAxisAngle(_axis, fr * 2.45);

        const fq = smoothstep(0, 0.9, dtS);
        shedsQuonset.position.set(sOutX * fq * 4.2, -fq * 0.6, sOutZ * fq * 4.2);
        shedsQuonset.quaternion.setFromAxisAngle(_axis, fq * 0.42);
        shedsQuonset.scale.set(1 + fq * 0.15, Math.max(0.45, 1 - fq * 0.52), 1 + fq * 0.15);

        const fb = smoothstep(0, 1.15, dtS);
        shedsBrickWall.position.set(sOutX * fb * 7.5, -fb * 1.6, sOutZ * fb * 7.5);
        shedsBrickWall.quaternion.setFromAxisAngle(_axis, fb * Math.PI * 0.48);

        const ft = smoothstep(0, 1.25, dtS);
        shedsTruck.position.set(1.5 + sOutX * ft * 8.5 * sBoost, Math.sin(ft * Math.PI) * 0.9 + ft * 0.5, -10.5 + sOutZ * ft * 8.5 * sBoost);
        shedsTruck.rotation.set(ft * 0.2, 0.65 + ft * 0.45, ft * 1.05);

        const fc = smoothstep(0, 2.6, dtS);
        shedsCanopy.position.set(1.5 + sOutX * fc * 42.0 * sBoost, Math.sin(fc * Math.PI) * 13.0 - fc * 1.8, -10.5 + sOutZ * fc * 42.0 * sBoost);
        shedsCanopy.rotation.set(fc * 4.2, 0.65 + fc * 3.1, fc * 5.0);

        const f2 = smoothstep(0.05, 0.95, dtS);
        shedsTwoStory.position.set(sOutX * f2 * 7.2 * sBoost, -f2 * 0.85, sOutZ * f2 * 7.2 * sBoost);
        shedsTwoStory.quaternion.setFromAxisAngle(_axis, f2 * 0.36);
        shedsTwoStory.scale.set(1 + f2 * 0.18, Math.max(0.28, 1 - f2 * 0.72), 1 + f2 * 0.18);

        const fo = smoothstep(0, 1.1, dtS);
        shedsObsTower.position.set(sOutX * fo * 3.5, 0, sOutZ * fo * 3.5);
        shedsObsTower.quaternion.setFromAxisAngle(_axis, fo * 0.28 + Math.exp(-dtS * 3.5) * Math.sin(dtS * 12) * 0.08);
      }
    }

    // ---- McDONALD RANCH (3,218 m) ----
    if (ranchRoot && ranchStructures && windmillWheel && ranchLitWindow && ranchLitWindowW) {
      const dtR = t - arrivalR;
      const ranchEngulfed = earlyAblateR > SITES.ranch.distanceM;
      ranchRoot.visible = !ranchEngulfed;
      const baseSpin = wallTime * 1.25 + (t > 0 ? t * 0.6 : 0);
      const blastSpin = dtR > 0 ? (1 - Math.exp(-dtR * 0.8)) * clamp(psiR * 12.0, 2.0, 28.0) : 0;
      windmillWheel.rotation.z = -(baseSpin + blastSpin);
      windmillWheel.rotation.x = dtR > 0 && psiR > 0.5 ? smoothstep(0, 0.5, dtR) * 0.22 + Math.exp(-dtR * 2.5) * Math.sin(dtR * 12) * 0.12 : 0;
      ranchLitWindow.visible = dtR < 0.05 || psiR < 0.4;
      ranchLitWindowW.visible = dtR < 0.05 || psiR < 0.4;
      if (dtR > 0 && psiR >= 4.5) {
        const fr = smoothstep(0, 1.1, dtR);
        _axis.set(-rOutZ, 0, rOutX).normalize();
        ranchStructures.scale.set(1 + fr * 0.15, Math.max(0.35, 1 - fr * 0.62), 1 + fr * 0.15);
        ranchStructures.quaternion.setFromAxisAngle(_axis, fr * 0.22);
      } else {
        ranchStructures.scale.set(1, 1, 1);
        ranchStructures.quaternion.identity();
      }
    }

    // ---- SOUTH-10000 (9,144 m) ----
    const dt10 = t - arrival10;
    if (dt10 > 0 && psi10 > 0.12) {
      const duckAmp = clamp(psi10 * 0.85, 0.12, 0.42);
      const duck = Math.exp(-dt10 * 1.6) * smoothstep(0, 0.12, dt10);
      s10Observers.scale.set(1, 1 - duck * duckAmp, 1);
      s10Observers.position.set(0, 0, duck * 0.45);
    } else {
      s10Observers.scale.set(1, 1, 1);
      s10Observers.position.set(0, 0, 0);
    }

    // ---- VALLEY BRIDGES & RIVERSIDE SAWMILL ----
    for (let i = 0; i < bridges.length; i++) {
      const br = bridges[i];
      if (earlyAblateR > br.distM) {
        br.group.visible = false;
        continue;
      }
      br.group.visible = true;
      const bPsi = getPeakOverpressurePsi(br.distM, activeYieldKt);
      const dtB = t - br.arrivalS;
      if (dtB <= 0 || bPsi < br.minPsi) {
        br.superstructure.position.set(0, 0, 0);
        br.superstructure.quaternion.identity();
        br.superstructure.scale.set(1, 1, 1);
      } else {
        const f = smoothstep(0, 1.35, dtB);
        _axis.set(-br.outZ, 0, br.outX).normalize();
        br.superstructure.position.set(br.outX * f * 8.5, Math.sin(f * Math.PI) * 2.5 - f * 2.2, br.outZ * f * 8.5);
        br.superstructure.quaternion.setFromAxisAngle(_axis, f * 0.65);
        br.superstructure.scale.set(1, Math.max(0.45, 1 - f * 0.5), 1);
      }
    }
    if (waterWheel && sawmillTop) {
      const dtM = t - sawmillArrival;
      waterWheel.rotation.z = -(wallTime * 0.9 + (dtM > 0 ? smoothstep(0, 2.0, dtM) * 3.0 : 0));
      if (dtM > 0 && sawmillPsi >= 4.0) {
        const f = smoothstep(0, 1.0, dtM);
        _axis.set(-155 / sawmillDistM, 0, -325 / sawmillDistM).normalize();
        sawmillTop.quaternion.setFromAxisAngle(_axis, f * Math.PI * 0.45);
      } else {
        sawmillTop.quaternion.identity();
      }
    }

    // ---- Deterministic Tumbling Debris Pool ----
    const flashBoost = clamp(blast.flashIntensity * 1.6, 0, 2.2);
    _litTint.setRGB(
      lerp(0.38, 0.56, dawnProgress) + blast.flashRGB[0] * flashBoost * 0.72,
      lerp(0.40, 0.56, dawnProgress) + blast.flashRGB[1] * flashBoost * 0.68,
      lerp(0.48, 0.60, dawnProgress) + blast.flashRGB[2] * flashBoost * 0.60
    );
    debrisMat.color.copy(_litTint);

    let anyActive = false;
    for (let i = 0; i < debrisList.length; i++) {
      const d = debrisList[i];
      const age = t - d.spawnTime;
      const sitePsi = getPeakOverpressurePsi(d.siteDistM, activeYieldKt);
      if (age <= 0 || age > d.maxLife || sitePsi < d.minPsi || earlyAblateR > d.siteDistM) {
        debrisMesh.setMatrixAt(i, zeroMat);
        continue;
      }
      anyActive = true;
      const horizFactor = (1 - Math.exp(-d.drag * age)) / d.drag;
      const px = d.origin.x + d.vel.x * horizFactor;
      const pz = d.origin.z + d.vel.z * horizFactor;
      let py = d.origin.y + d.vel.y * age - 4.905 * age * age;
      let rotFade = 1.0;
      if (py < d.groundY + d.scale.y * 0.5) {
        py = d.groundY + d.scale.y * 0.5;
        rotFade = 0.0;
      }
      const fadeOut = 1.0 - smoothstep(d.maxLife - 2.5, d.maxLife, age);
      _pos.set(px, py, pz);
      if (rotFade > 0) {
        _quat.setFromAxisAngle(d.rotAxis, d.rotSpeed * age);
      } else {
        _quat.setFromAxisAngle(_up, d.rotSpeed * 2.1);
      }
      _scale.copy(d.scale).multiplyScalar(fadeOut);
      _mat.compose(_pos, _quat, _scale);
      debrisMesh.setMatrixAt(i, _mat);
    }
    debrisMesh.visible = anyActive;
    if (anyActive) {
      debrisMesh.instanceMatrix.needsUpdate = true;
    }
  };

  const dispose = () => {
    group.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.InstancedMesh) {
        obj.geometry.dispose();
      }
    });
    structMat.dispose();
    ablateMat.dispose();
    coneMat.dispose();
    beaconRedMat.dispose();
    beaconAmberMat.dispose();
    floodHeadMat.dispose();
    warmWindowMat.dispose();
    cabGlowMat.dispose();
    debrisMat.dispose();
  };

  return { group, guyWireAnchors, update, setYield, dispose };
}
