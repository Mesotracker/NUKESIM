import * as THREE from 'three';
import {
  BURST_HEIGHT_M,
  BlastState,
  MapId,
  YIELD_KT,
  clamp,
  getPeakOverpressurePsi,
  getShockArrivalTime,
  lerp,
  mulberry32,
  smoothstep,
} from './physics';
import {
  HIGHWAY_X,
  METRO_RIVER_X,
  isCityParkCell,
} from './terrain';
import { VoxelBuilder } from './voxelBuilder';
import type { RegionBurnSummary } from './fire';

export interface CityFireSummaries {
  downtown?: RegionBurnSummary;
  midtown?: RegionBurnSummary;
  industrial?: RegionBurnSummary;
  suburbsE?: RegionBurnSummary;
  suburbsW?: RegionBurnSummary;
  suburbsN?: RegionBurnSummary;
  suburbsS?: RegionBurnSummary;
  park?: RegionBurnSummary;
}

export interface CitySystem {
  group: THREE.Group;
  update: (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fires?: CityFireSummaries
  ) => void;
  setYield: (yieldKt: number) => void;
  dispose: () => void;
}

const CITY_VERT = /* glsl */ `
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

const CITY_INST_VERT = /* glsl */ `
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
    mat4 m = modelMatrix;
    #ifdef USE_INSTANCING
      m = modelMatrix * instanceMatrix;
    #endif
    vec4 wp = m * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormal = normalize(mat3(m) * normal);
    vec4 mv = viewMatrix * wp;
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const CITY_FRAG = /* glsl */ `
  uniform float uWallTime;
  uniform float uThermalDose;
  uniform float uAblateRadius;
  uniform float uScorchRadius;
  uniform float uFireHeat;
  uniform float uFirestormHeat;
  uniform float uBurnChar;
  uniform float uSmolderGlow;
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

  float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
  }

  void main() {
    float ablateGlow = 0.0;
    if (uAblateRadius > 0.5) {
      float dBurst = length(vWorldPos - uBurstOrigin);
      if (dBurst < uAblateRadius) discard;
      float edge = uAblateRadius + max(4.0, uAblateRadius * 0.10);
      ablateGlow = (1.0 - smoothstep(uAblateRadius, edge, dBurst)) * 3.8;
    }

    vec3 N = normalize(vNormal);
    vec3 albedo = vColor;

    // Directional thermal pulse scorch toward Ground Zero
    float rGZ = length(vWorldPos.xz);
    vec3 toGZ = rGZ > 0.1 ? normalize(vec3(-vWorldPos.x, 0.0, -vWorldPos.z)) : vec3(1.0, 0.0, 0.0);
    float facing = clamp(dot(N, toGZ) * 0.5 + 0.5, 0.0, 1.0);
    float scorch = (1.0 - smoothstep(uScorchRadius * 0.45, max(uScorchRadius * 1.18, 2200.0), rGZ)) * uThermalDose * 0.58 * facing;
    albedo = mix(albedo, albedo * vec3(0.24, 0.20, 0.18), scorch);

    // Conflagration fire soot & charring
    vec3 voxCell = floor(vWorldPos * 0.75);
    float charNoise = hash13(voxCell);
    float charPatch = clamp(uBurnChar * (0.56 + 0.56 * charNoise), 0.0, 0.92);
    albedo = mix(albedo, albedo * vec3(0.11, 0.09, 0.085), charPatch);

    // Pre-dawn hemisphere + dawn sun
    vec3 skyAmb = mix(vec3(0.14, 0.20, 0.34), vec3(0.22, 0.29, 0.43), uDawnProgress);
    vec3 lighting = mix(vec3(0.095, 0.08, 0.075), skyAmb, N.y * 0.5 + 0.5) * 1.45;
    vec3 dawnDir = normalize(vec3(0.92, 0.28, -0.28));
    lighting += vec3(1.0, 0.60, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.34, 0.62, uDawnProgress);

    // Urban firelight & firestorm radiance
    float fireTot = clamp(uFireHeat + uFirestormHeat * 0.80, 0.0, 1.6);
    if (fireTot > 0.01) {
      float flicker = 0.76 + 0.24 * sin(uWallTime * 9.5 + vWorldPos.x * 0.14 + vWorldPos.z * 0.18)
        * cos(uWallTime * 5.7 + charNoise * 6.28);
      float wallBounce = mix(0.45, 1.0, clamp(1.0 - abs(N.y) * 0.55, 0.25, 1.0));
      lighting += vec3(1.0, 0.42, 0.09) * fireTot * flicker * wallBounce * 1.38;
    }

    // Blinding radial nuclear flash illumination
    if (uFlashIntensity > 0.001) {
      vec3 toB = uFireballPos - vWorldPos;
      float dB = length(toB);
      vec3 L = toB / max(dB, 0.001);
      float ndl = clamp(dot(N, L) * 0.92 + 0.14, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 9200.0, 1.40));
      float closeBoost = 1.0 + 1.9 / (1.0 + dB / 700.0);
      lighting += uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 3.05;
      lighting += vec3(0.54, 0.28, 0.88) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.68;
    }

    // Glowing cherry-red smoldering interior embers
    vec3 emberGlow = vec3(0.0);
    if (uSmolderGlow > 0.01) {
      float coalMask = smoothstep(0.54, 0.92, charNoise) * smoothstep(-0.2, 2.0, vWorldPos.y);
      float pulse = 0.68 + 0.32 * sin(uWallTime * 2.6 + charNoise * 14.0);
      emberGlow = vec3(1.0, 0.25, 0.03) * coalMask * uSmolderGlow * pulse * 1.30;
    }

    vec3 col = albedo * lighting + emberGlow + vec3(1.0, 0.88, 0.68) * ablateGlow;

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

const CITY_WINDOW_VERT = /* glsl */ `
  attribute vec4 aMeta; // x=rGZ, y=failPsi, z=seed, w=style (0=warm, 1=cool office, 2=amber streetlamp)
  varying vec3 vColor;
  varying float vDist;
  varying float vLightOn;
  varying vec3 vWorldPos;
  uniform float uShockRadius;
  uniform float uYieldScale;
  uniform float uAblateRadius;
  uniform float uWallTime;
  uniform float uDawnProgress;

  void main() {
    mat4 m = modelMatrix;
    #ifdef USE_INSTANCING
      m = modelMatrix * instanceMatrix;
    #endif
    vec4 wp = m * vec4(position, 1.0);
    vWorldPos = wp.xyz;

    float dBurst = length(wp.xyz - vec3(0.0, 29.0, 0.0));
    if (uAblateRadius > 0.5 && dBurst < uAblateRadius) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float rGZ = aMeta.x;
    float passed = smoothstep(rGZ - 4.0, rGZ + 16.0, uShockRadius);
    // Estimate whether shock at rGZ exceeds failPsi: threshold radius scales by cbrt(yieldKt/21)
    // Approximate 2 psi ~ 1700m, 4 psi ~ 1050m, 8 psi ~ 660m at 21 kt
    float maxBreakR = (aMeta.y < 2.2 ? 1950.0 : aMeta.y < 4.5 ? 1180.0 : 720.0) * uYieldScale;
    float broke = passed * step(rGZ, maxBreakR);

    float dawnDim = 1.0 - smoothstep(0.65, 1.0, uDawnProgress) * 0.42;
    vLightOn = (1.0 - broke) * dawnDim;

    if (aMeta.w > 1.5) {
      vColor = vec3(1.15, 0.80, 0.38);
    } else if (aMeta.w > 0.5) {
      vColor = mix(vec3(0.76, 0.88, 1.0), vec3(1.0, 0.86, 0.62), fract(aMeta.z * 7.3));
    } else {
      vColor = mix(vec3(1.0, 0.78, 0.42), vec3(1.0, 0.89, 0.64), fract(aMeta.z * 11.7));
    }
    // Subtle office/home twinkle
    vLightOn *= (0.94 + 0.06 * sin(uWallTime * 1.4 + aMeta.z * 31.0));

    vec4 mv = viewMatrix * wp;
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const CITY_WINDOW_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vDist;
  varying float vLightOn;
  varying vec3 vWorldPos;
  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;

  void main() {
    vec3 lit = vColor * vLightOn;
    vec3 dark = vec3(0.035, 0.04, 0.05);
    vec3 col = mix(dark, lit, clamp(vLightOn, 0.0, 1.0));
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

type DistrictKey =
  | 'downtown'
  | 'midtown'
  | 'industrial'
  | 'suburbsE'
  | 'suburbsW'
  | 'suburbsN'
  | 'suburbsS';

type BreakMode = 'lift' | 'topple' | 'skid' | 'vanish' | 'wall_collapse' | 'bridge_drop';

interface CityBreakPiece {
  obj: THREE.Object3D;
  base: THREE.Vector3;
  baseQuat: THREE.Quaternion;
  rGZ: number;
  tFail: number;
  minPsi: number;
  mode: BreakMode;
  outX: number;
  outZ: number;
  dist: number;
  lift: number;
  spin: number;
  axis: THREE.Vector3;
}

interface SuburbHouse {
  x: number;
  z: number;
  yaw: number;
  archetype: 0 | 1 | 2;
  scaleX: number;
  scaleY: number;
  scaleZ: number;
  rGZ: number;
  tFail: number;
  peakPsi: number;
  outX: number;
  outZ: number;
  seed: number;
  wallSlot: number;
  roofSlot: number;
  ruinSlot: number;
  winSlot: number;
}

interface CityVehicle {
  x: number;
  y: number;
  z: number;
  yaw: number;
  sx: number;
  sy: number;
  sz: number;
  rGZ: number;
  tFail: number;
  peakPsi: number;
  outX: number;
  outZ: number;
  seed: number;
  slot: number;
}

interface CityDebrisChunk {
  origin: THREE.Vector3;
  vel: THREE.Vector3;
  rotAxis: THREE.Vector3;
  rotSpeed: number;
  scale: THREE.Vector3;
  color: THREE.Color;
  offsetS: number;
  spawnTime: number;
  rGZ: number;
  minPsi: number;
}

function buildHouseArchetypeGeos(
  archetype: 0 | 1 | 2
): {
  walls: THREE.BufferGeometry;
  roof: THREE.BufferGeometry;
  ruin: THREE.BufferGeometry;
  win: THREE.BufferGeometry;
} {
  const wallVB = new VoxelBuilder(9100 + archetype * 31);
  const roofVB = new VoxelBuilder(9200 + archetype * 31);
  const ruinVB = new VoxelBuilder(9300 + archetype * 31);
  const winVB = new VoxelBuilder(9400 + archetype * 31);

  if (archetype === 0) {
    // Wide Single-Story Ranch w/ Attached Garage (normalized unit ~14x4.2x10)
    wallVB.addCentered(-1.5, 0.0, 0.0, 9.6, 3.3, 8.0, 0xffffff, 0.04, true);
    wallVB.addCentered(4.5, 0.0, 0.6, 4.4, 2.9, 6.2, 0xf2f0eb, 0.03, true); // attached garage
    wallVB.addCentered(-2.8, 3.3, -1.6, 1.1, 2.2, 1.1, 0x8a483a, 0.04); // brick chimney
    wallVB.addCentered(-1.5, 0.0, 4.35, 3.2, 0.35, 1.3, 0xa8a49c, 0.03, true); // front porch step

    roofVB.addCentered(-1.5, 3.3, 0.0, 10.6, 0.85, 8.9, 0xffffff, 0.04);
    roofVB.addCentered(-1.5, 4.15, 0.0, 9.4, 0.80, 5.8, 0xf5f5f5, 0.04);
    roofVB.addCentered(-1.5, 4.95, 0.0, 8.4, 0.55, 2.6, 0xebebeb, 0.04);
    roofVB.addCentered(4.5, 2.9, 0.6, 5.0, 0.70, 6.9, 0xf7f7f7, 0.04);

    ruinVB.addCentered(-1.5, 0.0, 0.0, 9.8, 0.65, 8.2, 0x26211e, 0.05, true);
    ruinVB.addCentered(-3.8, 0.65, -2.1, 3.2, 1.15, 0.9, 0x38302b, 0.05);
    ruinVB.addCentered(1.2, 0.65, 1.8, 2.6, 0.85, 0.8, 0x2e2723, 0.05);

    winVB.addCentered(-3.9, 1.25, 4.04, 1.5, 1.15, 0.14, 0xffffff, 0.0);
    winVB.addCentered(0.8, 1.25, 4.04, 1.5, 1.15, 0.14, 0xffffff, 0.0);
    winVB.addCentered(-3.5, 1.25, -4.04, 1.6, 1.15, 0.14, 0xffffff, 0.0);
    winVB.addCentered(1.1, 1.25, -4.04, 1.6, 1.15, 0.14, 0xffffff, 0.0);
  } else if (archetype === 1) {
    // 2-Story Suburban Colonial (symmetric box + porch + side wing)
    wallVB.addCentered(0.0, 0.0, 0.0, 10.8, 6.4, 8.4, 0xffffff, 0.04, true);
    wallVB.addCentered(0.0, 0.0, 4.7, 4.2, 0.38, 1.6, 0x9b9890, 0.03, true); // stoop
    wallVB.addCentered(0.0, 2.8, 4.8, 4.2, 0.36, 1.5, 0xe8e5dc, 0.02); // portico roof
    wallVB.addCentered(4.4, 5.2, 0.0, 1.15, 3.4, 1.15, 0x874538, 0.04); // brick chimney

    roofVB.addCentered(0.0, 6.4, 0.0, 11.7, 0.95, 9.4, 0xffffff, 0.04);
    roofVB.addCentered(0.0, 7.35, 0.0, 10.8, 1.05, 6.2, 0xf2f2f2, 0.04);
    roofVB.addCentered(0.0, 8.4, 0.0, 9.6, 0.70, 2.8, 0xe8e8e8, 0.04);

    ruinVB.addCentered(0.0, 0.0, 0.0, 10.8, 0.95, 8.4, 0x26211d, 0.05, true);
    ruinVB.addCentered(-3.4, 0.95, -2.5, 3.4, 1.8, 1.0, 0x3a322d, 0.05);
    ruinVB.addCentered(3.5, 0.95, 2.4, 2.8, 1.35, 0.9, 0x2f2824, 0.05);

    for (const fy of [1.35, 4.15]) {
      winVB.addCentered(-3.1, fy, 4.24, 1.25, 1.35, 0.14, 0xffffff, 0.0);
      winVB.addCentered(3.1, fy, 4.24, 1.25, 1.35, 0.14, 0xffffff, 0.0);
      winVB.addCentered(-3.1, fy, -4.24, 1.25, 1.35, 0.14, 0xffffff, 0.0);
      winVB.addCentered(3.1, fy, -4.24, 1.25, 1.35, 0.14, 0xffffff, 0.0);
    }
    winVB.addCentered(0.0, 4.15, 4.24, 1.15, 1.25, 0.14, 0xffffff, 0.0);
  } else {
    // Cape Cod w/ Dormers & Side Porch
    wallVB.addCentered(0.0, 0.0, 0.0, 10.2, 4.2, 8.0, 0xffffff, 0.04, true);
    wallVB.addCentered(-2.4, 4.2, 2.2, 2.1, 1.5, 2.2, 0xf2eee4, 0.03); // dormer L
    wallVB.addCentered(2.4, 4.2, 2.2, 2.1, 1.5, 2.2, 0xf2eee4, 0.03); // dormer R
    wallVB.addCentered(-6.2, 0.0, 0.0, 2.4, 3.0, 5.4, 0xeae6dc, 0.03, true); // side sunroom

    roofVB.addCentered(0.0, 4.2, 0.0, 11.1, 1.15, 8.9, 0xffffff, 0.04);
    roofVB.addCentered(0.0, 5.35, 0.0, 10.4, 1.10, 5.6, 0xf4f4f4, 0.04);
    roofVB.addCentered(0.0, 6.45, 0.0, 9.5, 0.75, 2.4, 0xebebeb, 0.04);
    roofVB.addCentered(-6.2, 3.0, 0.0, 2.9, 0.55, 6.0, 0xf0f0f0, 0.04);

    ruinVB.addCentered(0.0, 0.0, 0.0, 10.2, 0.72, 8.0, 0x26211e, 0.05, true);
    ruinVB.addCentered(2.8, 0.72, -2.4, 3.0, 1.4, 0.9, 0x38302b, 0.05);

    winVB.addCentered(-2.8, 1.45, 4.04, 1.4, 1.25, 0.14, 0xffffff, 0.0);
    winVB.addCentered(2.8, 1.45, 4.04, 1.4, 1.25, 0.14, 0xffffff, 0.0);
    winVB.addCentered(-2.4, 4.65, 3.34, 1.0, 0.95, 0.14, 0xffffff, 0.0);
    winVB.addCentered(2.4, 4.65, 3.34, 1.0, 0.95, 0.14, 0xffffff, 0.0);
  }

  return {
    walls: wallVB.build(),
    roof: roofVB.build(),
    ruin: ruinVB.build(),
    win: winVB.build(),
  };
}

export function createCitySystem(
  mapId: MapId = 'desert',
  initialYieldKt = YIELD_KT
): CitySystem {
  const group = new THREE.Group();
  group.name = 'MetropolisCitySystem';

  if (mapId !== 'city') {
    return {
      group,
      update: () => {},
      setYield: () => {},
      dispose: () => {},
    };
  }

  let activeYieldKt = initialYieldKt;
  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [];

  const sharedUniforms = {
    uWallTime: { value: 0 },
    uThermalDose: { value: 0 },
    uAblateRadius: { value: 0 },
    uScorchRadius: { value: 740 },
    uBurstOrigin: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFireballPos: { value: new THREE.Vector3(0, 120, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
    uDawnProgress: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1e2638) },
    uFogHorizonEast: { value: new THREE.Color(0x744d40) },
  };

  const districtKeys: DistrictKey[] = [
    'downtown',
    'midtown',
    'industrial',
    'suburbsE',
    'suburbsW',
    'suburbsN',
    'suburbsS',
  ];

  const districtMats: Record<DistrictKey, THREE.ShaderMaterial> = {} as Record<
    DistrictKey,
    THREE.ShaderMaterial
  >;
  const districtInstMats: Record<DistrictKey, THREE.ShaderMaterial> = {} as Record<
    DistrictKey,
    THREE.ShaderMaterial
  >;

  const makeDistrictUniforms = () => ({
    ...sharedUniforms,
    uFireHeat: { value: 0 },
    uFirestormHeat: { value: 0 },
    uBurnChar: { value: 0 },
    uSmolderGlow: { value: 0 },
  });

  for (const key of districtKeys) {
    const uniforms = makeDistrictUniforms();
    const mat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: CITY_VERT,
      fragmentShader: CITY_FRAG,
    });
    const instMat = new THREE.ShaderMaterial({
      uniforms,
      vertexShader: CITY_INST_VERT,
      fragmentShader: CITY_FRAG,
    });
    districtMats[key] = mat;
    districtInstMats[key] = instMat;
    disposableMats.push(mat, instMat);
  }

  const windowUniforms = {
    uShockRadius: { value: 0 },
    uYieldScale: { value: Math.cbrt(initialYieldKt / YIELD_KT) },
    uAblateRadius: sharedUniforms.uAblateRadius,
    uWallTime: sharedUniforms.uWallTime,
    uDawnProgress: sharedUniforms.uDawnProgress,
    uFogHorizonWest: sharedUniforms.uFogHorizonWest,
    uFogHorizonEast: sharedUniforms.uFogHorizonEast,
  };
  const windowMat = new THREE.ShaderMaterial({
    uniforms: windowUniforms,
    vertexShader: CITY_WINDOW_VERT,
    fragmentShader: CITY_WINDOW_FRAG,
  });
  disposableMats.push(windowMat);

  const rand = mulberry32(20250716);
  let seed = 4401;

  const breakPieces: CityBreakPiece[] = [];
  const registerBreak = (
    obj: THREE.Object3D,
    mode: BreakMode,
    minPsi: number,
    dist: number,
    lift: number,
    spin: number
  ) => {
    obj.updateMatrix();
    const wx = obj.position.x;
    const wz = obj.position.z;
    const rGZ = Math.max(20, Math.hypot(wx, wz));
    const nx = wx / rGZ;
    const nz = wz / rGZ;
    const jitterAng = (rand() - 0.5) * 0.36;
    const cs = Math.cos(jitterAng);
    const sn = Math.sin(jitterAng);
    const outX = nx * cs - nz * sn;
    const outZ = nx * sn + nz * cs;
    breakPieces.push({
      obj,
      base: obj.position.clone(),
      baseQuat: obj.quaternion.clone(),
      rGZ,
      tFail: getShockArrivalTime(rGZ, activeYieldKt),
      minPsi,
      mode,
      outX,
      outZ,
      dist,
      lift,
      spin,
      axis: new THREE.Vector3(-outZ, 0, outX).normalize(),
    });
  };

  const addVoxelGroupMesh = (
    vb: VoxelBuilder,
    mat: THREE.Material,
    parent: THREE.Object3D = group
  ): THREE.Mesh => {
    const geo = vb.build();
    disposableGeos.push(geo);
    const m = new THREE.Mesh(geo, mat);
    parent.add(m);
    return m;
  };

  // Window instance collector (single draw call for thousands of glowing office & street lights!)
  const winMatrices: THREE.Matrix4[] = [];
  const winMetas: number[] = [];
  const _wDummy = new THREE.Object3D();

  const pushGlowingWindow = (
    wx: number,
    wy: number,
    wz: number,
    sx: number,
    sy: number,
    sz: number,
    yaw: number,
    failPsi: number,
    style: 0 | 1 | 2
  ) => {
    _wDummy.position.set(wx, wy, wz);
    _wDummy.rotation.set(0, yaw, 0);
    _wDummy.scale.set(sx, sy, sz);
    _wDummy.updateMatrix();
    winMatrices.push(_wDummy.matrix.clone());
    winMetas.push(Math.hypot(wx, wz), failPsi, rand(), style);
  };

  // ============================================================================
  // 1. GRAND CIVIC PLAZA (r < 126 m around Ground Zero)
  // ============================================================================
  const plazaVB = new VoxelBuilder(seed++);
  // Outer octagonal balustrade curb & corner monument bollards
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    const rx = Math.cos(a) * 116;
    const rz = Math.sin(a) * 116;
    plazaVB.addCentered(rx, 0, rz, 4.2, 2.2, 4.2, 0xbab3a5, 0.03, true);
    if (i % 4 === 2) {
      // 4 Plaza stone fountains
      const fx = Math.cos(a) * 76;
      const fz = Math.sin(a) * 76;
      plazaVB.addCentered(fx, 0, fz, 14, 1.3, 14, 0xa8a39a, 0.03, true);
      plazaVB.addCentered(fx, 0.9, fz, 10.5, 0.5, 10.5, 0x3b6778, 0.02);
      plazaVB.addCentered(fx, 1.3, fz, 2.8, 3.8, 2.8, 0x9b968d, 0.03);
    }
  }
  addVoxelGroupMesh(plazaVB, districtMats.downtown);

  // Breakable Civic Obelisks & Plaza Lamps
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
    const px = Math.cos(a) * 92;
    const pz = Math.sin(a) * 92;
    const obVB = new VoxelBuilder(seed++);
    obVB.addCentered(0, 0, 0, 2.6, 8.5, 2.6, 0xc7bfb0, 0.03, true);
    obVB.addCentered(0, 8.5, 0, 1.4, 2.2, 1.4, 0x74857a, 0.03);
    const mesh = addVoxelGroupMesh(obVB, districtMats.downtown);
    mesh.position.set(px, 0, pz);
    registerBreak(mesh, 'topple', 6.0, 28, 8, 1.6);
  }

  // ============================================================================
  // 2. MONUMENTAL CIVIC LANDMARKS: CITY HALL (-300,-300) & GRAND RAIL TERMINAL (60,-420)
  // ============================================================================
  {
    // City Hall & Capitol Mall at (-300, -300)
    const chX = -300;
    const chZ = -300;
    const chBase = new VoxelBuilder(seed++);
    chBase.addCentered(chX, 0, chZ, 68, 5.0, 54, 0xc2b9a7, 0.03, true); // granite plinth
    chBase.addCentered(chX, 5.0, chZ, 58, 17.5, 44, 0xd1c7b4, 0.04); // main hall body
    // Colonnade facing Plaza (+X/+Z side)
    for (let k = -22; k <= 22; k += 6.2) {
      chBase.addCentered(chX + 30.5, 0, chZ + k, 2.4, 21.0, 2.4, 0xe0d7c4, 0.03, true);
    }
    chBase.addCentered(chX, 22.5, chZ, 26, 12.0, 26, 0xc9bfa9, 0.04); // drum base
    addVoxelGroupMesh(chBase, districtMats.downtown);

    // Breakable Portico Pediment & Golden Dome
    const chDomeVB = new VoxelBuilder(seed++);
    chDomeVB.addCentered(0, 0, 0, 22, 7.5, 22, 0x4b6e65, 0.04);
    chDomeVB.addCentered(0, 7.5, 0, 15, 6.2, 15, 0xb8964e, 0.03);
    chDomeVB.addCentered(0, 13.7, 0, 4.5, 6.8, 4.5, 0xd4b262, 0.03);
    const chDomeMesh = addVoxelGroupMesh(chDomeVB, districtMats.downtown);
    chDomeMesh.position.set(chX, 34.5, chZ);
    registerBreak(chDomeMesh, 'lift', 5.5, 42, 18, 2.2);

    // Warm windows on City Hall
    for (let k = -20; k <= 20; k += 6.5) {
      pushGlowingWindow(chX + 29.2, 11.5, chZ + k, 0.25, 4.2, 2.2, 0, 3.2, 0);
      pushGlowingWindow(chX - 29.2, 11.5, chZ + k, 0.25, 4.2, 2.2, 0, 3.2, 0);
      pushGlowingWindow(chX + k, 11.5, chZ + 22.2, 2.2, 4.2, 0.25, 0, 3.2, 0);
    }

    // Grand Rail Terminal at (60, -420)
    const rtX = 60;
    const rtZ = -420;
    const rtBase = new VoxelBuilder(seed++);
    rtBase.addCentered(rtX, 0, rtZ, 78, 19, 48, 0xb0a390, 0.04, true);
    rtBase.addCentered(rtX - 26, 19, rtZ + 14, 15, 32, 15, 0xbaad98, 0.04); // clock tower shaft
    addVoxelGroupMesh(rtBase, districtMats.downtown);

    const rtRoofVB = new VoxelBuilder(seed++);
    rtRoofVB.addCentered(0, 0, 0, 72, 6.5, 42, 0x42525e, 0.04);
    const rtRoof = addVoxelGroupMesh(rtRoofVB, districtMats.downtown);
    rtRoof.position.set(rtX, 19, rtZ);
    registerBreak(rtRoof, 'lift', 4.5, 35, 16, 1.8);

    const rtSpireVB = new VoxelBuilder(seed++);
    rtSpireVB.addCentered(0, 0, 0, 11, 9.5, 11, 0x3b635a, 0.04);
    rtSpireVB.addCentered(0, 9.5, 0, 3.0, 9.0, 3.0, 0x9fa3a8, 0.03);
    const rtSpire = addVoxelGroupMesh(rtSpireVB, districtMats.downtown);
    rtSpire.position.set(rtX - 26, 51, rtZ + 14);
    registerBreak(rtSpire, 'topple', 4.2, 32, 12, 2.1);

    for (let k = -28; k <= 28; k += 8) {
      pushGlowingWindow(rtX + k, 9.5, rtZ + 24.2, 3.6, 8.5, 0.25, 0, 2.6, 0);
      pushGlowingWindow(rtX + k, 9.5, rtZ - 24.2, 3.6, 8.5, 0.25, 0, 2.6, 0);
    }
  }

  // ============================================================================
  // 3. DOWNTOWN FINANCIAL CORE & SKYSCRAPER DISTRICT (165 m .. 960 m)
  // ============================================================================
  const downtownStaticVB = new VoxelBuilder(seed++);
  const downtownSteelVB = new VoxelBuilder(seed++);

  const PAL_DECO_STONE = [0xc7beab, 0xbab09d, 0xd4cbb8, 0xa89f8f];
  const PAL_MODERN_STEEL = [0x4c5664, 0x576372, 0x3f4956, 0x616c7a];
  const PAL_BRICK_TOWER = [0x8c5646, 0x9b624f, 0x7c4c3f, 0x6e473c];
  const PAL_MIDTOWN_BRICK = [0x8f5b4a, 0x9c6d56, 0x7a5143, 0xa98468, 0x6f5951];

  const addTower = (
    tx: number,
    tz: number,
    w: number,
    d: number,
    h: number,
    style: 'deco' | 'modern' | 'brick',
    heroFrame: boolean,
    exactFlatCap = false
  ) => {
    const pal =
      style === 'deco'
        ? PAL_DECO_STONE
        : style === 'modern'
          ? PAL_MODERN_STEEL
          : PAL_BRICK_TOWER;
    const baseCol = pal[Math.floor(rand() * pal.length)];
    const podH = clamp(h * 0.24, 9, 24);
    const midH = h * 0.56;
    const crownH = Math.max(8, h - podH - midH);

    // Podium base always stays anchored (static urban core)
    downtownStaticVB.addCentered(tx, 0, tz, w, podH, d, baseCol, 0.04, true);

    if (heroFrame) {
      // Exposed inner structural steel I-beam cage revealed when outer cladding strips off!
      const frameCol = 0x5a463d;
      const fw = w * 0.78;
      const fd = d * 0.78;
      const cSize = 1.6;
      for (const sx of [-fw * 0.5, 0, fw * 0.5]) {
        for (const sz of [-fd * 0.5, 0, fd * 0.5]) {
          if (sx === 0 && sz === 0) continue;
          downtownSteelVB.addCentered(tx + sx, podH, tz + sz, cSize, midH + crownH * 0.75, cSize, frameCol, 0.03);
        }
      }
      for (let fy = podH + 7; fy < h - 4; fy += 7.5) {
        downtownSteelVB.addCentered(tx, fy, tz - fd * 0.5, fw, 0.8, 1.1, frameCol, 0.02);
        downtownSteelVB.addCentered(tx, fy, tz + fd * 0.5, fw, 0.8, 1.1, frameCol, 0.02);
        downtownSteelVB.addCentered(tx - fw * 0.5, fy, tz, 1.1, 0.8, fd, frameCol, 0.02);
        downtownSteelVB.addCentered(tx + fw * 0.5, fy, tz, 1.1, 0.8, fd, frameCol, 0.02);
      }

      // Breakable outer cladding shell that sheds above 9.5 psi
      const cladVB = new VoxelBuilder(seed++);
      const mw = w * 0.86;
      const md = d * 0.86;
      cladVB.addCentered(0, 0, 0, mw, midH, md, baseCol, 0.04);
      cladVB.addCentered(0, midH, 0, mw * 0.82, crownH, md * 0.82, baseCol, 0.04);
      const cladMesh = addVoxelGroupMesh(cladVB, districtMats.downtown);
      cladMesh.position.set(tx, podH, tz);
      registerBreak(cladMesh, 'wall_collapse', 9.2, 34, 6, 1.2);
    } else {
      const mw = w * 0.86;
      const md = d * 0.86;
      downtownStaticVB.addCentered(tx, podH, tz, mw, midH, md, baseCol, 0.04);
      downtownStaticVB.addCentered(
        tx,
        podH + midH,
        tz,
        mw * 0.80,
        crownH,
        md * 0.80,
        baseCol,
        0.04
      );
    }

    // Breakable rooftop spire / penthouse / water tank
    if (!exactFlatCap) {
      const capVB = new VoxelBuilder(seed++);
      if (style === 'deco' && h > 68) {
        capVB.addCentered(0, 0, 0, w * 0.42, 7.5, d * 0.42, 0xcfc7b4, 0.03);
        capVB.addCentered(0, 7.5, 0, 1.8, 16 + rand() * 14, 1.8, 0xb2b8bf, 0.02);
      } else {
        capVB.addCentered(-w * 0.16, 0, 0, 4.6, 4.2, 4.6, 0x676b72, 0.03); // HVAC penthouse
        capVB.addCentered(w * 0.16, 0, 0, 3.2, 5.2, 3.2, 0x70543d, 0.04); // timber roof tank
      }
      const capMesh = addVoxelGroupMesh(capVB, districtMats.downtown);
      capMesh.position.set(tx, h, tz);
      registerBreak(capMesh, 'topple', 4.6, 30, 12, 1.9);
    }

    // Glowing office windows across tower shaft (both faces X and Z)
    const stepY = 5.4;
    const cw = w * 0.86;
    const cd = d * 0.86;
    for (let wy = 5.0; wy < podH + midH - 2.0; wy += stepY) {
      const ww = wy < podH ? w : cw;
      const dd = wy < podH ? d : cd;
      const styleWin: 0 | 1 = style === 'modern' ? 1 : 0;
      const colsX = Math.max(2, Math.floor((ww - 4) / 6.5));
      for (let i = 0; i < colsX; i++) {
        if (rand() < 0.28) continue;
        const ox = -ww * 0.36 + (i / Math.max(1, colsX - 1)) * ww * 0.72;
        pushGlowingWindow(tx + ox, wy, tz + dd * 0.5 + 0.14, 2.2, 2.3, 0.16, 0, 2.2, styleWin);
        pushGlowingWindow(tx + ox, wy, tz - dd * 0.5 - 0.14, 2.2, 2.3, 0.16, 0, 2.2, styleWin);
      }
      const colsZ = Math.max(2, Math.floor((dd - 4) / 6.5));
      for (let i = 0; i < colsZ; i++) {
        if (rand() < 0.28) continue;
        const oz = -dd * 0.36 + (i / Math.max(1, colsZ - 1)) * dd * 0.72;
        pushGlowingWindow(tx + ww * 0.5 + 0.14, wy, tz + oz, 0.16, 2.3, 2.2, 0, 2.2, styleWin);
        pushGlowingWindow(tx - ww * 0.5 - 0.14, wy, tz + oz, 0.16, 2.3, 2.2, 0, 2.2, styleWin);
      }
    }
  };

  for (let gx = -7; gx <= 6; gx++) {
    for (let gz = -7; gz <= 6; gz++) {
      if (isCityParkCell(gx, gz)) continue;
      // City Hall block (-3, -3) & Rail Terminal (0, -4) already placed
      if (gx === -3 && gz === -3) continue;
      if (gx === 0 && gz === -4) continue;

      const cx = gx * 120 + 60;
      const cz = gz * 120 + 60;
      const rBlock = Math.hypot(cx, cz);
      if (rBlock < 168 || rBlock > 940) continue;

      // Special Commerce Tower at (420, -300) for CAM-03 Rooftop Overlook [418, 88.0, -310]
      if (gx === 3 && gz === -3) {
        addTower(420, -300, 46, 44, 87.5, 'deco', false, true);
        continue;
      }

      const numInBlock = rBlock < 540 ? 2 : 3;
      for (let b = 0; b < numInBlock; b++) {
        const ox = numInBlock === 2 ? (b === 0 ? -21 : 21) : b === 0 ? -22 : b === 1 ? 21 : 0;
        const oz = numInBlock === 2 ? (rand() - 0.5) * 26 : b === 2 ? 22 : -18;
        const tx = cx + ox;
        const tz = cz + oz;
        const tallBias = 1.0 - smoothstep(220, 940, rBlock);
        const h = lerp(24, 138, Math.pow(rand(), 1.15) * (0.42 + 0.58 * tallBias));
        const w = 24 + rand() * 14;
        const d = 22 + rand() * 14;
        const styleRoll = rand();
        const style = styleRoll < 0.44 ? 'deco' : styleRoll < 0.78 ? 'modern' : 'brick';
        const heroFrame = rBlock < 560 && h > 58 && b === 0;
        addTower(tx, tz, w, d, h, style, heroFrame, false);
      }
    }
  }
  addVoxelGroupMesh(downtownStaticVB, districtMats.downtown);
  addVoxelGroupMesh(downtownSteelVB, districtMats.downtown);

  // ============================================================================
  // 4. EMERALD CENTRAL PARK PROPS (x in [240..600], z in [240..600])
  // ============================================================================
  {
    const parkVB = new VoxelBuilder(seed++);
    // Pond stone coping & central fountain at (420, 420)
    parkVB.addCentered(420, 0.0, 420, 46, 0.75, 40, 0x8e897f, 0.03, true);
    parkVB.addCentered(420, 0.4, 420, 40, 0.45, 34, 0x2a566b, 0.02);
    // Park benches along central paths
    for (let k = -80; k <= 80; k += 40) {
      parkVB.addCentered(360 + k, 0, 470, 3.6, 1.0, 1.2, 0x6e4b30, 0.04, true);
      parkVB.addCentered(480 - k, 0, 365, 3.6, 1.0, 1.2, 0x6e4b30, 0.04, true);
    }
    addVoxelGroupMesh(parkVB, districtMats.midtown);

    // Octagonal park bandstand gazebo (rotatable/liftable on blast)
    const gazVB = new VoxelBuilder(seed++);
    gazVB.addCentered(0, 0, 0, 14, 1.2, 14, 0xaba292, 0.03, true);
    for (const px of [-5.5, 5.5]) {
      for (const pz of [-5.5, 5.5]) {
        gazVB.addCentered(px, 1.2, pz, 0.9, 4.2, 0.9, 0xede8dc, 0.02);
      }
    }
    gazVB.addCentered(0, 5.4, 0, 15.2, 1.8, 15.2, 0x3b5c4d, 0.04);
    gazVB.addCentered(0, 7.2, 0, 8.5, 1.5, 8.5, 0x345143, 0.04);
    const gaz = addVoxelGroupMesh(gazVB, districtMats.midtown);
    gaz.position.set(330, 0, 360);
    registerBreak(gaz, 'lift', 3.4, 34, 16, 2.2);
  }

  // ============================================================================
  // 5. METRO RIVER SEAWALLS & 7 MULTI-LANE BRIDGES (x = -1560)
  // ============================================================================
  {
    const wallVB = new VoxelBuilder(seed++);
    for (let zSeg = -4800; zSeg < 4800; zSeg += 240) {
      wallVB.addPrism(METRO_RIVER_X - 43, -3.5, zSeg, 7.5, 4.8, 240, 0x777a80, 0.03);
      wallVB.addPrism(METRO_RIVER_X + 35.5, -3.5, zSeg, 7.5, 4.8, 240, 0x777a80, 0.03);
    }
    addVoxelGroupMesh(wallVB, districtMats.midtown);

    const bridgeZs = [0, -480, 480, -960, 960, -1920, 1920];
    for (const bz of bridgeZs) {
      const isMainArch = bz === 0;
      const deckW = isMainArch ? 28 : 19;
      const pierVB = new VoxelBuilder(seed++);
      pierVB.addCentered(METRO_RIVER_X - 42, -3.6, bz, 8, 5.4, deckW + 4, 0x6f7277, 0.03);
      pierVB.addCentered(METRO_RIVER_X + 42, -3.6, bz, 8, 5.4, deckW + 4, 0x6f7277, 0.03);
      pierVB.addCentered(METRO_RIVER_X - 18, -4.4, bz, 4.5, 5.8, deckW + 2, 0x64676c, 0.03);
      pierVB.addCentered(METRO_RIVER_X + 18, -4.4, bz, 4.5, 5.8, deckW + 2, 0x64676c, 0.03);
      addVoxelGroupMesh(pierVB, districtMats.midtown);

      // Breakable bridge deck & steel arches
      const spanVB = new VoxelBuilder(seed++);
      spanVB.addCentered(0, 0, 0, 86, 2.2, deckW, 0x353940, 0.03); // asphalt deck
      spanVB.addCentered(0, 2.2, -deckW * 0.48, 86, 1.4, 1.2, 0x9aa0a8, 0.03);
      spanVB.addCentered(0, 2.2, deckW * 0.48, 86, 1.4, 1.2, 0x9aa0a8, 0.03);
      if (isMainArch) {
        // Grand Steel Tied Arch Bridge at z = 0
        for (const az of [-deckW * 0.44, deckW * 0.44]) {
          spanVB.addVoxelLine(-40, 2.2, az, -20, 18.0, az, 1.6, 0x45586b);
          spanVB.addVoxelLine(-20, 18.0, az, 0, 23.0, az, 1.6, 0x45586b);
          spanVB.addVoxelLine(0, 23.0, az, 20, 18.0, az, 1.6, 0x45586b);
          spanVB.addVoxelLine(20, 18.0, az, 40, 2.2, az, 1.6, 0x45586b);
          for (let sx = -28; sx <= 28; sx += 14) {
            const archY = 23.0 - (sx * sx) / 86;
            spanVB.addCentered(sx, 2.2, az, 0.7, archY - 2.2, 0.7, 0x768494, 0.02);
          }
        }
        // Overhead cross bracing
        for (let sx = -18; sx <= 18; sx += 18) {
          spanVB.addCentered(sx, 19.5, 0, 1.4, 1.2, deckW * 0.88, 0x45586b, 0.02);
        }
      }
      const spanMesh = addVoxelGroupMesh(spanVB, districtMats.midtown);
      spanMesh.position.set(METRO_RIVER_X, 1.4, bz);
      registerBreak(spanMesh, 'bridge_drop', isMainArch ? 8.2 : 6.4, 18, 5, 0.25);

      // Bridge lamps
      for (let lx = -30; lx <= 30; lx += 30) {
        pushGlowingWindow(METRO_RIVER_X + lx, 5.2, bz - deckW * 0.42, 0.7, 0.7, 0.7, 0, 4.5, 2);
        pushGlowingWindow(METRO_RIVER_X + lx, 5.2, bz + deckW * 0.42, 0.7, 0.7, 0.7, 0, 4.5, 2);
      }
    }
  }

  // ============================================================================
  // 6. MIDTOWN COMMERCIAL & INDUSTRIAL RING (940 m .. 2,020 m)
  // ============================================================================
  const midtownVB = new VoxelBuilder(seed++);
  const industrialVB = new VoxelBuilder(seed++);

  for (let gx = -17; gx <= 16; gx++) {
    for (let gz = -17; gz <= 16; gz++) {
      if (isCityParkCell(gx, gz)) continue;
      const cx = gx * 120 + 60;
      const cz = gz * 120 + 60;
      if (Math.abs(cx - METRO_RIVER_X) < 95) continue;
      const rBlock = Math.hypot(cx, cz);
      if (rBlock < 940 || rBlock > 2020) continue;

      const isIndSector = cx > 850 && cz > 750;
      if (isIndSector) {
        // East Rail & Industrial Power District
        for (let w = 0; w < 2; w++) {
          const wx = cx + (w === 0 ? -21 : 21);
          const wz = cz + (rand() - 0.5) * 26;
          const wh = 10 + rand() * 8;
          industrialVB.addCentered(wx, 0, wz, 30 + rand() * 10, wh, 26 + rand() * 10, 0x625a55, 0.04, true);
          industrialVB.addCentered(wx, wh, wz, 28, 2.2, 24, 0x45494e, 0.03);
        }
        // Cylindrical petroleum tanks & brick smokestacks in central industrial blocks
        if ((gx + gz) % 3 === 0) {
          const tankVB = new VoxelBuilder(seed++);
          tankVB.addCentered(0, 0, 0, 14, 11, 14, 0xbabec4, 0.03, true);
          tankVB.addCentered(0, 11, 0, 12, 1.5, 12, 0xd0d4da, 0.02);
          const tankMesh = addVoxelGroupMesh(tankVB, districtMats.industrial);
          tankMesh.position.set(cx + 18, 0, cz - 18);
          registerBreak(tankMesh, 'topple', 5.4, 24, 8, 1.4);
        }
        if (gx === 11 && gz === 11) {
          // Power Plant w/ 3 Tall Smokestacks at Industrial Landmark (1320, 1320)
          industrialVB.addCentered(cx, 0, cz, 56, 22, 46, 0x5c473f, 0.04, true);
          for (const sx of [-18, 0, 18]) {
            const stVB = new VoxelBuilder(seed++);
            stVB.addCentered(0, 0, 0, 5.4, 46, 5.4, 0x6e473c, 0.04);
            stVB.addCentered(0, 42, 0, 6.2, 4, 6.2, 0xc9bdb2, 0.03);
            const stMesh = addVoxelGroupMesh(stVB, districtMats.industrial);
            stMesh.position.set(cx + sx, 22, cz - 12);
            registerBreak(stMesh, 'topple', 4.4, 30, 6, 1.55);
          }
        }
      } else {
        // Midtown 4-8 story brick apartments, offices, shops, hospital & schools
        const blockBuildings = 3 + Math.floor(rand() * 2);
        const offsets = [
          [-22, -22],
          [22, -22],
          [-22, 22],
          [22, 22],
        ];
        for (let i = 0; i < blockBuildings; i++) {
          const [ox, oz] = offsets[i];
          const bx = cx + ox + (rand() - 0.5) * 4;
          const bz = cz + oz + (rand() - 0.5) * 4;
          const bw = 24 + rand() * 12;
          const bd = 22 + rand() * 11;
          const bh = 13 + rand() * 19 * (1.0 - smoothstep(940, 2000, rBlock) * 0.45);
          const col = PAL_MIDTOWN_BRICK[Math.floor(rand() * PAL_MIDTOWN_BRICK.length)];
          midtownVB.addCentered(bx, 0, bz, bw, bh, bd, col, 0.045, true);
          // Roof parapet & breakable roof deck
          if ((gx + gz + i) % 3 === 0) {
            const rfVB = new VoxelBuilder(seed++);
            rfVB.addCentered(0, 0, 0, bw + 0.8, 1.6, bd + 0.8, 0x3b3e42, 0.03);
            rfVB.addCentered(4, 1.6, 0, 4.2, 3.2, 4.2, 0x6f543e, 0.03);
            const rf = addVoxelGroupMesh(rfVB, districtMats.midtown);
            rf.position.set(bx, bh, bz);
            registerBreak(rf, 'lift', 4.2, 26, 14, 1.8);
          } else {
            midtownVB.addCentered(bx, bh, bz, bw + 0.6, 1.2, bd + 0.6, 0x393c40, 0.03);
          }
          // Glowing apartment & shopfront windows
          for (let wy = 4.2; wy < bh - 2.5; wy += 4.8) {
            if (rand() < 0.42) continue;
            pushGlowingWindow(bx - 5.5, wy, bz + bd * 0.5 + 0.14, 2.2, 2.0, 0.16, 0, 2.4, 0);
            pushGlowingWindow(bx + 5.5, wy, bz + bd * 0.5 + 0.14, 2.2, 2.0, 0.16, 0, 2.4, 0);
            pushGlowingWindow(bx - 5.5, wy, bz - bd * 0.5 - 0.14, 2.2, 2.0, 0.16, 0, 2.4, 0);
          }
        }
      }
    }
  }
  addVoxelGroupMesh(midtownVB, districtMats.midtown);
  addVoxelGroupMesh(industrialVB, districtMats.industrial);

  // ============================================================================
  // 7. SPRAWLING CITY SUBURBS (2,000 m .. 4,620 m across E / W / N / S quadrants)
  // ============================================================================
  const suburbHouses: SuburbHouse[] = [];
  const suburbLandmarkVB = new VoxelBuilder(seed++);

  const PAL_SIDING = [
    0xe4dfd3, // warm ivory clapboard
    0xc8d2c2, // sage green
    0xb5c2cd, // colonial slate blue
    0xdcc9a2, // buttery yellow
    0xb36c57, // suburban red brick
    0xd3c4b3, // sandstone beige
  ];
  const PAL_ROOF_SHINGLE = [0x3d4045, 0x574437, 0x2f363d, 0x6b4b3d];

  // Place Neighborhood Suburban Landmarks (Elementary School, Church, Strip Plaza, Water Towers)
  {
    // Eastview Elementary School at (2580, -60)
    suburbLandmarkVB.addCentered(2580, 0, -60, 48, 8.5, 28, 0xb8664e, 0.04, true);
    suburbLandmarkVB.addCentered(2580, 8.5, -60, 50, 1.4, 30, 0x45494e, 0.03);
    // Eastview Church w/ Steeple at (2700, 300)
    suburbLandmarkVB.addCentered(2700, 0, 300, 18, 10.5, 28, 0xe8e3d8, 0.03, true);
    const steepleVB = new VoxelBuilder(seed++);
    steepleVB.addCentered(0, 0, 0, 6.2, 8.5, 6.2, 0xf0ece2, 0.03);
    steepleVB.addCentered(0, 8.5, 0, 3.2, 11.0, 3.2, 0x434a54, 0.03);
    const stp = addVoxelGroupMesh(steepleVB, districtMats.suburbsE);
    stp.position.set(2700, 10.5, 308);
    registerBreak(stp, 'topple', 3.0, 26, 8, 1.8);

    // Westpark Strip Mall & Diner at (-2580, 300)
    suburbLandmarkVB.addCentered(-2580, 0, 300, 52, 6.4, 18, 0xc7bba8, 0.04, true);
    pushGlowingWindow(-2580, 3.0, 309.2, 42, 2.8, 0.2, 0, 1.9, 1);

    // North Oaks & Southgate Municipal Water Towers
    for (const [wx, wz, dKey] of [
      [60, -2580, 'suburbsN'],
      [-60, 2580, 'suburbsS'],
    ] as Array<[number, number, DistrictKey]>) {
      const wtVB = new VoxelBuilder(seed++);
      for (const lx of [-4.5, 4.5]) {
        for (const lz of [-4.5, 4.5]) {
          wtVB.addCentered(lx, 0, lz, 1.1, 22, 1.1, 0x7c848c, 0.03);
        }
      }
      wtVB.addCentered(0, 22, 0, 13, 9.5, 13, 0xb8c2cc, 0.03);
      wtVB.addCentered(0, 31.5, 0, 9.5, 2.8, 9.5, 0x9aa4ae, 0.03);
      const wt = addVoxelGroupMesh(wtVB, districtMats[dKey]);
      wt.position.set(wx, 0, wz);
      registerBreak(wt, 'topple', 3.8, 28, 6, 1.35);
    }
  }
  addVoxelGroupMesh(suburbLandmarkVB, districtMats.suburbsE);

  for (let gx = -36; gx <= 35; gx++) {
    for (let gz = -36; gz <= 35; gz++) {
      if (isCityParkCell(gx, gz)) continue;
      // Skip neighborhood landmark blocks
      if ((gx === 21 && gz === -1) || (gx === 22 && gz === 2) || (gx === -22 && gz === 2)) continue;
      if ((gx === 0 && gz === -22) || (gx === -1 && gz === 21)) continue;

      const cx = gx * 120 + 60;
      const cz = gz * 120 + 60;
      if (Math.abs(cx - HIGHWAY_X) < 88 || Math.abs(cx - METRO_RIVER_X) < 95) continue;

      const rBlock = Math.hypot(cx, cz);
      if (rBlock < 2000 || rBlock > 4480) continue;

      // Leave occasional organic greenbelt blocks in outer suburbs (> 3.6 km)
      if (rBlock > 3600 && ((gx * 7 + gz * 13) & 3) === 0) continue;

      // 6 Suburban houses per 120x120 block (North row facing North street, South row facing South street)
      const lotXs = [-27, 0, 27];
      for (const lx of lotXs) {
        for (const row of [-1, 1] as const) {
          if (suburbHouses.length >= 420) break;
          // Slight natural variation (skip ~12% lots for double yards)
          if (rand() < 0.12) continue;
          const hx = cx + lx + (rand() - 0.5) * 3.0;
          const hz = cz + row * 24 + (rand() - 0.5) * 2.5;
          const rGZ = Math.hypot(hx, hz);
          const yaw = row < 0 ? Math.PI : 0;
          const archetype = (Math.floor(rand() * 3) as 0 | 1 | 2);
          const scaleX = 0.88 + rand() * 0.28;
          const scaleY = 0.90 + rand() * 0.24;
          const scaleZ = 0.88 + rand() * 0.26;
          suburbHouses.push({
            x: hx,
            z: hz,
            yaw,
            archetype,
            scaleX,
            scaleY,
            scaleZ,
            rGZ,
            tFail: getShockArrivalTime(rGZ, activeYieldKt),
            peakPsi: getPeakOverpressurePsi(rGZ, activeYieldKt),
            outX: hx / Math.max(1, rGZ),
            outZ: hz / Math.max(1, rGZ),
            seed: rand(),
            wallSlot: -1,
            roofSlot: -1,
            ruinSlot: -1,
            winSlot: -1,
          });
        }
      }
    }
  }

  // Group suburban houses into instanced archetype batches (using suburbsE shader for all suburban lighting + per-quadrant update? Wait: assign each house to one shared suburb InstancedMesh per archetype using averaged or dominant suburbs burn? Better: group per archetype across suburbs — only 12 draw calls total for 380+ houses!)
  const archBuckets: Array<{
    arch: 0 | 1 | 2;
    houses: SuburbHouse[];
    wallMesh: THREE.InstancedMesh;
    roofMesh: THREE.InstancedMesh;
    ruinMesh: THREE.InstancedMesh;
    winMesh: THREE.InstancedMesh;
  }> = [];

  const _hDummy = new THREE.Object3D();
  const _hCol = new THREE.Color();

  for (const arch of [0, 1, 2] as const) {
    const list = suburbHouses.filter((h) => h.archetype === arch);
    if (list.length === 0) continue;

    const geos = buildHouseArchetypeGeos(arch);
    disposableGeos.push(geos.walls, geos.roof, geos.ruin, geos.win);

    const wallMesh = new THREE.InstancedMesh(geos.walls, districtInstMats.suburbsE, list.length);
    const roofMesh = new THREE.InstancedMesh(geos.roof, districtInstMats.suburbsE, list.length);
    const ruinMesh = new THREE.InstancedMesh(geos.ruin, districtInstMats.suburbsE, list.length);
    const winGeo = geos.win.clone();
    disposableGeos.push(winGeo);
    const winMetaAttr = new THREE.InstancedBufferAttribute(new Float32Array(list.length * 4), 4);
    winGeo.setAttribute('aMeta', winMetaAttr);
    const winMesh = new THREE.InstancedMesh(winGeo, windowMat, list.length);

    wallMesh.frustumCulled = false;
    roofMesh.frustumCulled = false;
    ruinMesh.frustumCulled = false;
    winMesh.frustumCulled = false;

    for (let i = 0; i < list.length; i++) {
      const h = list[i];
      h.wallSlot = i;
      h.roofSlot = i;
      h.ruinSlot = i;
      h.winSlot = i;

      _hDummy.position.set(h.x, 0, h.z);
      _hDummy.rotation.set(0, h.yaw, 0);
      _hDummy.scale.set(h.scaleX, h.scaleY, h.scaleZ);
      _hDummy.updateMatrix();

      wallMesh.setMatrixAt(i, _hDummy.matrix);
      roofMesh.setMatrixAt(i, _hDummy.matrix);
      winMesh.setMatrixAt(i, _hDummy.matrix);

      // Hide ruin initially below ground
      _hDummy.scale.set(0.001, 0.001, 0.001);
      _hDummy.updateMatrix();
      ruinMesh.setMatrixAt(i, _hDummy.matrix);

      _hCol.setHex(PAL_SIDING[Math.floor(rand() * PAL_SIDING.length)]);
      wallMesh.setColorAt(i, _hCol);
      _hCol.setHex(PAL_ROOF_SHINGLE[Math.floor(rand() * PAL_ROOF_SHINGLE.length)]);
      roofMesh.setColorAt(i, _hCol);

      winMetaAttr.setXYZW(i, h.rGZ, 2.0, h.seed, 0);
    }
    wallMesh.instanceMatrix.needsUpdate = true;
    roofMesh.instanceMatrix.needsUpdate = true;
    ruinMesh.instanceMatrix.needsUpdate = true;
    winMesh.instanceMatrix.needsUpdate = true;
    if (wallMesh.instanceColor) wallMesh.instanceColor.needsUpdate = true;
    if (roofMesh.instanceColor) roofMesh.instanceColor.needsUpdate = true;

    group.add(wallMesh, roofMesh, ruinMesh, winMesh);
    archBuckets.push({ arch, houses: list, wallMesh, roofMesh, ruinMesh, winMesh });
  }

  // ============================================================================
  // 8. CITY VEHICLES, STREETLAMPS & FINAL GLOWING WINDOW BATCH
  // ============================================================================
  const vehicles: CityVehicle[] = [];
  const vehVB = new VoxelBuilder(9712);
  vehVB.addCentered(0, 0.42, 0, 2.0, 0.72, 4.4, 0xffffff, 0.03);
  vehVB.addCentered(0, 1.14, -0.15, 1.75, 0.68, 2.2, 0xd8dee4, 0.03);
  vehVB.addCentered(-0.92, 0, 1.3, 0.35, 0.72, 0.72, 0x202226, 0.02);
  vehVB.addCentered(0.92, 0, 1.3, 0.35, 0.72, 0.72, 0x202226, 0.02);
  vehVB.addCentered(-0.92, 0, -1.3, 0.35, 0.72, 0.72, 0x202226, 0.02);
  vehVB.addCentered(0.92, 0, -1.3, 0.35, 0.72, 0.72, 0x202226, 0.02);
  const vehGeo = vehVB.build();
  disposableGeos.push(vehGeo);

  const PAL_CAR = [0x3c5266, 0x7c3e38, 0x4b5c49, 0x9c8b68, 0x2e3238, 0xb8bdc4, 0x5c4738];
  const maxCars = 180;
  const vehMesh = new THREE.InstancedMesh(vehGeo, districtInstMats.midtown, maxCars);
  vehMesh.frustumCulled = false;

  for (let i = 0; i < maxCars; i++) {
    const onSuburb = i >= 100;
    let vx: number;
    let vz: number;
    let yaw: number;
    if (onSuburb) {
      const h = suburbHouses[Math.floor(rand() * Math.max(1, suburbHouses.length))];
      if (!h) continue;
      vx = h.x + (rand() > 0.5 ? 5.5 : -5.5);
      vz = h.z + (h.yaw === 0 ? 11.5 : -11.5);
      yaw = (rand() > 0.5 ? 0.5 : -0.5) * Math.PI;
    } else {
      const k = (Math.floor(rand() * 14) - 7) * 120;
      const axisZ = rand() > 0.5;
      if (axisZ) {
        vx = k + (rand() > 0.5 ? 3.5 : -3.5);
        vz = (rand() - 0.5) * 1900;
        yaw = 0;
      } else {
        vx = (rand() - 0.5) * 1900;
        vz = k + (rand() > 0.5 ? 3.5 : -3.5);
        yaw = Math.PI * 0.5;
      }
      if (Math.hypot(vx, vz) < 135 || Math.abs(vx - METRO_RIVER_X) < 55) {
        vx += 240;
      }
    }
    const rGZ = Math.hypot(vx, vz);
    const isBus = !onSuburb && i % 9 === 0;
    const sx = isBus ? 1.25 : 1.0;
    const sy = isBus ? 1.55 : 1.0;
    const sz = isBus ? 2.1 : 1.0;
    const slot = vehicles.length;
    vehicles.push({
      x: vx,
      y: 0,
      z: vz,
      yaw,
      sx,
      sy,
      sz,
      rGZ,
      tFail: getShockArrivalTime(rGZ, activeYieldKt),
      peakPsi: getPeakOverpressurePsi(rGZ, activeYieldKt),
      outX: vx / Math.max(1, rGZ),
      outZ: vz / Math.max(1, rGZ),
      seed: rand(),
      slot,
    });
    _hDummy.position.set(vx, 0, vz);
    _hDummy.rotation.set(0, yaw, 0);
    _hDummy.scale.set(sx, sy, sz);
    _hDummy.updateMatrix();
    vehMesh.setMatrixAt(slot, _hDummy.matrix);
    _hCol.setHex(isBus ? 0xc29338 : PAL_CAR[Math.floor(rand() * PAL_CAR.length)]);
    vehMesh.setColorAt(slot, _hCol);
  }
  vehMesh.count = vehicles.length;
  vehMesh.instanceMatrix.needsUpdate = true;
  if (vehMesh.instanceColor) vehMesh.instanceColor.needsUpdate = true;
  group.add(vehMesh);

  // Boulevard streetlamp poles along major intersections (instanced)
  const poleVB = new VoxelBuilder(9799);
  poleVB.addCentered(0, 0, 0, 0.36, 6.6, 0.36, 0x3b4047, 0.02, true);
  poleVB.addCentered(0.9, 6.4, 0, 1.8, 0.25, 0.28, 0x454a52, 0.02);
  const poleGeo = poleVB.build();
  disposableGeos.push(poleGeo);
  const poleCoords: Array<[number, number, number]> = [];
  for (let kx = -18; kx <= 18; kx += 3) {
    for (let kz = -18; kz <= 18; kz += 3) {
      const px = kx * 120 + 13.5;
      const pz = kz * 120 + 13.5;
      if (Math.hypot(px, pz) < 135 || Math.abs(px - METRO_RIVER_X) < 55) continue;
      if (Math.abs(px - HIGHWAY_X) < 60) continue;
      poleCoords.push([px, pz, Math.PI * (kx % 2 === 0 ? 0.5 : 1.0)]);
      pushGlowingWindow(px, 6.15, pz, 0.72, 0.35, 0.72, 0, 3.8, 2);
    }
  }
  const poleMesh = new THREE.InstancedMesh(poleGeo, districtInstMats.downtown, poleCoords.length);
  for (let i = 0; i < poleCoords.length; i++) {
    const [px, pz, pyaw] = poleCoords[i];
    _hDummy.position.set(px, 0, pz);
    _hDummy.rotation.set(0, pyaw, 0);
    _hDummy.scale.set(1, 1, 1);
    _hDummy.updateMatrix();
    poleMesh.setMatrixAt(i, _hDummy.matrix);
  }
  poleMesh.instanceMatrix.needsUpdate = true;
  group.add(poleMesh);

  // Build unified glowing office & boulevard lamp InstancedMesh
  if (winMatrices.length > 0) {
    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    disposableGeos.push(unitBox);
    const instWinGeo = new THREE.InstancedBufferGeometry();
    instWinGeo.index = unitBox.index;
    instWinGeo.attributes.position = unitBox.attributes.position;
    instWinGeo.attributes.normal = unitBox.attributes.normal;
    instWinGeo.setAttribute(
      'aMeta',
      new THREE.InstancedBufferAttribute(new Float32Array(winMetas), 4)
    );
    disposableGeos.push(instWinGeo);

    const winInstMesh = new THREE.InstancedMesh(instWinGeo, windowMat, winMatrices.length);
    for (let i = 0; i < winMatrices.length; i++) {
      winInstMesh.setMatrixAt(i, winMatrices[i]);
    }
    winInstMesh.instanceMatrix.needsUpdate = true;
    winInstMesh.frustumCulled = false;
    group.add(winInstMesh);
  }

  // ============================================================================
  // 9. URBAN & SUBURBAN BLAST DEBRIS CLOUD (1,600 flying masonry/steel/timber chunks)
  // ============================================================================
  const debrisCount = 1600;
  const debrisChunks: CityDebrisChunk[] = [];
  const debrisBox = new THREE.BoxGeometry(1, 1, 1);
  disposableGeos.push(debrisBox);
  const debrisMesh = new THREE.InstancedMesh(debrisBox, districtInstMats.downtown, debrisCount);
  debrisMesh.frustumCulled = false;

  const DEBRIS_PAL = [0x9e9585, 0x625a55, 0x8b5848, 0x4b535e, 0xd4cbb8, 0x3a322d, 0x89a0b4];
  for (let i = 0; i < debrisCount; i++) {
    const isSuburb = i >= 1050;
    let ox = 0;
    let oz = 0;
    let oy = 1.0;
    if (!isSuburb) {
      const ang = rand() * Math.PI * 2;
      const rad = 160 + rand() * 1400;
      ox = Math.cos(ang) * rad;
      oz = Math.sin(ang) * rad;
      oy = 3 + rand() * (rad < 700 ? 48 : 16);
    } else if (suburbHouses.length > 0) {
      const sh = suburbHouses[Math.floor(rand() * suburbHouses.length)];
      ox = sh.x + (rand() - 0.5) * 8;
      oz = sh.z + (rand() - 0.5) * 8;
      oy = 1.5 + rand() * 5.0;
    }
    const rGZ = Math.max(40, Math.hypot(ox, oz));
    const nx = ox / rGZ;
    const nz = oz / rGZ;
    const spread = (rand() - 0.5) * 0.55;
    const dirX = nx * Math.cos(spread) - nz * Math.sin(spread);
    const dirZ = nx * Math.sin(spread) + nz * Math.cos(spread);
    const spd = 28 + rand() * 56;
    debrisChunks.push({
      origin: new THREE.Vector3(ox, oy, oz),
      vel: new THREE.Vector3(dirX * spd, 8 + rand() * 24, dirZ * spd),
      rotAxis: new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize(),
      rotSpeed: (rand() - 0.5) * 9.0,
      scale: new THREE.Vector3(0.7 + rand() * 1.9, 0.4 + rand() * 1.1, 0.7 + rand() * 1.7),
      color: new THREE.Color(DEBRIS_PAL[Math.floor(rand() * DEBRIS_PAL.length)]),
      offsetS: rand() * 0.35,
      spawnTime: getShockArrivalTime(rGZ, activeYieldKt),
      rGZ,
      minPsi: isSuburb ? 2.6 : 4.2,
    });
    debrisMesh.setColorAt(i, debrisChunks[i].color);
  }
  if (debrisMesh.instanceColor) debrisMesh.instanceColor.needsUpdate = true;
  group.add(debrisMesh);

  // Reusable scratch objects (zero per-frame GC!)
  const _rotQuat = new THREE.Quaternion();
  const _matDummy = new THREE.Object3D();
  let lastHouseStateHash = -999;

  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    windowUniforms.uYieldScale.value = Math.cbrt(Math.max(0.001, yieldKt) / YIELD_KT);
    for (let i = 0; i < breakPieces.length; i++) {
      const p = breakPieces[i];
      p.tFail = getShockArrivalTime(p.rGZ, yieldKt);
    }
    for (let i = 0; i < suburbHouses.length; i++) {
      const h = suburbHouses[i];
      h.tFail = getShockArrivalTime(h.rGZ, yieldKt);
      h.peakPsi = getPeakOverpressurePsi(h.rGZ, yieldKt);
    }
    for (let i = 0; i < vehicles.length; i++) {
      const v = vehicles[i];
      v.tFail = getShockArrivalTime(v.rGZ, yieldKt);
      v.peakPsi = getPeakOverpressurePsi(v.rGZ, yieldKt);
    }
    for (let i = 0; i < debrisChunks.length; i++) {
      const d = debrisChunks[i];
      d.spawnTime = getShockArrivalTime(d.rGZ, yieldKt);
    }
    lastHouseStateHash = -999;
  };

  const applyDistrictFire = (key: DistrictKey, summary?: RegionBurnSummary) => {
    const u = districtMats[key].uniforms;
    u.uFireHeat.value = summary?.fireHeat ?? 0;
    u.uFirestormHeat.value = summary?.firestormHeat ?? 0;
    u.uBurnChar.value = summary?.burnChar ?? 0;
    u.uSmolderGlow.value = summary?.smolderGlow ?? 0;
  };

  const update = (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fires?: CityFireSummaries
  ) => {
    sharedUniforms.uWallTime.value = wallTime;
    sharedUniforms.uThermalDose.value = blast.thermalDose;
    sharedUniforms.uAblateRadius.value = blast.detonated ? blast.earlyFireballRadius : 0;
    sharedUniforms.uScorchRadius.value = blast.scorchRadius;
    sharedUniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    sharedUniforms.uFireballColor.value.setRGB(
      blast.flashRGB[0],
      blast.flashRGB[1],
      blast.flashRGB[2]
    );
    sharedUniforms.uFlashIntensity.value = blast.flashIntensity;
    sharedUniforms.uVioletGlow.value = blast.violetGlow;
    sharedUniforms.uDawnProgress.value = dawnProgress;
    sharedUniforms.uFogHorizonWest.value.copy(fogWest);
    sharedUniforms.uFogHorizonEast.value.copy(fogEast);

    windowUniforms.uShockRadius.value = blast.shockRadius;

    applyDistrictFire('downtown', fires?.downtown);
    applyDistrictFire('midtown', fires?.midtown);
    applyDistrictFire('industrial', fires?.industrial);
    applyDistrictFire('suburbsE', fires?.suburbsE);
    applyDistrictFire('suburbsW', fires?.suburbsW);
    applyDistrictFire('suburbsN', fires?.suburbsN);
    applyDistrictFire('suburbsS', fires?.suburbsS);

    const t = blast.t;
    const earlyR = blast.detonated ? blast.earlyFireballRadius : 0;

    // 1. Hero Skyscraper Cladding / Spires / Bridges / Tanks
    for (let i = 0; i < breakPieces.length; i++) {
      const p = breakPieces[i];
      const peakPsi = getPeakOverpressurePsi(p.rGZ, activeYieldKt);
      if (earlyR > p.rGZ + 12) {
        p.obj.visible = false;
        continue;
      }
      if (!blast.detonated || t < p.tFail || peakPsi < p.minPsi) {
        p.obj.visible = true;
        p.obj.position.copy(p.base);
        p.obj.quaternion.copy(p.baseQuat);
        p.obj.scale.set(1, 1, 1);
        continue;
      }

      const dt = t - p.tFail;
      const strength = clamp((peakPsi - p.minPsi) / Math.max(2.0, p.minPsi * 0.9) + 0.45, 0.35, 1.35);

      if (p.mode === 'bridge_drop') {
        const drop = Math.min(8.2, 0.5 * 9.81 * dt * dt * 0.85);
        p.obj.visible = true;
        p.obj.position.set(p.base.x + p.outX * Math.min(6, dt * 1.4), p.base.y - drop, p.base.z);
        _rotQuat.setFromAxisAngle(p.axis, clamp(dt * 0.25, 0, 0.32));
        p.obj.quaternion.copy(p.baseQuat).multiply(_rotQuat);
        continue;
      }

      if (p.mode === 'wall_collapse') {
        const fall = smoothstep(0.0, 2.2, dt);
        const yDrop = p.base.y * fall * 0.65;
        p.obj.visible = true;
        p.obj.position.set(
          p.base.x + p.outX * fall * p.dist * 0.35,
          Math.max(0, p.base.y - yDrop),
          p.base.z + p.outZ * fall * p.dist * 0.35
        );
        _rotQuat.setFromAxisAngle(p.axis, fall * 0.38);
        p.obj.quaternion.copy(p.baseQuat).multiply(_rotQuat);
        p.obj.scale.set(1.0 + fall * 0.08, Math.max(0.22, 1.0 - fall * 0.68), 1.0 + fall * 0.08);
        continue;
      }

      if (p.mode === 'topple') {
        const fallAngle = clamp(dt * p.spin * 1.65 * strength, 0, Math.PI * 0.52);
        const slide = Math.min(p.dist * 0.45, dt * 7.5 * strength) * smoothstep(0.3, 1.4, dt);
        p.obj.visible = true;
        p.obj.position.set(
          p.base.x + p.outX * slide,
          Math.max(0.2, p.base.y - smoothstep(0.2, 2.0, dt) * Math.min(p.base.y * 0.85, 18.0)),
          p.base.z + p.outZ * slide
        );
        _rotQuat.setFromAxisAngle(p.axis, fallAngle);
        p.obj.quaternion.copy(p.baseQuat).multiply(_rotQuat);
        continue;
      }

      // lift mode
      const u = clamp(dt / 2.8, 0, 1);
      const easeOut = 1 - Math.pow(1 - u, 2.2);
      const vy = p.lift * u * (1 - 0.65 * u) * strength;
      const yPos = Math.max(0.3, p.base.y + vy - Math.max(0, dt - 1.4) * 5.0);
      p.obj.visible = true;
      p.obj.position.set(
        p.base.x + p.outX * p.dist * easeOut * strength,
        yPos,
        p.base.z + p.outZ * p.dist * easeOut * strength
      );
      _rotQuat.setFromAxisAngle(p.axis, dt * p.spin);
      p.obj.quaternion.copy(p.baseQuat).multiply(_rotQuat);
    }

    // 2. Suburban Houses (3 batched InstancedMesh archetypes)
    const stateHash = blast.detonated ? Math.round(t * 20) + Math.round(activeYieldKt * 10) : -1;
    if (stateHash !== lastHouseStateHash) {
      lastHouseStateHash = stateHash;
      for (let b = 0; b < archBuckets.length; b++) {
        const bucket = archBuckets[b];
        let dirty = false;
        for (let i = 0; i < bucket.houses.length; i++) {
          const h = bucket.houses[i];
          const vaporized = earlyR > h.rGZ + 8;
          if (!blast.detonated || t < h.tFail) {
            _hDummy.position.set(h.x, 0, h.z);
            _hDummy.rotation.set(0, h.yaw, 0);
            _hDummy.scale.set(h.scaleX, h.scaleY, h.scaleZ);
            _hDummy.updateMatrix();
            bucket.wallMesh.setMatrixAt(h.wallSlot, _hDummy.matrix);
            bucket.roofMesh.setMatrixAt(h.roofSlot, _hDummy.matrix);
            bucket.winMesh.setMatrixAt(h.winSlot, _hDummy.matrix);

            _hDummy.scale.set(0.001, 0.001, 0.001);
            _hDummy.updateMatrix();
            bucket.ruinMesh.setMatrixAt(h.ruinSlot, _hDummy.matrix);
            dirty = true;
            continue;
          }

          if (vaporized) {
            _hDummy.scale.set(0.001, 0.001, 0.001);
            _hDummy.updateMatrix();
            bucket.wallMesh.setMatrixAt(h.wallSlot, _hDummy.matrix);
            bucket.roofMesh.setMatrixAt(h.roofSlot, _hDummy.matrix);
            bucket.winMesh.setMatrixAt(h.winSlot, _hDummy.matrix);
            bucket.ruinMesh.setMatrixAt(h.ruinSlot, _hDummy.matrix);
            dirty = true;
            continue;
          }

          const dt = t - h.tFail;
          // Roof lift >= 2.7 psi
          if (h.peakPsi >= 2.7) {
            const u = clamp(dt / 2.2, 0, 1);
            const ease = 1 - Math.pow(1 - u, 2.0);
            const liftY = Math.max(-2.5, (7.5 + h.seed * 6.5) * u * (1 - 0.78 * u));
            _hDummy.position.set(
              h.x + h.outX * ease * (14 + h.seed * 12),
              liftY,
              h.z + h.outZ * ease * (14 + h.seed * 12)
            );
            _hDummy.rotation.set(ease * 0.45 * (h.seed - 0.5), h.yaw + ease * 0.65, ease * 0.35);
            _hDummy.scale.set(h.scaleX, h.scaleY, h.scaleZ);
            _hDummy.updateMatrix();
            bucket.roofMesh.setMatrixAt(h.roofSlot, _hDummy.matrix);
          }

          // Wall collapse to charred ruin stub >= 5.0 psi
          if (h.peakPsi >= 5.0) {
            const collapse = smoothstep(0.0, 1.4, dt);
            if (collapse >= 0.99) {
              _hDummy.scale.set(0.001, 0.001, 0.001);
              _hDummy.updateMatrix();
              bucket.wallMesh.setMatrixAt(h.wallSlot, _hDummy.matrix);
              bucket.winMesh.setMatrixAt(h.winSlot, _hDummy.matrix);

              _hDummy.position.set(h.x, 0, h.z);
              _hDummy.rotation.set(0, h.yaw, 0);
              _hDummy.scale.set(h.scaleX, h.scaleY, h.scaleZ);
              _hDummy.updateMatrix();
              bucket.ruinMesh.setMatrixAt(h.ruinSlot, _hDummy.matrix);
            } else {
              _hDummy.position.set(h.x + h.outX * collapse * 2.2, 0, h.z + h.outZ * collapse * 2.2);
              _hDummy.rotation.set(0, h.yaw, 0);
              _hDummy.scale.set(h.scaleX, h.scaleY * (1.0 - collapse * 0.75), h.scaleZ);
              _hDummy.updateMatrix();
              bucket.wallMesh.setMatrixAt(h.wallSlot, _hDummy.matrix);
              bucket.winMesh.setMatrixAt(h.winSlot, _hDummy.matrix);
            }
          } else {
            _hDummy.position.set(h.x, 0, h.z);
            _hDummy.rotation.set(0, h.yaw, 0);
            _hDummy.scale.set(h.scaleX, h.scaleY, h.scaleZ);
            _hDummy.updateMatrix();
            bucket.wallMesh.setMatrixAt(h.wallSlot, _hDummy.matrix);
            bucket.winMesh.setMatrixAt(h.winSlot, _hDummy.matrix);
          }
          dirty = true;
        }
        if (dirty) {
          bucket.wallMesh.instanceMatrix.needsUpdate = true;
          bucket.roofMesh.instanceMatrix.needsUpdate = true;
          bucket.ruinMesh.instanceMatrix.needsUpdate = true;
          bucket.winMesh.instanceMatrix.needsUpdate = true;
        }
      }

      // 3. City & Suburban Vehicles skidding / tumbling
      for (let i = 0; i < vehicles.length; i++) {
        const v = vehicles[i];
        if (earlyR > v.rGZ + 6) {
          _hDummy.scale.set(0.001, 0.001, 0.001);
          _hDummy.updateMatrix();
          vehMesh.setMatrixAt(v.slot, _hDummy.matrix);
          continue;
        }
        if (!blast.detonated || t < v.tFail || v.peakPsi < 1.8) {
          _hDummy.position.set(v.x, v.y, v.z);
          _hDummy.rotation.set(0, v.yaw, 0);
          _hDummy.scale.set(v.sx, v.sy, v.sz);
          _hDummy.updateMatrix();
          vehMesh.setMatrixAt(v.slot, _hDummy.matrix);
          continue;
        }
        const dt = t - v.tFail;
        const u = clamp(dt / 2.2, 0, 1);
        const ease = 1 - Math.pow(1 - u, 2.0);
        const str = clamp((v.peakPsi - 1.8) / 5.5, 0.2, 1.4);
        const slide = ease * (6 + v.seed * 16) * str;
        const hop = v.peakPsi > 4.2 ? Math.max(0, (3.2 * str) * u * (1 - u) * 4) : 0;
        _hDummy.position.set(v.x + v.outX * slide, v.y + hop, v.z + v.outZ * slide);
        _hDummy.rotation.set(
          v.peakPsi > 4.5 ? ease * 1.4 * (v.seed - 0.5) : 0,
          v.yaw + ease * (v.seed - 0.5) * 2.2,
          v.peakPsi > 3.5 ? ease * 1.2 * str : 0
        );
        _hDummy.scale.set(v.sx, v.sy, v.sz);
        _hDummy.updateMatrix();
        vehMesh.setMatrixAt(v.slot, _hDummy.matrix);
      }
      vehMesh.instanceMatrix.needsUpdate = true;
    }

    // 4. Flying Urban / Suburban Blast Debris Cloud
    let visibleDebris = 0;
    for (let i = 0; i < debrisChunks.length; i++) {
      const d = debrisChunks[i];
      if (!blast.detonated || t < d.spawnTime + d.offsetS) continue;
      if (earlyR > d.rGZ + 10) continue;
      const peakPsi = getPeakOverpressurePsi(d.rGZ, activeYieldKt);
      if (peakPsi < d.minPsi) continue;
      const dt = t - (d.spawnTime + d.offsetS);
      if (dt > 9.5) continue;

      const x = d.origin.x + d.vel.x * dt;
      const y = d.origin.y + d.vel.y * dt - 0.5 * 9.81 * dt * dt;
      const z = d.origin.z + d.vel.z * dt;
      if (y < 0.25 && dt > 0.35) continue;

      _matDummy.position.set(x, Math.max(0.25, y), z);
      _matDummy.quaternion.setFromAxisAngle(d.rotAxis, d.rotSpeed * dt);
      _matDummy.scale.copy(d.scale);
      _matDummy.updateMatrix();
      debrisMesh.setMatrixAt(visibleDebris, _matDummy.matrix);
      debrisMesh.setColorAt(visibleDebris, d.color);
      visibleDebris++;
    }
    debrisMesh.count = visibleDebris;
    if (visibleDebris > 0) {
      debrisMesh.instanceMatrix.needsUpdate = true;
      if (debrisMesh.instanceColor) debrisMesh.instanceColor.needsUpdate = true;
    }
  };

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
  };

  return { group, update, setYield, dispose };
}
