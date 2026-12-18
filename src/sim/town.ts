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
  lerp,
  mulberry32,
  smoothstep,
} from './physics';
import { getTerrainHeight } from './terrain';
import { VoxelBuilder } from './voxelBuilder';
import { RegionBurnSummary } from './fire';

/**
 * ENGLE JUNCTION — a small 1945 New Mexico township at 2,503 m northeast of Ground Zero.
 * Everything is built axis-aligned in local space, then the whole town group is yaw-rotated
 * so local +X aims straight down Main Street toward the Shot Tower.
 */

const TOWN_VERT = /* glsl */ `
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

const TOWN_FRAG = /* glsl */ `
  uniform float uTime;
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

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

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

    // Procedural masonry, clapboard siding & roof shingle texture detail
    float texFade = 1.0 - smoothstep(160.0, 2400.0, vDist);
    if (texFade > 0.02) {
      float isRoof = step(0.65, abs(N.y));
      if (isRoof < 0.5) {
        float wallU = abs(N.x) > 0.55 ? vWorldPos.z : vWorldPos.x;
        float wallV = vWorldPos.y;
        float isBrick = step(vColor.b * 1.18, vColor.r) * step(0.36, vColor.r);
        if (isBrick > 0.5) {
          float row = floor(wallV * 3.1);
          float col = floor(wallU * 1.55 + mod(row, 2.0) * 0.5);
          float mY = 1.0 - smoothstep(0.0, 0.12, abs(fract(wallV * 3.1) - 0.5));
          float mX = 1.0 - smoothstep(0.0, 0.08, abs(fract(wallU * 1.55 + mod(row, 2.0) * 0.5) - 0.5));
          float bVar = (hash21(vec2(col, row)) - 0.5) * 0.16;
          albedo *= (1.0 + bVar * texFade);
          albedo = mix(albedo, albedo * 0.52 + vec3(0.18, 0.16, 0.14), clamp(mX + mY, 0.0, 1.0) * 0.45 * texFade);
        } else {
          float clap = fract(wallV * 2.8);
          float bevel = smoothstep(0.0, 0.18, clap) * (1.0 - smoothstep(0.84, 1.0, clap) * 0.35);
          float grain = (hash21(floor(vec2(wallU * 1.2, wallV * 2.8))) - 0.5) * 0.08;
          albedo *= mix(1.0, (0.86 + 0.20 * bevel + grain), texFade * 0.72);
        }
        albedo *= 1.0 - (1.0 - smoothstep(0.0, 1.4, wallV)) * 0.18 * texFade;
      } else {
        float rGrain = (hash21(floor(vWorldPos.xz * 2.2)) - 0.5) * 0.14;
        float shingleLine = 1.0 - smoothstep(0.0, 0.16, abs(fract(vWorldPos.z * 1.9 + vWorldPos.x * 0.25) - 0.5));
        albedo *= (1.0 + (rGrain - shingleLine * 0.16) * texFade);
      }
    }

    // Thermal pulse scorch on surfaces facing Ground Zero scaled by yield scorch radius
    float rGZ = length(vWorldPos.xz);
    vec3 toGZ = rGZ > 0.1 ? normalize(vec3(-vWorldPos.x, 0.0, -vWorldPos.z)) : vec3(1.0, 0.0, 0.0);
    float facing = clamp(dot(N, toGZ) * 0.5 + 0.5, 0.0, 1.0);
    float scorch = (1.0 - smoothstep(uScorchRadius * 0.45, max(uScorchRadius * 1.15, 2400.0), rGZ)) * uThermalDose * 0.56 * facing;
    albedo = mix(albedo, albedo * vec3(0.26, 0.21, 0.18), scorch);

    // Uneven structural fire soot & charring across burning village buildings
    vec3 voxCell = floor(vWorldPos * 1.15);
    float charNoise = hash13(voxCell);
    float charPatch = clamp(uBurnChar * (0.58 + 0.55 * charNoise), 0.0, 0.92);
    albedo = mix(albedo, albedo * vec3(0.11, 0.09, 0.08), charPatch);

    // Pre-dawn hemisphere + eastern dawn sun
    vec3 skyAmb = mix(vec3(0.14, 0.20, 0.34), vec3(0.22, 0.29, 0.43), uDawnProgress);
    vec3 lighting = mix(vec3(0.09, 0.075, 0.065), skyAmb, N.y * 0.5 + 0.5) * 1.45;
    vec3 dawnDir = normalize(vec3(0.92, 0.28, -0.28));
    lighting += vec3(1.0, 0.60, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.34, 0.62, uDawnProgress);

    // Flickering village firelight & firestorm radiance bouncing off walls and streets
    float fireTot = clamp(uFireHeat + uFirestormHeat * 0.75, 0.0, 1.5);
    if (fireTot > 0.01) {
      float flicker = 0.76 + 0.24 * sin(uWallTime * 9.5 + vWorldPos.x * 0.18 + vWorldPos.z * 0.22)
        * cos(uWallTime * 5.7 + charNoise * 6.28);
      float wallBounce = mix(0.45, 1.0, clamp(1.0 - abs(N.y) * 0.55, 0.25, 1.0));
      lighting += vec3(1.0, 0.42, 0.09) * fireTot * flicker * wallBounce * 1.35;
    }

    // Radial nuclear flash illumination across the town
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

    // Long-burning cherry-red/orange smoldering coal pockets & ruined wall sills
    vec3 emberGlow = vec3(0.0);
    if (uSmolderGlow > 0.01) {
      float coalMask = smoothstep(0.52, 0.92, charNoise) * smoothstep(-0.2, 1.4, vWorldPos.y);
      float pulse = 0.68 + 0.32 * sin(uWallTime * 2.6 + charNoise * 14.0);
      emberGlow = vec3(1.0, 0.26, 0.03) * coalMask * uSmolderGlow * pulse * 1.35;
    }

    vec3 col = albedo * lighting + emberGlow + vec3(1.0, 0.88, 0.68) * ablateGlow;

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

type BreakMode = 'lift' | 'topple' | 'skid' | 'vanish' | 'sway' | 'wall_collapse';

interface BreakPiece {
  obj: THREE.Object3D;
  base: THREE.Vector3;
  baseQuat: THREE.Quaternion;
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

interface TownDebris {
  origin: THREE.Vector3;
  vel: THREE.Vector3;
  rotAxis: THREE.Vector3;
  rotSpeed: number;
  scale: THREE.Vector3;
  color: THREE.Color;
  offsetS: number;
  spawnTime: number;
  groundY: number;
}

export interface TownSystem {
  group: THREE.Group;
  update: (blast: BlastState, wallTime: number, dawnProgress: number, burn?: RegionBurnSummary) => void;
  setYield: (yieldKt: number) => void;
  dispose: () => void;
}

export function createTownSystem(mapId: MapId = 'desert', initialYieldKt = YIELD_KT): TownSystem {
  const group = new THREE.Group();
  group.name = 'EngleJunctionTown';

  if (mapId === 'city') {
    return {
      group,
      update: () => {},
      setYield: () => {},
      dispose: () => {},
    };
  }

  const townX = SITES.town.x;
  const townZ = SITES.town.z;
  const groundY = getTerrainHeight(townX, townZ, mapId) + 0.14;
  let activeYieldKt = initialYieldKt;
  let arrivalS = getShockArrivalTime(SITES.town.distanceM, activeYieldKt);
  let peakPsi = getPeakOverpressurePsi(SITES.town.distanceM, activeYieldKt);

  // Whole town is yaw-rotated so local +X aims down Main Street at the Shot Tower
  const townRoot = new THREE.Group();
  townRoot.position.set(townX, groundY, townZ);
  townRoot.rotation.y = -Math.PI * 0.75;
  group.add(townRoot);

  const uniforms = {
    uTime: { value: -3.0 },
    uWallTime: { value: 0 },
    uThermalDose: { value: 0 },
    uAblateRadius: { value: 0 },
    uScorchRadius: { value: 740 },
    uFireHeat: { value: 0 },
    uFirestormHeat: { value: 0 },
    uBurnChar: { value: 0 },
    uSmolderGlow: { value: 0 },
    uBurstOrigin: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFireballPos: { value: new THREE.Vector3(0, 120, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
    uDawnProgress: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
  };
  const townMat = new THREE.ShaderMaterial({
    vertexShader: TOWN_VERT,
    fragmentShader: TOWN_FRAG,
    uniforms,
  });

  const lampMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0xffc078).multiplyScalar(1.55),
    toneMapped: false,
  });

  const rand = mulberry32(25031945);
  let seed = 1201;
  const pieces: BreakPiece[] = [];

  const addPiece = (
    obj: THREE.Object3D,
    tFail: number,
    mode: BreakMode,
    outX: number,
    outZ: number,
    dist: number,
    lift: number,
    spin: number,
    minPsi = 0.55
  ) => {
    obj.updateMatrix();
    pieces.push({
      obj,
      base: obj.position.clone(),
      baseQuat: obj.quaternion.clone(),
      tFail,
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

  // outward blast direction in local town space (local +X points toward GZ!)
  const outward = () => ({
    x: -1 + (rand() - 0.5) * 0.42,
    z: (rand() - 0.5) * 0.55,
  });

  // =========================================================================
  // BUILDING HELPERS (all axis-aligned in local town space)
  // =========================================================================
  const clapboard = [0xb59c7c, 0xa38a6c, 0xc0a789, 0x967e61];
  const brick = [0x8e4c3a, 0x7c4030, 0x9c5744, 0x6f392c];
  const tarRoof = [0x4c5056, 0x41454b, 0x565a60];
  const shingle = [0x645244, 0x56463a, 0x6e5b4c];

  /**
   * Realistic progressive building shell:
   * - Foundation slab + jagged low brick/stone sill + interior floor rubble remain permanently in staticVB
   * - Upper 4 walls + porch roof/posts detach & collapse outward when overpressure exceeds wallCollapsePsi
   */
  const addShell = (
    vb: VoxelBuilder,
    cx: number,
    cz: number,
    w: number,
    d: number,
    h: number,
    palette: number[],
    frontSign: 1 | -1,
    porch: boolean,
    voxel = 0.7,
    wallCollapsePsi = 3.2
  ) => {
    const t = Math.min(0.6, voxel * 0.8);
    // Permanent foundation & ruined stub wall course (0.72 m high jagged base)
    vb.addCentered(cx, -0.35, cz, w + 0.7, 0.55, d + 0.7, 0x7c776e, 0.04);
    vb.addCentered(cx, 0.12, cz, w - 0.8, 0.20, d - 0.8, 0x52463a, 0.05); // interior floor
    const stubH = 0.72;
    vb.addVoxelWall(cx - w * 0.5, 0.18, cz - d * 0.5, w, stubH, t, voxel, palette);
    vb.addVoxelWall(cx - w * 0.5, 0.18, cz + d * 0.5 - t, w, stubH, t, voxel, palette);
    vb.addVoxelWall(cx - w * 0.5, 0.18, cz - d * 0.5 + t, t, stubH, d - t * 2, voxel, palette);
    vb.addVoxelWall(cx + w * 0.5 - t, 0.18, cz - d * 0.5 + t, t, stubH, d - t * 2, voxel, palette);
    // Scattered interior foundation rubble visible after collapse
    vb.addCentered(cx - w * 0.18, 0.24, cz + d * 0.12, w * 0.24, 0.35, d * 0.22, palette[0], 0.08);
    vb.addCentered(cx + w * 0.20, 0.24, cz - d * 0.14, w * 0.22, 0.28, d * 0.20, 0x645244, 0.08);

    // Collapsible upper wall enclosure pivoted at sill height (0.18 + stubH)
    const wallVB = new VoxelBuilder(seed++);
    const uh = Math.max(1.2, h - stubH);
    wallVB.addVoxelWall(-w * 0.5, 0, -d * 0.5, w, uh, t, voxel, palette);
    wallVB.addVoxelWall(-w * 0.5, 0, d * 0.5 - t, w, uh, t, voxel, palette);
    wallVB.addVoxelWall(-w * 0.5, 0, -d * 0.5 + t, t, uh, d - t * 2, voxel, palette);
    wallVB.addVoxelWall(w * 0.5 - t, 0, -d * 0.5 + t, t, uh, d - t * 2, voxel, palette);

    const fz = frontSign * (d * 0.5 + 0.05);
    wallVB.addCentered(0, 0, fz, 1.3, Math.min(2.1, uh * 0.65), 0.3, 0x3a2e23, 0.03);
    const wins = Math.max(1, Math.floor(w / 3.6));
    for (let i = 0; i < wins; i++) {
      const off = (i - (wins - 1) * 0.5) * 3.2;
      if (Math.abs(off) < 1.5) continue;
      wallVB.addCentered(off, h * 0.44 - stubH, fz, 1.25, 1.15, 0.22, 0x141c24, 0.02);
      wallVB.addCentered(off, h * 0.44 - stubH, -fz, 1.25, 1.15, 0.22, 0x141c24, 0.02);
    }
    const wallMesh = new THREE.Mesh(wallVB.build(), townMat);
    wallMesh.position.set(cx, 0.18 + stubH, cz);
    townRoot.add(wallMesh);
    {
      const o = outward();
      addPiece(
        wallMesh,
        0.58 + rand() * 0.28,
        'wall_collapse',
        o.x,
        o.z,
        h * 0.42,
        0,
        0,
        wallCollapsePsi
      );
    }

    if (porch) {
      const pz = cz + frontSign * (d * 0.5 + 1.35);
      vb.addCentered(cx, 0, pz, w - 1.2, 0.3, 2.7, 0x6f5a45, 0.04); // permanent porch deck
      const porchVB = new VoxelBuilder(seed++);
      porchVB.addCentered(0, h - 0.63, 0, w - 0.6, 0.28, 3.0, tarRoof[0], 0.04);
      for (const px of [-w * 0.38, -w * 0.12, w * 0.12, w * 0.38]) {
        porchVB.addCentered(px, 0.12, frontSign * 1.1, 0.26, h - 0.78, 0.26, 0x5c4836, 0.03);
      }
      const porchMesh = new THREE.Mesh(porchVB.build(), townMat);
      porchMesh.position.set(cx, 0.18, pz);
      townRoot.add(porchMesh);
      const po = outward();
      addPiece(porchMesh, 0.18 + rand() * 0.14, 'topple', po.x, po.z, h * 0.45, 0, 0, 0.95);
    }
  };

  /** Breakable stepped gable roof centered on its own geometry origin (lifts & tumbles away). */
  const addRoofPiece = (
    cx: number,
    cz: number,
    w: number,
    d: number,
    y: number,
    steps: number,
    palette: number[],
    tFail: number,
    minPsi = 0.72
  ) => {
    const vb = new VoxelBuilder(seed++);
    for (let s = 0; s < steps; s++) {
      const f = s / steps;
      const rw = w + 1.0 - f * (w * 0.1);
      const rd = Math.max(0.6, (d + 1.1) * (1 - f * 0.86));
      vb.addCentered(0, s * 0.36, 0, rw, 0.38, rd, palette[s % palette.length], 0.04);
    }
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, y, cz);
    townRoot.add(mesh);
    const o = outward();
    addPiece(mesh, tFail, 'lift', o.x, o.z, 7 + rand() * 11, 4 + rand() * 6, (rand() - 0.5) * 2.6, minPsi);
  };

  /** Breakable brick chimney built from its base pivot (topples with a bounce). */
  const addChimney = (cx: number, cz: number, w: number, h: number, y: number, tFail: number, minPsi = 0.65) => {
    const vb = new VoxelBuilder(seed++);
    vb.addVoxelWall(-w * 0.5, 0, -w * 0.5, w, h, w, 0.48, brick);
    vb.addCentered(0, h, 0, w + 0.25, 0.28, w + 0.25, 0x5a524a, 0.03);
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, y, cz);
    townRoot.add(mesh);
    const o = outward();
    addPiece(mesh, tFail, 'topple', o.x, o.z, h * 0.55, 0, 0, minPsi);
  };

  /** Breakable wooden false-front facade (classic Old West main street). */
  const addFalseFront = (cx: number, cz: number, w: number, h: number, frontSign: 1 | -1, tFail: number, minPsi = 0.6) => {
    const vb = new VoxelBuilder(seed++);
    vb.addVoxelWall(-w * 0.5, 0, -0.45, w, h, 0.9, 0.62, clapboard);
    vb.addCentered(0, h, 0, w + 0.5, 0.32, 1.15, 0x4e4239, 0.03);
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, 0.18, cz + frontSign * 0.15);
    townRoot.add(mesh);
    const o = outward();
    addPiece(mesh, tFail, 'topple', o.x, o.z, h * 0.5, 0, 0, minPsi);
  };

  /** Breakable window glass pane (blows inward/outward on shock arrival!). */
  const addGlass = (cx: number, cz: number, y: number, w: number, h: number, tFail: number) => {
    const vb = new VoxelBuilder(seed++);
    vb.addCentered(0, 0, 0, w, h, 0.18, 0x9fbccb, 0.02);
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, y, cz);
    townRoot.add(mesh);
    addPiece(mesh, tFail, 'vanish', -1, 0, 0, 0, 0, 0.18);
  };

  // =========================================================================
  // MAIN STREET BUILDINGS (street runs along local X; +X aims at Ground Zero)
  // =========================================================================
  const staticVB = new VoxelBuilder(2500);

  // --- NORTH SIDE (z > 0, fronts face -Z toward street) ---
  // B1: General Store (false front + porch + awning)
  addShell(staticVB, -48, 19, 17, 10.5, 5.4, clapboard, -1, true, 0.72);
  addFalseFront(-48, 19 - 5.25 - 0.45, 18.5, 8.6, -1, 0.32);
  addRoofPiece(-48, 19, 17, 10.5, 5.75, 5, shingle, 0.26);
  addChimney(-42, 16.5, 1.15, 3.4, 5.6, 0.52);
  addGlass(-52, 13.65, 3.05, 1.25, 1.15, 0.03);
  addGlass(-44, 13.65, 3.05, 1.25, 1.15, 0.03);
  addGlass(-52, 24.35, 3.05, 1.25, 1.15, 0.03);

  // B2: Two-story Hotel & Saloon (balcony)
  addShell(staticVB, -22, 20, 15, 11, 8.2, brick, -1, false, 0.75, 4.8);
  staticVB.addCentered(-22, 5.1, 13.6, 14.0, 0.32, 2.6, 0x6b5540, 0.04); // balcony deck
  for (const bx of [-28, -22, -16]) {
    staticVB.addCentered(bx, 5.1, 12.55, 0.24, 2.9, 0.24, 0x5c4836, 0.03);
    staticVB.addCentered(bx, 7.75, 12.55, 0.22, 0.22, 2.2, 0x5c4836, 0.03);
  }
  addRoofPiece(-22, 20, 15, 11, 8.55, 6, tarRoof, 0.28);
  addChimney(-16.5, 23.5, 1.3, 3.8, 8.4, 0.55);
  addChimney(-27.5, 17.0, 1.15, 3.2, 8.4, 0.62);
  addGlass(-27, 14.4, 3.2, 1.3, 1.25, 0.03);
  addGlass(-17, 14.4, 3.2, 1.3, 1.25, 0.03);
  addGlass(-27, 14.4, 6.6, 1.3, 1.25, 0.03);
  addGlass(-17, 14.4, 6.6, 1.3, 1.25, 0.03);

  // B3: First National Bank (stone, heavy cornice)
  addShell(staticVB, 2, 19, 13, 9.5, 5.8, [0x9c8f7c, 0x8e8270, 0xa89b87], -1, true, 0.7, 5.4);
  staticVB.addCentered(2, 5.95, 19, 13.9, 0.55, 10.4, 0x6e6355, 0.04);
  addRoofPiece(2, 19, 13, 9.5, 6.5, 4, tarRoof, 0.34);
  addGlass(-1, 14.15, 3.2, 1.35, 1.3, 0.03);
  addGlass(5, 14.15, 3.2, 1.35, 1.3, 0.03);

  // B4: Diner & Motor Court office
  addShell(staticVB, 26, 18.5, 12, 8.5, 4.6, [0xb8a68c, 0xa6947b, 0xc2b096], -1, true, 0.68);
  addRoofPiece(26, 18.5, 12, 8.5, 4.95, 4, shingle, 0.3);
  addGlass(23, 14.15, 2.9, 1.2, 1.1, 0.03);
  addGlass(29, 14.15, 2.9, 1.2, 1.1, 0.03);

  // B5: Gas Station (canopy on posts + pumps)
  addShell(staticVB, 50, 18, 8.5, 7, 3.9, [0xbdb09a, 0xaba08b], -1, false, 0.66);
  staticVB.addCentered(50, 3.75, 11.5, 12.5, 0.38, 8.0, 0x5c6169, 0.04); // canopy
  for (const px of [45.2, 54.8]) {
    staticVB.addCentered(px, 0, 8.2, 0.35, 3.75, 0.35, 0x8d9299, 0.03);
    staticVB.addCentered(px, 0, 14.2, 0.35, 3.75, 0.35, 0x8d9299, 0.03);
    staticVB.addCentered(px, 0, 11.4, 0.75, 1.65, 0.55, 0xb8443a, 0.04); // fuel pump
    staticVB.addCentered(px, 1.65, 11.4, 0.85, 0.35, 0.65, 0xd8d2c6, 0.03);
  }
  addRoofPiece(50, 18, 8.5, 7, 4.25, 3, tarRoof, 0.3);

  // --- SOUTH SIDE (z < 0, fronts face +Z toward street) ---
  // B6: Schoolhouse (bell cupola)
  addShell(staticVB, -46, -20, 15, 9, 4.9, [0xa89275, 0x968165, 0xb29d80], 1, true, 0.72);
  addRoofPiece(-46, -20, 15, 9, 5.25, 5, shingle, 0.3);
  // Bell cupola (topples late)
  const cupVB = new VoxelBuilder(seed++);
  cupVB.addVoxelWall(-1.15, 0, -1.15, 2.3, 2.4, 2.3, 0.55, clapboard);
  cupVB.addCentered(0, 2.4, 0, 3.0, 0.35, 3.0, 0x4e4239, 0.03);
  cupVB.addCentered(0, 2.75, 0, 1.7, 1.15, 1.7, 0x585c63, 0.03);
  const cupola = new THREE.Mesh(cupVB.build(), townMat);
  cupola.position.set(-46, 5.6, -20);
  townRoot.add(cupola);
  {
    const o = outward();
    addPiece(cupola, 0.78, 'topple', o.x, o.z, 2.6, 0, 0, 0.9);
  }
  addGlass(-50, -15.45, 3.0, 1.3, 1.2, 0.03);
  addGlass(-42, -15.45, 3.0, 1.3, 1.2, 0.03);

  // B7/B8: Two clapboard bungalows with porches
  for (const [hx, hz, hw] of [[-22, -19, 11], [-2, -19.5, 10]] as Array<[number, number, number]>) {
    addShell(staticVB, hx, hz, hw, 8, 4.2, clapboard, 1, true, 0.68);
    addRoofPiece(hx, hz, hw, 8, 4.55, 5, shingle, 0.24);
    addChimney(hx + hw * 0.28, hz + 2.2, 1.0, 3.0, 4.4, 0.58);
    addGlass(hx - 2.6, hz + 4.05, 2.85, 1.15, 1.1, 0.03);
    addGlass(hx + 2.6, hz + 4.05, 2.85, 1.15, 1.1, 0.03);
  }

  // B9: White clapboard Methodist Church (steeple collapses at +0.9 s!)
  addShell(staticVB, 32, -22, 13, 18, 5.6, [0xc6bda9, 0xb4ab98, 0xd2c9b5], 1, true, 0.72);
  addRoofPiece(32, -22, 13, 18, 5.95, 6, [0x5e5248, 0x50453c], 0.3);
  // Steeple tower + spire (single breakable piece, built from base pivot)
  const steepleVB = new VoxelBuilder(seed++);
  steepleVB.addVoxelWall(-1.6, 0, -1.6, 3.2, 9.5, 3.2, 0.6, [0xc6bda9, 0xb4ab98, 0xd2c9b5]);
  steepleVB.addCentered(0, 9.5, 0, 3.9, 0.35, 3.9, 0x4e4239, 0.03);
  for (let s = 0; s < 7; s++) {
    steepleVB.addCentered(0, 9.85 + s * 0.85, 0, 3.1 - s * 0.42, 0.85, 3.1 - s * 0.42, s % 2 ? 0x585c63 : 0x4a4e55, 0.03);
  }
  steepleVB.addCentered(0, 16.0, 0, 0.3, 1.7, 0.3, 0xb9a15c, 0.02); // finial cross
  steepleVB.addCentered(0, 16.75, 0, 1.35, 0.22, 0.22, 0xb9a15c, 0.01);
  const steeple = new THREE.Mesh(steepleVB.build(), townMat);
  steeple.position.set(32, 5.95, -30.0);
  townRoot.add(steeple);
  {
    const o = outward();
    addPiece(steeple, 0.9, 'topple', o.x, o.z, 6.5, 0, 0, 0.95);
  }
  addGlass(32, -12.9, 3.6, 1.5, 2.3, 0.03);
  addGlass(28.2, -12.9, 3.6, 1.2, 2.0, 0.03);
  addGlass(35.8, -12.9, 3.6, 1.2, 2.0, 0.03);

  // B10: Grain elevator + 2 concrete silos (buckle at +1.8 s)
  addShell(staticVB, 58, -22, 11, 9, 6.2, [0x8f8577, 0x827869, 0x9b9182], 1, false, 0.72);
  addRoofPiece(58, -22, 11, 9, 6.55, 4, tarRoof, 0.32);
  for (const [sxo, szo] of [[-6.5, 2.5], [-6.5, -2.5]] as Array<[number, number]>) {
    const siloVB = new VoxelBuilder(seed++);
    siloVB.addCylinder(0, 0, 0, 2.5, 11.5, 0.55, [0xb0a48e, 0x9f937e, 0xbdb19b], false);
    for (let s = 0; s < 5; s++) {
      siloVB.addCylinder(0, 11.5 + s * 0.55, 0, 2.6 * (1 - s * 0.17), 0.55, 0.55, [0x5c6169, 0x4e535a], false);
    }
    const silo = new THREE.Mesh(siloVB.build(), townMat);
    silo.position.set(58 + sxo, 0, -22 + szo);
    townRoot.add(silo);
    const o = outward();
    addPiece(silo, 1.8, 'topple', o.x, o.z, 7.5, 0, 0, 1.1);
  }

  // --- EXPANDED TOWNSHIP DISTRICTS (2nd/3rd avenues, civic & residential) ---
  // Town Hall & Clock Tower (brick civic hall facing Main St)
  addShell(staticVB, -20, 38, 16, 10, 6.2, brick, -1, true, 0.74);
  addRoofPiece(-20, 38, 16, 10, 6.55, 5, tarRoof, 0.31);
  const clockVB = new VoxelBuilder(seed++);
  clockVB.addVoxelWall(-1.45, 0, -1.45, 2.9, 4.6, 2.9, 0.55, brick);
  clockVB.addCentered(0, 2.5, -1.52, 1.35, 1.35, 0.18, 0xe8dec8, 0.02); // clock face
  clockVB.addCentered(0, 4.6, 0, 3.5, 0.36, 3.5, 0x4e4239, 0.03);
  for (let s = 0; s < 4; s++) {
    clockVB.addCentered(0, 4.96 + s * 0.65, 0, 2.6 - s * 0.58, 0.65, 2.6 - s * 0.58, 0x4a4e55, 0.03);
  }
  const clockTower = new THREE.Mesh(clockVB.build(), townMat);
  clockTower.position.set(-20, 6.55, 36.2);
  townRoot.add(clockTower);
  {
    const o = outward();
    addPiece(clockTower, 0.85, 'topple', o.x, o.z, 4.2, 0, 0, 1.0);
  }
  addGlass(-24, 32.95, 3.3, 1.3, 1.2, 0.03);
  addGlass(-16, 32.95, 3.3, 1.3, 1.2, 0.03);

  // Hardware & Feed Store (north side behind Diner)
  addShell(staticVB, 22, 38, 14, 9.5, 5.2, clapboard, -1, true, 0.7);
  addFalseFront(22, 38 - 4.75 - 0.45, 15.2, 7.6, -1, 0.34, 0.65);
  addRoofPiece(22, 38, 14, 9.5, 5.55, 5, shingle, 0.29);
  addGlass(18.5, 33.2, 2.95, 1.2, 1.1, 0.03);
  addGlass(25.5, 33.2, 2.95, 1.2, 1.1, 0.03);

  // Two-story Boarding House (NE residential corner)
  addShell(staticVB, 68, 34, 14, 10, 7.6, clapboard, -1, true, 0.72);
  addRoofPiece(68, 34, 14, 10, 7.95, 5, shingle, 0.28);
  addChimney(72.5, 36.5, 1.1, 3.2, 7.8, 0.56);
  addGlass(64, 28.95, 3.0, 1.2, 1.15, 0.03);
  addGlass(72, 28.95, 3.0, 1.2, 1.15, 0.03);
  addGlass(64, 28.95, 6.1, 1.2, 1.15, 0.03);
  addGlass(72, 28.95, 6.1, 1.2, 1.15, 0.03);

  // Post Office & Telegraph (south side behind Church/Silos)
  addShell(staticVB, 52, -38, 10, 8, 4.5, brick, 1, true, 0.68);
  addRoofPiece(52, -38, 10, 8, 4.85, 4, tarRoof, 0.28);
  addChimney(55, -40, 0.95, 2.6, 4.7, 0.54);
  addGlass(49.5, -33.95, 2.85, 1.15, 1.1, 0.03);

  // Lumberyard Office & Stacked Timber Piles (SW rail district)
  addShell(staticVB, -50, -38, 11, 8, 4.2, clapboard, 1, false, 0.68);
  addRoofPiece(-50, -38, 11, 8, 4.55, 4, shingle, 0.26);
  for (const [lx, lz] of [[-39, -37.2], [-39, -40.5]] as Array<[number, number]>) {
    const stackVB = new VoxelBuilder(seed++);
    stackVB.addCentered(0, 0.65, 0, 4.8, 1.3, 2.2, 0x8e7251, 0.05);
    stackVB.addCentered(0, 1.65, 0, 4.5, 0.65, 1.8, 0x9b7e5b, 0.05);
    const stack = new THREE.Mesh(stackVB.build(), townMat);
    stack.position.set(lx, 0, lz);
    townRoot.add(stack);
    const o = outward();
    addPiece(stack, 0.28, 'skid', o.x, o.z, 7.5 + rand() * 5, 0.9, (rand() - 0.5) * 1.4, 0.45);
  }

  // Four additional residential cottages
  for (const [hx, hz, hw, hd] of [
    [-46, 38, 10, 7.5],
    [2, 38, 10, 7.5],
    [26, -42, 10.5, 8],
    [-74, 34, 10, 8],
  ] as Array<[number, number, number, number]>) {
    addShell(staticVB, hx, hz, hw, hd, 4.1, clapboard, hz > 0 ? -1 : 1, true, 0.68);
    addRoofPiece(hx, hz, hw, hd, 4.45, 5, shingle, 0.24);
    addChimney(hx + hw * 0.28, hz + hd * 0.26, 0.95, 2.7, 4.3, 0.52);
    addGlass(hx - 2.2, hz + (hz > 0 ? -1 : 1) * (hd * 0.5 + 0.05), 2.75, 1.1, 1.05, 0.03);
  }

  // --- SIDE STREET HOUSES & EXPANDED TOWNSHIP STRUCTURES ---
  for (const [hx, hz, hw, hd] of [
    [-70, 16, 10, 8],
    [-70, -16, 10, 8],
    [72, 14, 9.5, 7.5],
    [74, -14, 9.5, 7.5],
    [-68, 36, 10.5, 8],
    [68, -36, 11, 8],
    [40, -40, 10, 7.5],
  ] as Array<[number, number, number, number]>) {
    addShell(staticVB, hx, hz, hw, hd, 4.0, clapboard, hz > 0 ? -1 : 1, true, 0.66, 2.8);
    addRoofPiece(hx, hz, hw, hd, 4.35, 5, shingle, 0.22);
    addChimney(hx + hw * 0.3, hz + hd * 0.28, 0.95, 2.8, 4.2, 0.5);
    addGlass(hx - 2.2, hz + (hz > 0 ? -1 : 1) * (hd * 0.5 + 0.05), 2.75, 1.1, 1.05, 0.03);
  }

  // Brick Pharmacy & Barbershop (North 2nd Ave)
  addShell(staticVB, 44, 38, 13, 9, 5.4, brick, -1, true, 0.70, 4.4);
  addFalseFront(44, 38 - 4.5 - 0.45, 13.6, 7.2, -1, 0.30, 0.65);
  addRoofPiece(44, 38, 13, 9, 5.75, 4, tarRoof, 0.28);
  addGlass(40, 33.4, 3.0, 1.2, 1.15, 0.03);
  addGlass(48, 33.4, 3.0, 1.2, 1.15, 0.03);

  // Sheriff's Office & Stone Jailhouse (SW district)
  addShell(staticVB, -74, -36, 11, 8.5, 4.6, [0x928775, 0x837968], 1, true, 0.70, 5.2);
  addRoofPiece(-74, -36, 11, 8.5, 4.95, 4, tarRoof, 0.32);
  addGlass(-77, -31.7, 2.9, 1.15, 1.1, 0.03);

  // Blacksmith Forge & Repair Shed (South Main alley)
  addShell(staticVB, 16, -22, 10, 8, 4.2, clapboard, 1, false, 0.68, 2.9);
  addRoofPiece(16, -22, 10, 8, 4.55, 4, shingle, 0.24);
  addChimney(19, -24, 1.25, 3.8, 4.4, 0.50);

  // Livery Stable & Hay Loft Barn (NE edge)
  addShell(staticVB, 74, 38, 14, 10.5, 5.8, [0x823e32, 0x74362b], -1, false, 0.72, 2.7);
  addRoofPiece(74, 38, 14, 10.5, 6.15, 6, shingle, 0.26);

  // Telephone exchange (small brick office)
  addShell(staticVB, -8, -32, 9, 7, 4.4, brick, 1, false, 0.68, 4.5);
  addRoofPiece(-8, -32, 9, 7, 4.75, 4, tarRoof, 0.28);

  // Wooden water tower (tank slides off legs at +1.4 s)
  const wtLegsVB = new VoxelBuilder(seed++);
  for (const [sx, sz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as Array<[number, number]>) {
    wtLegsVB.addVoxelLine(sx * 2.6, 0, sz * 2.6, sx * 1.8, 9.0, sz * 1.8, 0.36, 0x5c4734, 0.78);
  }
  for (const ty of [3.2, 6.4]) {
    const h = lerp(2.6, 1.8, ty / 9);
    wtLegsVB.addCentered(0, ty, -h, h * 2, 0.24, 0.24, 0x6b543e, 0.03);
    wtLegsVB.addCentered(0, ty, h, h * 2, 0.24, 0.24, 0x6b543e, 0.03);
    wtLegsVB.addCentered(-h, ty, 0, 0.24, 0.24, h * 2, 0x6b543e, 0.03);
    wtLegsVB.addCentered(h, ty, 0, 0.24, 0.24, h * 2, 0x6b543e, 0.03);
  }
  const wtLegs = new THREE.Mesh(wtLegsVB.build(), townMat);
  wtLegs.position.set(-62, 0, -30);
  townRoot.add(wtLegs);

  const wtTankVB = new VoxelBuilder(seed++);
  wtTankVB.addCylinder(0, 0, 0, 2.9, 4.4, 0.55, [0x8b765b, 0x7a664d, 0x978266], false);
  for (const hy of [1.1, 2.6, 4.0]) {
    wtTankVB.addCylinder(0, hy, 0, 3.05, 0.26, 0.5, [0x454c54], true, 0.42);
  }
  for (let s = 0; s < 5; s++) {
    wtTankVB.addCylinder(0, 4.4 + s * 0.5, 0, 3.2 * (1 - s * 0.18), 0.5, 0.5, [0x5a626a, 0x4b525a], false);
  }
  const wtTank = new THREE.Mesh(wtTankVB.build(), townMat);
  wtTank.position.set(-62, 9.1, -30);
  townRoot.add(wtTank);
  {
    const o = outward();
    addPiece(wtTank, 1.4, 'lift', o.x, o.z, 12.5, 2.2, 1.35, 1.0);
    addPiece(wtLegs, 1.15, 'topple', o.x, o.z, 5.0, 0, 0, 1.0);
  }

  // Railroad depot + siding with boxcars along the south edge
  addShell(staticVB, -6, -46, 16, 8, 4.2, [0x7c6a52, 0x6e5c46, 0x88765e], 1, true, 0.72);
  addRoofPiece(-6, -46, 16, 8, 4.55, 5, shingle, 0.27);
  staticVB.addCentered(-6, 0, -54.5, 220, 0.28, 1.4, 0x5c4734, 0.03); // rail line (local X axis)
  staticVB.addCentered(-6, -0.18, -54.5, 220, 0.22, 4.6, 0x6b5c49, 0.04);

  const addBoxcar = (cx: number, cz: number, col: number[], roofCol: number, tFail: number) => {
    const vb = new VoxelBuilder(seed++);
    vb.addCentered(0, 0.62, 0, 3.3, 0.5, 12.8, 0x3b4046, 0.04);
    vb.addVoxelWall(-1.65, 1.12, -6.4, 3.3, 3.4, 12.8, 0.75, col);
    vb.addCentered(0, 4.55, 0, 3.7, 0.35, 13.2, roofCol, 0.04);
    vb.addCentered(0, 1.2, -6.48, 1.4, 1.4, 0.22, 0x2c2f33, 0.02);
    vb.addCentered(0, 1.2, 6.48, 1.4, 1.4, 0.22, 0x2c2f33, 0.02);
    for (const tz of [-5.0, -2.2, 2.2, 5.0]) {
      vb.addCentered(-1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
      vb.addCentered(1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
    }
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, 0, cz);
    townRoot.add(mesh);
    const o = outward();
    addPiece(mesh, tFail, 'skid', o.x, o.z, 9 + rand() * 7, 0.6, (rand() - 0.5) * 0.55);
  };
  addBoxcar(-28, -54.5, [0x6b4436, 0x5c3a2e, 0x77503f], 0x4c5157, 0.2);
  addBoxcar(-12, -54.5, [0x44505c, 0x39434d, 0x4e5b68], 0x41464c, 0.22);
  addBoxcar(6, -54.5, [0x5c5a4c, 0x4e4c40, 0x686656], 0x474c52, 0.2);
  addBoxcar(24, -54.5, [0x744a3a, 0x643f31, 0x7f5544], 0x4c5157, 0.24);
  // Flatcar with lumber load
  const flatVB = new VoxelBuilder(seed++);
  flatVB.addCentered(0, 0.62, 0, 3.3, 0.5, 12.8, 0x3b4046, 0.04);
  flatVB.addCentered(0, 1.35, 0, 3.2, 0.95, 12.4, 0x6d5741, 0.05);
  for (const tz of [-5.0, -2.2, 2.2, 5.0]) {
    flatVB.addCentered(-1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
    flatVB.addCentered(1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
  }
  const flatcar = new THREE.Mesh(flatVB.build(), townMat);
  flatcar.position.set(42, 0, -54.5);
  townRoot.add(flatcar);
  {
    const o = outward();
    addPiece(flatcar, 0.22, 'skid', o.x, o.z, 8, 0.5, 0.35, 0.38);
  }
  // Cylindrical steel railroad tank car
  const tankCarVB = new VoxelBuilder(seed++);
  tankCarVB.addCentered(0, 0.62, 0, 3.3, 0.5, 12.2, 0x3b4046, 0.04);
  tankCarVB.addCylinder(0, 1.15, -2.5, 1.45, 5.0, 0.45, [0x3d434a, 0x4b5259], false);
  tankCarVB.addCylinder(0, 1.15, 2.5, 1.45, 5.0, 0.45, [0x3d434a, 0x4b5259], false);
  tankCarVB.addCentered(0, 1.35, 0, 2.8, 2.5, 10.6, 0x454b52, 0.04);
  tankCarVB.addCylinder(0, 3.85, 0, 0.72, 0.65, 0.35, [0x5b626a], false);
  for (const tz of [-4.8, -2.0, 2.0, 4.8]) {
    tankCarVB.addCentered(-1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
    tankCarVB.addCentered(1.75, 0, tz, 0.3, 1.05, 1.05, 0x1b1d1f, 0.02);
  }
  const tankCar = new THREE.Mesh(tankCarVB.build(), townMat);
  tankCar.position.set(60, 0, -54.5);
  townRoot.add(tankCar);
  {
    const o = outward();
    addPiece(tankCar, 0.25, 'skid', o.x, o.z, 7.5, 0.45, 0.3, 0.55);
  }

  // Street lamps (poles + glowing heads) along Main Street
  const lampHeads: THREE.Mesh[] = [];
  for (let lx = -66; lx <= 66; lx += 22) {
    for (const lz of [-10.5, 10.5]) {
      staticVB.addCentered(lx, 0, lz, 0.32, 5.6, 0.32, 0x3b4046, 0.03);
      staticVB.addCentered(lx, 5.6, lz, 1.15, 0.28, 0.28, 0x33383d, 0.02);
      const head = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.5, 0.62), lampMat);
      head.position.set(lx, 5.95, lz);
      townRoot.add(head);
      lampHeads.push(head);
    }
  }

  // Parked 1940s sedans & pickups (skid & roll on impact!)
  const addCar = (cx: number, cz: number, bodyCol: number, yaw: number, tFail: number) => {
    const vb = new VoxelBuilder(seed++);
    const tire = 0x1c1e20;
    for (const tx of [-1.0, 1.0]) {
      for (const tz of [-1.85, 1.85]) {
        vb.addCentered(tx, 0, tz, 0.32, 0.82, 0.82, tire, 0.02);
      }
    }
    vb.addCentered(0, 0.52, 0, 1.95, 0.62, 5.1, bodyCol, 0.04);
    vb.addCentered(0, 1.12, -0.45, 1.78, 0.72, 2.55, bodyCol, 0.04);
    vb.addCentered(0, 1.55, -1.62, 1.55, 0.55, 0.18, 0x1e2830, 0.02);
    vb.addCentered(0, 1.55, 0.72, 1.55, 0.55, 0.18, 0x1e2830, 0.02);
    vb.addCentered(0, 0.88, -2.42, 1.85, 0.42, 0.55, bodyCol, 0.03);
    vb.addCentered(0, 0.88, 2.42, 1.85, 0.42, 0.55, bodyCol, 0.03);
    const mesh = new THREE.Mesh(vb.build(), townMat);
    mesh.position.set(cx, 0, cz);
    mesh.rotation.y = yaw;
    townRoot.add(mesh);
    const o = outward();
    addPiece(mesh, tFail, 'skid', o.x, o.z, 10 + rand() * 8, 1.1, (rand() - 0.5) * 2.6, 0.35);
  };
  addCar(-36, 9.2, 0x2f3d52, 0.08, 0.15);
  addCar(14, -9.4, 0x6b2f2c, 3.05, 0.18);
  addCar(42, 9.4, 0x4a4f45, 0.02, 0.15);
  addCar(-14, -9.5, 0x2c2f33, 3.12, 0.2);
  addCar(28, 9.2, 0x52463a, 0.05, 0.17);
  addCar(-60, -9.5, 0x3b4d44, 3.08, 0.16);

  const addPickup = (cx: number, cz: number, yaw: number, tFail: number) => {
    const truckVB = new VoxelBuilder(seed++);
    for (const tx of [-1.05, 1.05]) {
      for (const tz of [-1.9, 1.85]) {
        truckVB.addCentered(tx, 0, tz, 0.4, 0.95, 0.95, 0x1c1e20, 0.02);
      }
    }
    truckVB.addCentered(0, 0.6, 0, 2.1, 0.62, 5.8, 0x3c4438, 0.04);
    truckVB.addCentered(0, 1.2, -1.75, 1.95, 1.15, 1.6, 0x3c4438, 0.04);
    truckVB.addCentered(0, 1.85, -2.52, 1.7, 0.52, 0.18, 0x20292f, 0.02);
    truckVB.addCentered(0, 1.15, 1.35, 2.15, 0.72, 3.1, 0x333a2f, 0.04);
    const pickup = new THREE.Mesh(truckVB.build(), townMat);
    pickup.position.set(cx, 0, cz);
    pickup.rotation.y = yaw;
    townRoot.add(pickup);
    const o = outward();
    addPiece(pickup, tFail, 'skid', o.x, o.z, 11, 1.3, 1.8, 0.35);
  };
  addPickup(-20, -40.5, 1.15, 0.16);
  addPickup(-36, -34.0, 2.85, 0.18);

  // Map-appropriate town perimeter trees (spruce/aspen in valley, cottonwoods/juniper in desert)
  for (const [tx, tz, sc, kind] of [
    [-58, 30, 1.15, 0],
    [-8, 31, 1.05, 1],
    [44, 30, 1.1, 0],
    [-56, -33, 1.0, 1],
    [22, -33, 1.15, 0],
    [52, 32, 1.05, 1],
    [-64, 42, 1.2, 0],
    [60, -32, 1.15, 0],
    [-34, 44, 1.1, 1],
    [12, 46, 1.2, 0],
    [82, 24, 1.1, 1],
  ] as Array<[number, number, number, number]>) {
    if (mapId === 'river_valley' || kind === 0) {
      staticVB.addCentered(tx, 0, tz, 0.65 * sc, 5.6 * sc, 0.65 * sc, 0x4b3828, 0.05);
      for (let tier = 0; tier < 4; tier++) {
        const y0 = (2.8 + tier * 1.9) * sc;
        const rad = (2.8 - tier * 0.52) * sc;
        staticVB.addCylinder(tx, y0, tz, rad, 1.45 * sc, 0.65, [0x243b24, 0x2b462b, 0x1e331e], false);
      }
    } else {
      staticVB.addCentered(tx, 0, tz, 0.85 * sc, 5.2 * sc, 0.85 * sc, 0x564638, 0.05);
      staticVB.addSphere(tx, 6.6 * sc, tz, 3.1 * sc, 0.85, [0x4c5d3a, 0x596b44, 0x3e4d30, 0x64754d], 0.06);
      staticVB.addSphere(tx + 1.4 * sc, 5.7 * sc, tz - 1.0 * sc, 2.1 * sc, 0.8, [0x4c5d3a, 0x596b44, 0x3e4d30], 0.06);
    }
  }
  for (let fx = -78; fx <= 82; fx += 3.8) {
    staticVB.addCentered(fx, 0, -72, 0.24, 1.35, 0.24, 0x6b5642, 0.04);
  }
  staticVB.addCentered(2, 0.6, -72, 162, 0.15, 0.14, 0x78614b, 0.03);
  staticVB.addCentered(2, 1.12, -72, 162, 0.15, 0.14, 0x78614b, 0.03);
  // Water trough, hitching posts & wooden sidewalk slabs along Main Street
  staticVB.addCentered(-32, 0, 11.2, 3.2, 0.85, 1.25, 0x6b5642, 0.05);
  for (const [px, pz] of [[-40, 11.4], [-24, 11.4], [10, -11.4], [34, -11.4]] as Array<[number, number]>) {
    staticVB.addCentered(px, 0, pz, 0.26, 1.15, 0.26, 0x5c4836, 0.03);
    staticVB.addCentered(px, 1.15, pz, 1.5, 0.18, 0.18, 0x6b5642, 0.02);
  }

  townRoot.add(new THREE.Mesh(staticVB.build(), townMat));

  // =========================================================================
  // DETERMINISTIC TUMBLING DEBRIS (wood splinters, glass shards, brick, shingles)
  // =========================================================================
  const debrisList: TownDebris[] = [];
  const debrisPalette = [
    0xb59c7c, 0xa38a6c, 0x8e4c3a, 0x645244, 0x4c5056,
    0x9fbccb, 0xc6bda9, 0x7c6a52, 0x5c4734, 0x8f8577,
  ];
  const spawnDebris = (
    count: number,
    cy: number,
    tFail: number,
    speedMin: number,
    speedMax: number,
    liftMin: number,
    liftMax: number,
    spread: number,
    sizeMin: number,
    sizeMax: number
  ) => {
    for (let i = 0; i < count; i++) {
      const ang = (rand() - 0.5) * 1.25;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const dx = -ca;
      const dz = sa;
      const spd = lerp(speedMin, speedMax, rand());
      const sx = lerp(sizeMin, sizeMax, rand());
      const offsetS = tFail + rand() * 0.5;
      debrisList.push({
        origin: new THREE.Vector3(
          (rand() - 0.5) * spread,
          cy + rand() * 3.2,
          (rand() - 0.5) * spread
        ),
        vel: new THREE.Vector3(dx * spd, lerp(liftMin, liftMax, rand()), dz * spd),
        rotAxis: new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize(),
        rotSpeed: lerp(3.0, 15.0, rand()),
        scale: new THREE.Vector3(sx, sx * lerp(0.14, 0.6, rand()), sx * lerp(0.45, 1.5, rand())),
        color: new THREE.Color(debrisPalette[Math.floor(rand() * debrisPalette.length)]),
        offsetS,
        spawnTime: arrivalS + offsetS,
        groundY: 0,
      });
    }
  };
  spawnDebris(340, 3.4, 0.03, 10, 32, 2, 11, 145, 0.14, 0.42);
  spawnDebris(420, 4.8, 0.35, 12, 44, 3, 16, 155, 0.32, 1.15);
  spawnDebris(340, 2.2, 0.85, 8, 34, 2, 12, 155, 0.34, 1.18);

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
  townRoot.add(debrisMesh);

  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    arrivalS = getShockArrivalTime(SITES.town.distanceM, activeYieldKt);
    peakPsi = getPeakOverpressurePsi(SITES.town.distanceM, activeYieldKt);
    for (let i = 0; i < debrisList.length; i++) {
      debrisList[i].spawnTime = arrivalS + debrisList[i].offsetS;
    }
  };

  const _pos = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _scale = new THREE.Vector3();
  const _mat = new THREE.Matrix4();
  const _up = new THREE.Vector3(0, 1, 0);
  const _lit = new THREE.Color();

  const update = (blast: BlastState, wallTime: number, dawnProgress: number, burn?: RegionBurnSummary) => {
    if (Math.abs(blast.yieldKt - activeYieldKt) > 1e-4) {
      setYield(blast.yieldKt);
    }

    const t = blast.t;
    const ablateR = blast.detonated && blast.yieldKt > 30 ? blast.earlyFireballRadius * 1.02 : 0;
    uniforms.uTime.value = t;
    uniforms.uWallTime.value = wallTime;
    uniforms.uThermalDose.value = blast.thermalDose;
    uniforms.uAblateRadius.value = ablateR;
    uniforms.uScorchRadius.value = blast.scorchRadius;
    uniforms.uFireHeat.value = burn?.fireHeat ?? 0;
    uniforms.uFirestormHeat.value = burn?.firestormHeat ?? 0;
    uniforms.uBurnChar.value = burn?.burnChar ?? 0;
    uniforms.uSmolderGlow.value = burn?.smolderGlow ?? 0;
    uniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    uniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    uniforms.uFlashIntensity.value = blast.flashIntensity;
    uniforms.uVioletGlow.value = blast.violetGlow;
    uniforms.uDawnProgress.value = dawnProgress;

    const engulfed = ablateR > SITES.town.distanceM;
    const lampsAlive = !engulfed && (t < arrivalS + 0.02 || peakPsi < 0.25);
    for (const h of lampHeads) h.visible = lampsAlive;

    // ---- Staged structural damage choreography gated by live overpressure ----
    for (let i = 0; i < pieces.length; i++) {
      const p = pieces[i];
      if (engulfed) {
        p.obj.visible = false;
        continue;
      }
      const dt = t - (arrivalS + p.tFail);
      if (dt <= 0 || peakPsi < p.minPsi) {
        p.obj.visible = true;
        p.obj.position.copy(p.base);
        p.obj.quaternion.copy(p.baseQuat);
        p.obj.scale.set(1, 1, 1);
        continue;
      }
      if (p.mode === 'vanish') {
        p.obj.visible = false;
        continue;
      }
      p.obj.visible = true;
      const blastBoost = clamp(Math.sqrt(peakPsi / 1.4), 0.75, 2.8);
      if (p.mode === 'wall_collapse') {
        const f = smoothstep(0, 1.15, dt);
        const bounce = Math.exp(-dt * 4.2) * Math.sin(dt * 12.0) * 0.055 * smoothstep(0.55, 0.95, dt);
        const ang = f * Math.PI * 0.44 - bounce;
        p.obj.quaternion.setFromAxisAngle(p.axis, ang).multiply(p.baseQuat);
        p.obj.position.set(
          p.base.x + p.outX * Math.sin(ang) * p.dist * 0.9,
          p.base.y - f * 0.35,
          p.base.z + p.outZ * Math.sin(ang) * p.dist * 0.9
        );
        p.obj.scale.set(1 + f * 0.08, Math.max(0.24, 1 - f * 0.68), 1 + f * 0.08);
      } else if (p.mode === 'lift') {
        p.obj.scale.set(1, 1, 1);
        const f = smoothstep(0, 1.6, dt);
        const arc = Math.sin(Math.min(f * 1.25, 1) * Math.PI) * p.lift * blastBoost - f * f * 2.6;
        p.obj.position.set(
          p.base.x + p.outX * f * p.dist * blastBoost,
          Math.max(0.35, p.base.y + arc),
          p.base.z + p.outZ * f * p.dist * blastBoost
        );
        p.obj.quaternion.setFromAxisAngle(p.axis, p.spin * f * 1.9).multiply(p.baseQuat);
      } else if (p.mode === 'topple') {
        p.obj.scale.set(1, 1, 1);
        const f = smoothstep(0, 1.05, dt);
        const bounce = Math.exp(-dt * 3.6) * Math.sin(dt * 11.0) * 0.075 * smoothstep(0.55, 0.95, dt);
        const ang = f * Math.PI * 0.475 - bounce;
        p.obj.quaternion.setFromAxisAngle(p.axis, ang).multiply(p.baseQuat);
        p.obj.position.set(
          p.base.x + p.outX * Math.sin(ang) * p.dist * 0.55,
          p.base.y + Math.sin(ang) * p.dist * 0.1,
          p.base.z + p.outZ * Math.sin(ang) * p.dist * 0.55
        );
      } else if (p.mode === 'skid') {
        p.obj.scale.set(1, 1, 1);
        const drag = (1 - Math.exp(-dt * 0.85)) / 0.85;
        const hop = Math.sin(Math.min(dt * 1.6, Math.PI)) * p.lift * Math.exp(-dt * 1.2);
        p.obj.position.set(
          p.base.x + p.outX * drag * p.dist * blastBoost,
          p.base.y + hop + Math.abs(Math.sin(dt * 2.1)) * p.lift * 0.32 * Math.exp(-dt * 1.6),
          p.base.z + p.outZ * drag * p.dist * blastBoost
        );
        p.obj.quaternion.setFromAxisAngle(p.axis, p.spin * drag * 2.2).multiply(p.baseQuat);
      } else {
        p.obj.scale.set(1, 1, 1);
        const sway = Math.exp(-dt * 2.1) * Math.sin(dt * 7.2) * 0.3;
        p.obj.quaternion.setFromAxisAngle(p.axis, sway).multiply(p.baseQuat);
      }
    }

    // ---- Debris ballistics ----
    const lit = clamp(0.42 + dawnProgress * 0.22 + blast.flashIntensity * 1.15, 0.35, 1.85);
    _lit.setRGB(
      lit * (0.85 + blast.flashRGB[0] * 0.25),
      lit * (0.85 + blast.flashRGB[1] * 0.22),
      lit * (0.9 + blast.flashRGB[2] * 0.18)
    );
    debrisMat.color.copy(_lit);

    let anyActive = false;
    if (!engulfed && peakPsi >= 0.25) {
      const debBoost = clamp(Math.sqrt(peakPsi / 1.4), 0.75, 2.4);
      for (let i = 0; i < debrisList.length; i++) {
        const d = debrisList[i];
        const age = t - d.spawnTime;
        if (age <= 0 || age > 9.5) {
          debrisMesh.setMatrixAt(i, zeroMat);
          continue;
        }
        anyActive = true;
        const dragT = (1 - Math.exp(-age * 0.55)) / 0.55;
        const px = d.origin.x + d.vel.x * dragT * debBoost;
        const pz = d.origin.z + d.vel.z * dragT * debBoost;
        let py = d.origin.y + d.vel.y * age * debBoost - 4.905 * age * age;
        let spinning = true;
        if (py < d.groundY + d.scale.y * 0.5) {
          py = d.groundY + d.scale.y * 0.5;
          spinning = false;
        }
        const fadeOut = 1 - smoothstep(7.5, 9.5, age);
        _pos.set(px, py, pz);
        _quat.setFromAxisAngle(spinning ? d.rotAxis : _up, spinning ? d.rotSpeed * age : 1.2);
        _scale.copy(d.scale).multiplyScalar(fadeOut);
        _mat.compose(_pos, _quat, _scale);
        debrisMesh.setMatrixAt(i, _mat);
      }
    }
    debrisMesh.visible = anyActive;
    if (anyActive) debrisMesh.instanceMatrix.needsUpdate = true;
  };

  const dispose = () => {
    group.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.InstancedMesh) {
        obj.geometry.dispose();
      }
    });
    townMat.dispose();
    lampMat.dispose();
    debrisMat.dispose();
  };

  return { group, update, setYield, dispose };
}
