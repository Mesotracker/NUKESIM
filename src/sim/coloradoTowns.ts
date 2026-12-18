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

const CO_TOWN_VERT = /* glsl */ `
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

const CO_TOWN_FRAG = /* glsl */ `
  uniform float uWallTime;
  uniform float uThermalDose;
  uniform float uAblateRadius;
  uniform float uScorchRadius;
  uniform vec2 uTownCenters[4];
  uniform vec4 uTownFire[4]; // x: fireHeat, y: firestormHeat, z: burnChar, w: smolderGlow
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

    // Procedural masonry, stone ashlar, clapboard siding & roof shingle texture detail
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

    float rGZ = length(vWorldPos.xz);
    vec3 toGZ = rGZ > 0.1 ? normalize(vec3(-vWorldPos.x, 0.0, -vWorldPos.z)) : vec3(1.0, 0.0, 0.0);
    float facing = clamp(dot(N, toGZ) * 0.5 + 0.5, 0.0, 1.0);
    float scorch = (1.0 - smoothstep(uScorchRadius * 0.45, max(uScorchRadius * 1.15, 2400.0), rGZ)) * uThermalDose * 0.52 * facing;
    albedo = mix(albedo, albedo * vec3(0.28, 0.23, 0.20), scorch);

    // Resolve local town burn & firestorm parameters
    vec4 townFire = vec4(0.0);
    for (int i = 0; i < 4; i++) {
      float dTown = length(vWorldPos.xz - uTownCenters[i]);
      if (dTown < 220.0) {
        float w = 1.0 - smoothstep(95.0, 215.0, dTown);
        townFire = max(townFire, uTownFire[i] * w);
      }
    }

    vec3 voxCell = floor(vWorldPos * 1.1);
    float charNoise = hash13(voxCell);
    float charPatch = clamp(townFire.z * (0.58 + 0.54 * charNoise), 0.0, 0.92);
    albedo = mix(albedo, albedo * vec3(0.11, 0.09, 0.08), charPatch);

    vec3 skyAmb = mix(vec3(0.14, 0.20, 0.34), vec3(0.22, 0.29, 0.43), uDawnProgress);
    vec3 lighting = mix(vec3(0.09, 0.075, 0.065), skyAmb, N.y * 0.5 + 0.5) * 1.45;
    vec3 dawnDir = normalize(vec3(0.92, 0.28, -0.28));
    lighting += vec3(1.0, 0.60, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.34, 0.62, uDawnProgress);

    float fireTot = clamp(townFire.x + townFire.y * 0.78, 0.0, 1.5);
    if (fireTot > 0.01) {
      float flicker = 0.76 + 0.24 * sin(uWallTime * 9.2 + vWorldPos.x * 0.16 + vWorldPos.z * 0.21)
        * cos(uWallTime * 5.4 + charNoise * 6.28);
      float wallBounce = mix(0.45, 1.0, clamp(1.0 - abs(N.y) * 0.55, 0.25, 1.0));
      lighting += vec3(1.0, 0.40, 0.08) * fireTot * flicker * wallBounce * 1.38;
    }

    if (uFlashIntensity > 0.001) {
      vec3 toB = uFireballPos - vWorldPos;
      float dB = length(toB);
      vec3 L = toB / max(dB, 0.001);
      float ndl = clamp(dot(N, L) * 0.92 + 0.14, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 14000.0, 1.38));
      float closeBoost = 1.0 + 1.8 / (1.0 + dB / 900.0);
      lighting += uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 3.05;
      lighting += vec3(0.54, 0.28, 0.88) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.68;
    }

    vec3 emberGlow = vec3(0.0);
    if (townFire.w > 0.01) {
      float coalMask = smoothstep(0.50, 0.90, charNoise) * smoothstep(-0.2, 1.4, vWorldPos.y);
      float pulse = 0.68 + 0.32 * sin(uWallTime * 2.5 + charNoise * 13.0);
      emberGlow = vec3(1.0, 0.25, 0.03) * coalMask * townFire.w * pulse * 1.35;
    }

    vec3 col = albedo * lighting + emberGlow + vec3(1.0, 0.88, 0.68) * ablateGlow;

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

type CoBreakMode = 'lift' | 'topple' | 'skid' | 'vanish' | 'car_react' | 'wall_collapse';

interface CoPiece {
  obj: THREE.Object3D;
  base: THREE.Vector3;
  baseQuat: THREE.Quaternion;
  tFail: number;
  minPsi: number;
  mode: CoBreakMode;
  outX: number;
  outZ: number;
  dist: number;
  lift: number;
  spin: number;
  axis: THREE.Vector3;
}

interface CoDebris {
  townIdx: number;
  origin: THREE.Vector3;
  vel: THREE.Vector3;
  rotAxis: THREE.Vector3;
  rotSpeed: number;
  scale: THREE.Vector3;
  color: THREE.Color;
  offsetS: number;
  minPsi: number;
}

interface CoTownRecord {
  id: string;
  root: THREE.Group;
  distanceM: number;
  arrivalS: number;
  peakPsi: number;
  outX: number;
  outZ: number;
  pieces: CoPiece[];
  lampHeads: THREE.Mesh[];
}

export interface ColoradoTownsSystem {
  group: THREE.Group;
  update: (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    townBurns?: RegionBurnSummary[]
  ) => void;
  setYield: (yieldKt: number) => void;
  dispose: () => void;
}

export function createColoradoTownsSystem(
  mapId: MapId = 'desert',
  initialYieldKt = YIELD_KT
): ColoradoTownsSystem {
  const group = new THREE.Group();
  group.name = 'ColoradoTowns';

  let activeYieldKt = initialYieldKt;

  const uniforms = {
    uWallTime: { value: 0 },
    uThermalDose: { value: 0 },
    uAblateRadius: { value: 0 },
    uScorchRadius: { value: 740 },
    uTownCenters: {
      value: [
        new THREE.Vector2(SITES.co_starkville.x, SITES.co_starkville.z),
        new THREE.Vector2(SITES.co_salida.x, SITES.co_salida.z),
        new THREE.Vector2(SITES.co_silverton.x, SITES.co_silverton.z),
        new THREE.Vector2(SITES.co_trinidad.x, SITES.co_trinidad.z),
      ],
    },
    uTownFire: {
      value: [
        new THREE.Vector4(0, 0, 0, 0),
        new THREE.Vector4(0, 0, 0, 0),
        new THREE.Vector4(0, 0, 0, 0),
        new THREE.Vector4(0, 0, 0, 0),
      ],
    },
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
    vertexShader: CO_TOWN_VERT,
    fragmentShader: CO_TOWN_FRAG,
    uniforms,
  });
  const lampMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0xffc985).multiplyScalar(1.55),
    toneMapped: false,
  });

  const townSpecs = [
    { site: SITES.co_starkville, variant: 0, signColor: 0x2f4d3b },
    { site: SITES.co_salida, variant: 1, signColor: 0x6b352c },
    { site: SITES.co_silverton, variant: 2, signColor: 0x3b485c },
    { site: SITES.co_trinidad, variant: 3, signColor: 0x5c4734 },
  ];

  const towns: CoTownRecord[] = [];
  const debrisList: CoDebris[] = [];
  const debrisPalette = [
    0x8e4234, 0xc8bda6, 0x3e4c46, 0x59423a, 0x9fbccb, 0x6e5c46, 0x4c5258, 0xb59c7c,
  ];

  const coBrick = [0x8e4234, 0x7d362a, 0x9c4c3d, 0x733328];
  const sandstone = [0xc8bda6, 0xb8ad97, 0xd1c7b2];
  const timber = [0xa88f6e, 0x967e5e, 0xb59c7a];
  const slateRoof = [0x3d4945, 0x333f3b, 0x485450];
  const rustRoof = [0x61443a, 0x523930, 0x6e4e43];

  for (let tIdx = 0; tIdx < townSpecs.length; tIdx++) {
    const spec = townSpecs[tIdx];
    const { site } = spec;
    const groundY = getTerrainHeight(site.x, site.z, mapId) + 0.14;
    const outX = site.x / site.distanceM;
    const outZ = site.z / site.distanceM;
    const rand = mulberry32(45000 + tIdx * 1973);
    let seed = 9100 + tIdx * 300;

    const root = new THREE.Group();
    root.name = `ColoradoTown_${site.id}`;
    root.position.set(site.x, groundY, site.z);
    group.add(root);

    const pieces: CoPiece[] = [];
    const lampHeads: THREE.Mesh[] = [];
    const staticVB = new VoxelBuilder(seed++);
    const glassVB = new VoxelBuilder(seed++);

    const pushPiece = (
      obj: THREE.Object3D,
      tFail: number,
      mode: CoBreakMode,
      dist: number,
      lift: number,
      spin: number,
      minPsi: number
    ) => {
      obj.updateMatrix();
      const ox = clamp(outX + (rand() - 0.5) * 0.25, -1, 1);
      const oz = clamp(outZ + (rand() - 0.5) * 0.25, -1, 1);
      const len = Math.max(0.01, Math.hypot(ox, oz));
      const nx = ox / len;
      const nz = oz / len;
      pieces.push({
        obj,
        base: obj.position.clone(),
        baseQuat: obj.quaternion.clone(),
        tFail,
        minPsi,
        mode,
        outX: nx,
        outZ: nz,
        dist,
        lift,
        spin,
        axis: new THREE.Vector3(-nz, 0, nx).normalize(),
      });
    };

    const addShell = (
      cx: number,
      cz: number,
      w: number,
      d: number,
      h: number,
      palette: number[],
      frontSign: 1 | -1,
      porch: boolean,
      wallCollapsePsi = 4.6
    ) => {
      const t = 0.58;
      // Permanent foundation slab & jagged low masonry sill remain after blast collapse
      staticVB.addCentered(cx, -0.35, cz, w + 0.8, 0.55, d + 0.8, 0x767067, 0.04);
      staticVB.addCentered(cx, 0.12, cz, w - 0.8, 0.20, d - 0.8, 0x564b3e, 0.05);
      const stubH = 0.72;
      staticVB.addVoxelWall(cx - w * 0.5, 0.18, cz - d * 0.5, w, stubH, t, 0.78, palette);
      staticVB.addVoxelWall(cx - w * 0.5, 0.18, cz + d * 0.5 - t, w, stubH, t, 0.78, palette);
      staticVB.addVoxelWall(cx - w * 0.5, 0.18, cz - d * 0.5 + t, t, stubH, d - t * 2, 0.78, palette);
      staticVB.addVoxelWall(cx + w * 0.5 - t, 0.18, cz - d * 0.5 + t, t, stubH, d - t * 2, 0.78, palette);
      staticVB.addCentered(cx - w * 0.16, 0.24, cz + d * 0.10, w * 0.24, 0.34, d * 0.20, palette[0], 0.07);

      // Breakable upper wall enclosure pivoted at sill height
      const wallVB = new VoxelBuilder(seed++);
      const uh = Math.max(1.2, h - stubH);
      wallVB.addVoxelWall(-w * 0.5, 0, -d * 0.5, w, uh, t, 0.78, palette);
      wallVB.addVoxelWall(-w * 0.5, 0, d * 0.5 - t, w, uh, t, 0.78, palette);
      wallVB.addVoxelWall(-w * 0.5, 0, -d * 0.5 + t, t, uh, d - t * 2, 0.78, palette);
      wallVB.addVoxelWall(w * 0.5 - t, 0, -d * 0.5 + t, t, uh, d - t * 2, 0.78, palette);

      const fz = frontSign * (d * 0.5 + 0.05);
      wallVB.addCentered(0, 0, fz, 1.35, Math.min(2.1, uh * 0.65), 0.28, 0x34281f, 0.03);

      // Dark recessed frames + breakable glass panes merged per town
      const wins = Math.max(2, Math.floor(w / 3.8));
      for (let i = 0; i < wins; i++) {
        const off = (i - (wins - 1) * 0.5) * 3.2;
        if (Math.abs(off) < 1.3) continue;
        wallVB.addCentered(off, h * 0.45 - stubH, fz, 1.3, 1.25, 0.18, 0x131920, 0.02);
        glassVB.addCentered(cx + off, 0.18 + h * 0.45, cz + fz + frontSign * 0.08, 1.18, 1.12, 0.12, 0xa2c1d1, 0.02);
        if (h > 6.5) {
          wallVB.addCentered(off, h * 0.78 - stubH, fz, 1.25, 1.15, 0.18, 0x131920, 0.02);
          glassVB.addCentered(cx + off, 0.18 + h * 0.78, cz + fz + frontSign * 0.08, 1.12, 1.04, 0.12, 0xa2c1d1, 0.02);
        }
      }
      const wallMesh = new THREE.Mesh(wallVB.build(), townMat);
      wallMesh.position.set(cx, 0.18 + stubH, cz);
      root.add(wallMesh);
      pushPiece(wallMesh, 0.62 + rand() * 0.28, 'wall_collapse', h * 0.44, 0, 0, wallCollapsePsi);

      if (porch) {
        const pz = cz + frontSign * (d * 0.5 + 1.45);
        staticVB.addCentered(cx, 0, pz, w - 0.8, 0.3, 2.8, 0x6a5743, 0.04);
        const porchVB = new VoxelBuilder(seed++);
        porchVB.addCentered(0, h - 0.63, 0, w - 0.4, 0.26, 3.0, slateRoof[0], 0.04);
        for (const px of [-w * 0.38, 0, w * 0.38]) {
          porchVB.addCentered(px, 0.12, frontSign * 1.2, 0.26, h - 0.78, 0.26, 0x574534, 0.03);
        }
        const porchMesh = new THREE.Mesh(porchVB.build(), townMat);
        porchMesh.position.set(cx, 0.18, pz);
        root.add(porchMesh);
        pushPiece(porchMesh, 0.22 + rand() * 0.15, 'topple', h * 0.45, 0, 0, Math.min(2.2, wallCollapsePsi * 0.55));
      }
    };

    const addRoof = (
      cx: number,
      cz: number,
      w: number,
      d: number,
      y: number,
      steps: number,
      palette: number[],
      tFail: number,
      minPsi: number
    ) => {
      const vb = new VoxelBuilder(seed++);
      for (let s = 0; s < steps; s++) {
        const f = s / steps;
        vb.addCentered(
          0,
          s * 0.38,
          0,
          w + 1.0 - f * 0.9,
          0.40,
          Math.max(0.8, (d + 1.2) * (1 - f * 0.84)),
          palette[s % palette.length],
          0.04
        );
      }
      const mesh = new THREE.Mesh(vb.build(), townMat);
      mesh.position.set(cx, y, cz);
      root.add(mesh);
      pushPiece(mesh, tFail, 'lift', 8 + rand() * 10, 4 + rand() * 5, (rand() - 0.5) * 2.4, minPsi);
    };

    const addChimney = (cx: number, cz: number, w: number, h: number, y: number, tFail: number, minPsi = 0.85) => {
      const vb = new VoxelBuilder(seed++);
      vb.addVoxelWall(-w * 0.5, 0, -w * 0.5, w, h, w, 0.48, coBrick);
      vb.addCentered(0, h, 0, w + 0.28, 0.28, w + 0.28, 0x5d554d, 0.03);
      const mesh = new THREE.Mesh(vb.build(), townMat);
      mesh.position.set(cx, y, cz);
      root.add(mesh);
      pushPiece(mesh, tFail, 'topple', h * 0.55, 0, 0, minPsi);
    };

    const addFalseFront = (
      cx: number,
      cz: number,
      w: number,
      h: number,
      frontSign: 1 | -1,
      palette: number[],
      tFail: number,
      minPsi: number
    ) => {
      const vb = new VoxelBuilder(seed++);
      vb.addVoxelWall(-w * 0.5, 0, -0.42, w, h, 0.84, 0.68, palette);
      vb.addCentered(0, h, 0, w + 0.6, 0.38, 1.15, 0x62584d, 0.03);
      const mesh = new THREE.Mesh(vb.build(), townMat);
      mesh.position.set(cx, 0.18, cz + frontSign * 0.15);
      root.add(mesh);
      pushPiece(mesh, tFail, 'topple', h * 0.52, 0, 0, minPsi);
    };

    const addSignBillboard = (cx: number, cz: number, w: number, h: number, tFail: number, minPsi = 0.42) => {
      const vb = new VoxelBuilder(seed++);
      vb.addCentered(-w * 0.34, 0, 0, 0.24, 3.4, 0.24, 0x5c4734, 0.03);
      vb.addCentered(w * 0.34, 0, 0, 0.24, 3.4, 0.24, 0x5c4734, 0.03);
      vb.addCentered(0, 2.8, 0, w, h, 0.22, spec.signColor, 0.03);
      vb.addCentered(0, 2.8, 0.13, w * 0.82, h * 0.26, 0.06, 0xe8dec8, 0.02);
      const mesh = new THREE.Mesh(vb.build(), townMat);
      mesh.position.set(cx, 0, cz);
      root.add(mesh);
      pushPiece(mesh, tFail, 'topple', 2.4, 0, 0, minPsi);
    };

    // Main Street paved road connector running East toward US-85 at x = -4000 (+170..+220 m east)
    staticVB.addCentered(42, -0.05, 0, 285, 0.22, 13.5, 0x2c3035, 0.03);
    staticVB.addCentered(0, -0.04, 34, 150, 0.20, 9.5, 0x5d5044, 0.04);
    staticVB.addCentered(0, -0.04, -36, 150, 0.20, 9.5, 0x5d5044, 0.04);

    // ---- NORTH BLOCK (z > 0, fronting south toward Main Street) ----
    // 1. Brick Hardware / Mercantile Building with false front
    addShell( -42, 18, 18, 11, 6.2, coBrick, -1, true);
    addFalseFront(-42, 12.1, 18.6, 8.6, -1, coBrick, 0.32, 1.35);
    addRoof(-42, 18, 18, 11, 6.55, 5, slateRoof, 0.28, 1.15);
    addChimney(-36, 21, 1.15, 3.2, 6.4, 0.50, 0.88);
    addSignBillboard(-42, 9.2, 4.4, 1.3, 0.14, 0.44);

    // 2. Two-story Sandstone Colorado Hotel & Assay Office
    addShell(-12, 19, 17, 11.5, 8.8, sandstone, -1, true);
    addRoof(-12, 19, 17, 11.5, 9.15, 5, rustRoof, 0.30, 1.25);
    addChimney(-6, 22, 1.2, 3.6, 9.0, 0.55, 0.92);
    addChimney(-17, 16, 1.1, 3.0, 9.0, 0.58, 0.92);

    // 3. County Courthouse / Town Hall with cupola & clock tower
    addShell(22, 20, 18, 12, 7.2, coBrick, -1, true);
    addRoof(22, 20, 18, 12, 7.55, 5, slateRoof, 0.34, 1.45);
    const towerVB = new VoxelBuilder(seed++);
    towerVB.addVoxelWall(-1.6, 0, -1.6, 3.2, 5.2, 3.2, 0.62, sandstone);
    towerVB.addCentered(0, 2.8, -1.66, 1.45, 1.45, 0.18, 0xeae0ca, 0.02);
    towerVB.addCentered(0, 5.2, 0, 3.8, 0.36, 3.8, 0x4b433b, 0.03);
    for (let s = 0; s < 4; s++) {
      towerVB.addCentered(0, 5.56 + s * 0.72, 0, 2.8 - s * 0.62, 0.72, 2.8 - s * 0.62, 0x3b4440, 0.03);
    }
    const courthouseTower = new THREE.Mesh(towerVB.build(), townMat);
    courthouseTower.position.set(22, 7.55, 16.5);
    root.add(courthouseTower);
    pushPiece(courthouseTower, 0.85, 'topple', 5.2, 0, 0, 2.1);

    // 4. Highway Service Station & Diner facing US-85 junction (+X edge)
    addShell(56, 16, 10.5, 8.5, 4.4, [0xc9beaa, 0xb8ad99], -1, false);
    staticVB.addCentered(56, 3.9, 9.2, 13.0, 0.36, 7.8, 0x485058, 0.04);
    for (const px of [51.0, 61.0]) {
      staticVB.addCentered(px, 0, 6.2, 0.34, 3.9, 0.34, 0x8e959c, 0.03);
      staticVB.addCentered(px, 0, 11.8, 0.34, 3.9, 0.34, 0x8e959c, 0.03);
      staticVB.addCentered(px, 0, 9.0, 0.75, 1.65, 0.55, 0xb33d32, 0.04);
    }
    addRoof(56, 16, 10.5, 8.5, 4.75, 4, rustRoof, 0.28, 1.05);
    addSignBillboard(68, 8.6, 4.8, 1.8, 0.12, 0.42); // Town Welcome Highway Sign!

    // ---- SOUTH BLOCK (z < 0, fronting north toward Main Street) ----
    // 5. Red Brick Colorado Schoolhouse with bell tower
    addShell(-40, -20, 16, 10, 5.4, coBrick, 1, true);
    addRoof(-40, -20, 16, 10, 5.75, 5, slateRoof, 0.30, 1.18);
    const bellVB = new VoxelBuilder(seed++);
    bellVB.addVoxelWall(-1.1, 0, -1.1, 2.2, 2.6, 2.2, 0.55, sandstone);
    bellVB.addCentered(0, 2.6, 0, 2.8, 0.32, 2.8, 0x3b4440, 0.03);
    bellVB.addCentered(0, 2.95, 0, 1.6, 1.1, 1.6, 0x4b5450, 0.03);
    const bell = new THREE.Mesh(bellVB.build(), townMat);
    bell.position.set(-40, 5.75, -18.5);
    root.add(bell);
    pushPiece(bell, 0.78, 'topple', 3.0, 0, 0, 1.75);

    // 6. Mountain Victorian Bungalows (3 pitched-roof timber residences, collapse at 3.2 psi)
    for (const [hx, hz, hw] of [
      [-14, -19, 11.5],
      [8, -19.5, 11],
      [30, -19.5, 12],
    ] as Array<[number, number, number]>) {
      addShell(hx, hz, hw, 8.5, 4.5, timber, 1, true, 3.2);
      addRoof(hx, hz, hw, 8.5, 4.85, 5, rustRoof, 0.25, 1.05);
      addChimney(hx + hw * 0.26, hz - 1.8, 1.0, 3.0, 4.7, 0.54, 0.85);
    }

    // 7. Mining Tipple Headframe & Grain/Ore Silos (iconic Colorado edge structure!)
    addShell(56, -24, 12, 9.5, 6.4, [0x786c5e, 0x6b6052], 1, false, 4.8);
    addRoof(56, -24, 12, 9.5, 6.75, 4, slateRoof, 0.32, 1.35);
    const tippleVB = new VoxelBuilder(seed++);
    for (const [lx, lz] of [[-2.4, -2.4], [2.4, -2.4], [-2.4, 2.4], [2.4, 2.4]] as Array<[number, number]>) {
      tippleVB.addVoxelLine(lx, 0, lz, lx * 0.45, 14.5, lz * 0.45, 0.42, 0x5c4734, 0.78);
    }
    tippleVB.addCentered(0, 14.5, 0, 3.2, 0.55, 3.2, 0x454a50, 0.03);
    tippleVB.addCylinder(0, 15.2, 0, 1.35, 0.65, 0.4, [0x3b4046], false);
    const tipple = new THREE.Mesh(tippleVB.build(), townMat);
    tipple.position.set(70, 0, -24);
    root.add(tipple);
    pushPiece(tipple, 1.25, 'topple', 7.5, 0, 0, 1.95);

    // 8. Second & Third Residential Blocks + Brick Bank + Livery Barn + West Block
    for (const [hx, hz, hw, hd, pal, psi] of [
      [-40, 39, 11, 8.2, sandstone, 4.2],
      [-10, 40, 12, 8.2, sandstone, 4.4],
      [22, 40, 11.5, 8.2, sandstone, 4.2],
      [-32, -41, 11.5, 8.2, timber, 3.1],
      [4, -41, 11, 8.2, timber, 3.1],
      [-68, 18, 12, 9, timber, 3.2],
      [-68, -20, 12, 9, timber, 3.2],
      [66, 36, 11.5, 8.5, timber, 3.3],
      [68, -8, 10.5, 8.2, timber, 3.1],
      [-16, -42, 10.5, 8, timber, 3.0],
    ] as Array<[number, number, number, number, number[], number]>) {
      addShell(hx, hz, hw, hd, 4.3, pal, hz > 0 ? -1 : 1, true, psi);
      addRoof(hx, hz, hw, hd, 4.65, 5, slateRoof, 0.24, 1.05);
      addChimney(hx - hw * 0.25, hz + (hz > 0 ? 1.8 : -1.8), 0.95, 2.8, 4.5, 0.52, 0.85);
    }

    // 9. Brick Bank & Post Office (NE avenue)
    addShell(52, 40, 13, 9, 5.8, coBrick, -1, true, 5.2);
    addRoof(52, 40, 13, 9, 6.15, 4, slateRoof, 0.30, 1.25);

    // 10. Livery Barn & Feed Mill (SE avenue)
    addShell(32, -41, 14, 9, 5.6, [0x7e3c30, 0x6f3429], 1, false, 3.0);
    addRoof(32, -41, 14, 9, 5.95, 5, rustRoof, 0.26, 1.05);

    // 11. Municipal Elevated Water Tower (collapses above 2.3 psi)
    const wtLegsVB = new VoxelBuilder(seed++);
    for (const [sx, sz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as Array<[number, number]>) {
      wtLegsVB.addVoxelLine(sx * 2.4, 0, sz * 2.4, sx * 1.7, 8.6, sz * 1.7, 0.34, 0x5c4734, 0.78);
    }
    const wtLegs = new THREE.Mesh(wtLegsVB.build(), townMat);
    wtLegs.position.set(-68, 0, -34);
    root.add(wtLegs);
    pushPiece(wtLegs, 1.15, 'topple', 4.5, 0, 0, 2.4);

    const wtTankVB = new VoxelBuilder(seed++);
    wtTankVB.addCylinder(0, 0, 0, 2.8, 4.2, 0.55, [0x8b765b, 0x7a664d, 0x978266], false);
    for (let s = 0; s < 5; s++) {
      wtTankVB.addCylinder(0, 4.2 + s * 0.48, 0, 3.0 * (1 - s * 0.18), 0.48, 0.5, [0x4a525a], false);
    }
    const wtTank = new THREE.Mesh(wtTankVB.build(), townMat);
    wtTank.position.set(-68, 8.7, -34);
    root.add(wtTank);
    pushPiece(wtTank, 1.35, 'lift', 11.0, 2.4, 1.3, 2.2);

    // 12. Colorado Town Rail Depot & Freight Siding (south edge)
    addShell(-34, -55, 15, 7.5, 4.2, [0x7c6a52, 0x6e5c46], 1, true, 3.4);
    addRoof(-34, -55, 15, 7.5, 4.55, 5, slateRoof, 0.25, 1.05);
    staticVB.addCentered(-10, 0, -63.5, 180, 0.26, 1.4, 0x5c4734, 0.03);
    staticVB.addCentered(-10, -0.16, -63.5, 180, 0.20, 4.4, 0x6b5c49, 0.04);
    for (const bx of [-22, -4] as number[]) {
      const boxVB = new VoxelBuilder(seed++);
      boxVB.addCentered(0, 0.62, 0, 12.5, 0.48, 3.2, 0x3b4046, 0.04);
      boxVB.addVoxelWall(-6.2, 1.1, -1.6, 12.4, 3.3, 3.2, 0.72, [0x6b4436, 0x5c3a2e]);
      boxVB.addCentered(0, 4.45, 0, 12.8, 0.34, 3.6, 0x4c5157, 0.04);
      const boxMesh = new THREE.Mesh(boxVB.build(), townMat);
      boxMesh.position.set(bx, 0, -63.5);
      root.add(boxMesh);
      pushPiece(boxMesh, 0.24, 'skid', 8 + rand() * 5, 0.8, (rand() - 0.5) * 0.6, 1.65);
    }

    // Main streetlamps
    for (let lx = -64; lx <= 66; lx += 26) {
      for (const lz of [-8.2, 8.2]) {
        staticVB.addCentered(lx, 0, lz, 0.30, 5.4, 0.30, 0x3b4046, 0.03);
        const head = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.50, 0.62), lampMat);
        head.position.set(lx, 5.7, lz);
        root.add(head);
        lampHeads.push(head);
      }
    }

    // Parked Colorado Town Vehicles (rock on suspension at ~0.38 psi, skid above 1.05 psi!)
    const addParkedCar = (cx: number, cz: number, bodyCol: number, yaw: number, tFail: number) => {
      const vb = new VoxelBuilder(seed++);
      for (const tx of [-0.98, 0.98]) {
        for (const tz of [-1.75, 1.75]) {
          vb.addCentered(tx, 0, tz, 0.34, 0.78, 0.78, 0x1a1c1f, 0.02);
        }
      }
      vb.addCentered(0, 0.48, 0, 1.92, 0.64, 5.0, bodyCol, 0.04);
      vb.addCentered(0, 1.10, -0.35, 1.74, 0.70, 2.45, bodyCol, 0.04);
      vb.addCentered(0, 1.25, -1.62, 1.50, 0.52, 0.16, 0x202b33, 0.02);
      const mesh = new THREE.Mesh(vb.build(), townMat);
      mesh.position.set(cx, 0, cz);
      mesh.rotation.y = yaw;
      root.add(mesh);
      pushPiece(mesh, tFail, 'car_react', 8 + rand() * 7, 1.0, (rand() - 0.5) * 2.4, 0.38);
    };
    addParkedCar(-28, 7.6, 0x2f3d52, 1.55, 0.12);
    addParkedCar(4, -7.6, 0x6b2f2c, -1.55, 0.14);
    addParkedCar(38, 7.6, 0x434f44, 1.58, 0.12);
    addParkedCar(52, 7.8, 0x5c4a38, 0.15, 0.15);
    addParkedCar(-48, -7.6, 0x3b444e, -1.54, 0.13);
    addParkedCar(20, 31.2, 0x4d5b49, 1.56, 0.15);

    // Diverse town pines, spruces & golden Rocky Mountain aspens
    for (const [tx, tz, sc, isAspen] of [
      [-60, 26, 1.2, false],
      [-58, -28, 1.1, true],
      [42, 34, 1.15, false],
      [42, -34, 1.2, true],
      [6, 32, 1.05, false],
      [-24, -32, 1.1, true],
      [-78, 8, 1.25, false],
      [76, 18, 1.15, true],
      [14, -32, 1.05, false],
      [-52, 48, 1.2, true],
    ] as Array<[number, number, number, boolean]>) {
      if (isAspen) {
        staticVB.addCentered(tx, 0, tz, 0.48 * sc, 5.4 * sc, 0.48 * sc, 0xb8b1a4, 0.05);
        staticVB.addSphere(tx, 6.6 * sc, tz, 2.9 * sc, 0.85, [0x92a142, 0x7a8f3b, 0xa8ad46, 0x6c8238], 0.06);
        staticVB.addSphere(tx + 1.3 * sc, 5.6 * sc, tz - 0.9 * sc, 2.0 * sc, 0.8, [0x92a142, 0xa8ad46], 0.06);
      } else {
        staticVB.addCentered(tx, 0, tz, 0.68 * sc, 5.8 * sc, 0.68 * sc, 0x4b3828, 0.05);
        for (let tier = 0; tier < 4; tier++) {
          staticVB.addCylinder(
            tx,
            (2.8 + tier * 1.9) * sc,
            tz,
            (2.9 - tier * 0.52) * sc,
            1.45 * sc,
            0.65,
            [0x263f27, 0x2e4a2e, 0x203520],
            false
          );
        }
      }
    }

    // Build merged static shell + merged breakable glass pane cluster
    const staticMesh = new THREE.Mesh(staticVB.build(), townMat);
    root.add(staticMesh);

    const glassMesh = new THREE.Mesh(glassVB.build(), townMat);
    root.add(glassMesh);
    // All glass windowpanes pop cleanly above 0.28 psi (so Trinidad at 86 km under 50 Mt ~0.53 psi shatters panes!)
    pushPiece(glassMesh, 0.02, 'vanish', 0, 0, 0, 0.28);

    // Pre-seed deterministic tumbling debris for this Colorado town
    const addDebris = (count: number, cy: number, offsetS: number, minPsi: number, spread: number) => {
      for (let i = 0; i < count; i++) {
        const ang = (rand() - 0.5) * 1.1;
        const cs = Math.cos(ang);
        const sn = Math.sin(ang);
        const dx = outX * cs - outZ * sn;
        const dz = outX * sn + outZ * cs;
        const spd = lerp(9, 34, rand());
        const sx = lerp(0.18, 0.85, rand());
        debrisList.push({
          townIdx: tIdx,
          origin: new THREE.Vector3((rand() - 0.5) * spread, cy + rand() * 3.5, (rand() - 0.5) * spread * 0.55),
          vel: new THREE.Vector3(dx * spd, lerp(2.0, 12.0, rand()), dz * spd),
          rotAxis: new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize(),
          rotSpeed: lerp(3.0, 14.0, rand()),
          scale: new THREE.Vector3(sx, sx * lerp(0.16, 0.55, rand()), sx * lerp(0.5, 1.4, rand())),
          color: new THREE.Color(debrisPalette[Math.floor(rand() * debrisPalette.length)]),
          offsetS: offsetS + rand() * 0.45,
          minPsi,
        });
      }
    };
    addDebris(95, 3.2, 0.02, 0.28, 120); // Light glass/shingle puff
    addDebris(145, 5.2, 0.30, 1.05, 130); // Roof/chimney/timber debris
    addDebris(120, 3.0, 0.68, 3.1, 130); // Structural brick & framing collapse rubble

    towns.push({
      id: site.id,
      root,
      distanceM: site.distanceM,
      arrivalS: getShockArrivalTime(site.distanceM, activeYieldKt),
      peakPsi: getPeakOverpressurePsi(site.distanceM, activeYieldKt),
      outX,
      outZ,
      pieces,
      lampHeads,
    });
  }

  // Shared debris InstancedMesh across all 4 Colorado towns
  const debrisGeo = new THREE.BoxGeometry(1, 1, 1);
  const debrisMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const debrisMesh = new THREE.InstancedMesh(debrisGeo, debrisMat, debrisList.length);
  debrisMesh.frustumCulled = false;
  debrisMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const _zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < debrisList.length; i++) {
    debrisMesh.setMatrixAt(i, _zeroMat);
    debrisMesh.setColorAt(i, debrisList[i].color);
  }
  debrisMesh.instanceMatrix.needsUpdate = true;
  if (debrisMesh.instanceColor) debrisMesh.instanceColor.needsUpdate = true;
  group.add(debrisMesh);

  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    for (let i = 0; i < towns.length; i++) {
      const tw = towns[i];
      tw.arrivalS = getShockArrivalTime(tw.distanceM, activeYieldKt);
      tw.peakPsi = getPeakOverpressurePsi(tw.distanceM, activeYieldKt);
    }
  };

  const _pos = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _scale = new THREE.Vector3();
  const _mat = new THREE.Matrix4();
  const _up = new THREE.Vector3(0, 1, 0);
  const _lit = new THREE.Color();

  const update = (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    townBurns?: RegionBurnSummary[]
  ) => {
    if (Math.abs(blast.yieldKt - activeYieldKt) > 1e-4) {
      setYield(blast.yieldKt);
    }

    const t = blast.t;
    const ablateR = blast.detonated && blast.yieldKt > 30 ? blast.earlyFireballRadius * 1.02 : 0;
    uniforms.uWallTime.value = wallTime;
    uniforms.uThermalDose.value = blast.thermalDose;
    uniforms.uAblateRadius.value = ablateR;
    uniforms.uScorchRadius.value = blast.scorchRadius;
    uniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    uniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    uniforms.uFlashIntensity.value = blast.flashIntensity;
    uniforms.uVioletGlow.value = blast.violetGlow;
    uniforms.uDawnProgress.value = dawnProgress;
    for (let i = 0; i < 4; i++) {
      const b = townBurns?.[i];
      uniforms.uTownFire.value[i].set(
        b?.fireHeat ?? 0,
        b?.firestormHeat ?? 0,
        b?.burnChar ?? 0,
        b?.smolderGlow ?? 0
      );
    }

    for (let ti = 0; ti < towns.length; ti++) {
      const tw = towns[ti];
      const engulfed = ablateR > tw.distanceM;
      const lampsAlive = !engulfed && (t < tw.arrivalS + 0.02 || tw.peakPsi < 0.35);
      for (const h of tw.lampHeads) h.visible = lampsAlive;

      for (let pi = 0; pi < tw.pieces.length; pi++) {
        const p = tw.pieces[pi];
        if (engulfed) {
          p.obj.visible = false;
          continue;
        }
        const dt = t - (tw.arrivalS + p.tFail);
        if (dt <= 0 || tw.peakPsi < p.minPsi) {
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
        const blastBoost = clamp(Math.sqrt(tw.peakPsi / 1.4), 0.72, 2.6);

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
        } else if (p.mode === 'car_react') {
          p.obj.scale.set(1, 1, 1);
          if (tw.peakPsi < 1.05) {
            // Barely damaged (e.g. 50 Mt at 86 km Trinidad ~0.53 psi): car rocks visibly on suspension!
            const rock = Math.exp(-dt * 1.8) * Math.sin(dt * 8.5) * 0.14;
            p.obj.position.set(p.base.x, p.base.y + Math.abs(rock) * 0.35, p.base.z);
            p.obj.quaternion.setFromAxisAngle(p.axis, rock).multiply(p.baseQuat);
          } else {
            const drag = (1 - Math.exp(-dt * 0.85)) / 0.85;
            const hop = Math.sin(Math.min(dt * 1.6, Math.PI)) * p.lift * Math.exp(-dt * 1.2);
            p.obj.position.set(
              p.base.x + p.outX * drag * p.dist * blastBoost,
              p.base.y + hop,
              p.base.z + p.outZ * drag * p.dist * blastBoost
            );
            p.obj.quaternion.setFromAxisAngle(p.axis, p.spin * drag * 2.0).multiply(p.baseQuat);
          }
        } else if (p.mode === 'lift') {
          p.obj.scale.set(1, 1, 1);
          const f = smoothstep(0, 1.6, dt);
          const arc = Math.sin(Math.min(f * 1.25, 1) * Math.PI) * p.lift * blastBoost - f * f * 2.6;
          p.obj.position.set(
            p.base.x + p.outX * f * p.dist * blastBoost,
            Math.max(0.35, p.base.y + arc),
            p.base.z + p.outZ * f * p.dist * blastBoost
          );
          p.obj.quaternion.setFromAxisAngle(p.axis, p.spin * f * 1.8).multiply(p.baseQuat);
        } else if (p.mode === 'skid') {
          p.obj.scale.set(1, 1, 1);
          const drag = (1 - Math.exp(-dt * 0.85)) / 0.85;
          const hop = Math.sin(Math.min(dt * 1.6, Math.PI)) * p.lift * Math.exp(-dt * 1.2);
          p.obj.position.set(
            p.base.x + p.outX * drag * p.dist * blastBoost,
            p.base.y + hop,
            p.base.z + p.outZ * drag * p.dist * blastBoost
          );
          p.obj.quaternion.setFromAxisAngle(p.axis, p.spin * drag * 1.6).multiply(p.baseQuat);
        } else {
          p.obj.scale.set(1, 1, 1);
          // topple
          const f = smoothstep(0, 1.05, dt);
          const bounce = Math.exp(-dt * 3.5) * Math.sin(dt * 10.5) * 0.07 * smoothstep(0.55, 0.95, dt);
          const ang = f * Math.PI * 0.475 - bounce;
          p.obj.quaternion.setFromAxisAngle(p.axis, ang).multiply(p.baseQuat);
          p.obj.position.set(
            p.base.x + p.outX * Math.sin(ang) * p.dist * 0.55,
            p.base.y + Math.sin(ang) * p.dist * 0.1,
            p.base.z + p.outZ * Math.sin(ang) * p.dist * 0.55
          );
        }
      }
    }

    // Shared Debris Ballistics across Colorado Towns
    const lit = clamp(0.42 + dawnProgress * 0.22 + blast.flashIntensity * 1.15, 0.35, 1.85);
    _lit.setRGB(
      lit * (0.85 + blast.flashRGB[0] * 0.25),
      lit * (0.85 + blast.flashRGB[1] * 0.22),
      lit * (0.9 + blast.flashRGB[2] * 0.18)
    );
    debrisMat.color.copy(_lit);

    let anyActive = false;
    for (let i = 0; i < debrisList.length; i++) {
      const d = debrisList[i];
      const tw = towns[d.townIdx];
      if (ablateR > tw.distanceM || tw.peakPsi < d.minPsi) {
        debrisMesh.setMatrixAt(i, _zeroMat);
        continue;
      }
      const age = t - (tw.arrivalS + d.offsetS);
      if (age <= 0 || age > 9.0) {
        debrisMesh.setMatrixAt(i, _zeroMat);
        continue;
      }
      anyActive = true;
      const debBoost = clamp(Math.sqrt(tw.peakPsi / 1.4), 0.55, 2.2);
      const dragT = (1 - Math.exp(-age * 0.55)) / 0.55;
      const px = tw.root.position.x + d.origin.x + d.vel.x * dragT * debBoost;
      const pz = tw.root.position.z + d.origin.z + d.vel.z * dragT * debBoost;
      let py = tw.root.position.y + d.origin.y + d.vel.y * age * debBoost - 4.905 * age * age;
      let spinning = true;
      if (py < tw.root.position.y + d.scale.y * 0.5) {
        py = tw.root.position.y + d.scale.y * 0.5;
        spinning = false;
      }
      const fadeOut = 1 - smoothstep(7.0, 9.0, age);
      _pos.set(px, py, pz);
      _quat.setFromAxisAngle(spinning ? d.rotAxis : _up, spinning ? d.rotSpeed * age : 1.1);
      _scale.copy(d.scale).multiplyScalar(fadeOut);
      _mat.compose(_pos, _quat, _scale);
      debrisMesh.setMatrixAt(i, _mat);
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
