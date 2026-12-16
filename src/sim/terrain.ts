import * as THREE from 'three';
import {
  BlastState,
  SITES,
  clamp,
  fbm2D,
  hash2,
  lerp,
  mulberry32,
  noise2D,
  smoothstep,
} from './physics';

const _tmpCol = new THREE.Color();

// Compute distance to a 2D line segment (for graded dirt access roads)
function distToSegment(
  px: number,
  pz: number,
  ax: number,
  az: number,
  bx: number,
  bz: number
): number {
  const vx = bx - ax;
  const vz = bz - az;
  const wx = px - ax;
  const wz = pz - az;
  const c1 = wx * vx + wz * vz;
  if (c1 <= 0) return Math.hypot(px - ax, pz - az);
  const c2 = vx * vx + vz * vz;
  if (c2 <= c1) return Math.hypot(px - bx, pz - bz);
  const t = c1 / c2;
  return Math.hypot(px - (ax + t * vx), pz - (az + t * vz));
}

/**
 * Returns [0..1] graded dirt road intensity at (x, z).
 */
export function getRoadMask(x: number, z: number): number {
  const dNS = distToSegment(x, z, 0, -9200, 0, 9220);
  const dW = distToSegment(x, z, -9200, 0, 0, 0);
  const dJumbo = distToSegment(x, z, 0, 0, SITES.jumbo.x, SITES.jumbo.z);
  const dSheds = distToSegment(x, z, 0, 0, SITES.sheds.x, SITES.sheds.z);
  const dRanch = distToSegment(
    x,
    z,
    SITES.sheds.x,
    SITES.sheds.z,
    SITES.ranch.x,
    SITES.ranch.z
  );
  const dRanchMain = distToSegment(x, z, 0, 2900, SITES.ranch.x, SITES.ranch.z);
  const dCamp = distToSegment(x, z, 0, 4600, -120, 4600);
  const dEast = distToSegment(x, z, 0, 0, 1580, -320);
  const dTown = distToSegment(x, z, 0, 0, SITES.town.x, SITES.town.z);
  const d = Math.min(dNS, dW, dJumbo, dSheds, dRanch, dRanchMain, dCamp, dEast, dTown);
  return 1.0 - smoothstep(4.2, 8.8, d);
}

/**
 * Returns [0..1] winding dry arroyo wash mask.
 */
function getArroyoMask(x: number, z: number): number {
  const warp = (fbm2D(x * 0.00055 + 11.3, z * 0.00055 - 4.7, 3) - 0.5) * 900;
  const band = Math.abs(((z + warp + 1800) % 4200 + 4200) % 4200 - 2100);
  const distFromGZ = Math.hypot(x, z);
  const protect = smoothstep(320, 950, distFromGZ);
  return (1.0 - smoothstep(22, 78, band)) * protect;
}

/**
 * Raw continuous elevation of the Jornada del Muerto basin & Oscura Mountains (meters).
 */
export function getContinuousTerrainHeight(x: number, z: number): number {
  const r = Math.hypot(x, z);

  // Subtle basin undulations
  const nBroad = (fbm2D(x * 0.00018 + 3.1, z * 0.00018 + 7.4, 4) - 0.5) * 28.0;
  const nMid = (fbm2D(x * 0.0009 - 5.2, z * 0.0009 + 2.8, 3) - 0.5) * 4.5;
  const nFine = (noise2D(x * 0.0065 + 1.7, z * 0.0065 - 8.3) - 0.5) * 0.85;

  // Flat alkali basin around Ground Zero & inner test zone
  const basinFlat = smoothstep(260, 2200, r);
  let h = (nBroad + nMid) * basinFlat + nFine * smoothstep(55, 220, r);

  // Gentle dip for arroyo washes
  h -= getArroyoMask(x, z) * 2.4;

  // Gentle rise moving south toward S-10000 and east toward foothills
  h += smoothstep(4500, 11000, z) * 14.0;

  // Dramatic stepped eastern Oscura Mountains escarpment (starts ~8.5 km east, peaks ~1,220 m)
  const ridgeWarp = (fbm2D(z * 0.00022 + 19.0, 2.3, 4) - 0.5) * 3400;
  const oscuraX = x - (9400 + ridgeWarp);
  if (oscuraX > -2400) {
    const t = clamp((oscuraX + 2400) / 7200, 0, 1.5);
    const scarp = Math.pow(clamp(t, 0, 1), 1.65) * 1040;
    const mesaDetail = (fbm2D(x * 0.00038 + 4.1, z * 0.00038 - 1.9, 5) - 0.42) * 520;
    const peakBoost =
      Math.exp(-Math.pow((z + 1800) / 5200, 2)) * 290 +
      Math.exp(-Math.pow((z - 6800) / 4800, 2)) * 210;
    // Stratified mesa bench quantization
    const rawMtn = Math.max(0, (scarp + peakBoost + mesaDetail) * smoothstep(-2400, 1200, oscuraX));
    const strata = Math.floor(rawMtn / 78) * 78 + smoothstep(0, 78, rawMtn % 78) * 42;
    h += lerp(rawMtn, strata, 0.55);
  }

  // Far San Andres foothills and a second sawtooth spine west of the test site.
  // Keep W-10000 in the flat basin: the first rise begins beyond 10 km.
  if (x < -9400) {
    const wanderingFront = (noise2D(z * 0.00027 + 13.7, 2.4) - 0.5) * 1700;
    const depth = -x - 10300 + wanderingFront;
    if (depth > 0) {
      const foothill = smoothstep(0, 4800, depth);
      const spine = smoothstep(2400, 10600, depth);
      const peakNoise = fbm2D(z * 0.00058 + 7.2, x * 0.00021 - 3.6, 4);
      const sawtooth = Math.abs(Math.sin(z * 0.00049 + peakNoise * 3.2));
      const serration = Math.pow(sawtooth, 2.2) * 380;
      h += foothill * (230 + peakNoise * 440) + spine * (350 + serration + peakNoise * 350);
    }
  }

  // Northward stepped mesas with broken cliff faces and darker secondary peaks.
  if (z < -9700) {
    const wanderingFront = (noise2D(x * 0.00025 - 6.1, 8.8) - 0.5) * 2000;
    const depth = -z - 10800 + wanderingFront;
    if (depth > 0) {
      const mesa = smoothstep(0, 5200, depth);
      const farSpine = smoothstep(3300, 11500, depth);
      const ridge = fbm2D(x * 0.00041 - 12.0, z * 0.00017 + 5.8, 4);
      const butte = Math.pow(Math.max(0, Math.sin(x * 0.00075 + ridge * 2.8)), 2.0);
      const rawMesa = mesa * (210 + ridge * 530) + farSpine * (200 + butte * 480);
      h += lerp(rawMesa, Math.floor(rawMesa / 82) * 82 + (rawMesa % 82) * 0.46, 0.46);
    }
  }

  // Southern distant basin rim; its broad foothills frame the S-10000 view.
  if (z > 11000) {
    const wanderingFront = (noise2D(x * 0.00024 + 2.7, -9.1) - 0.5) * 1500;
    const depth = z - 12200 + wanderingFront;
    if (depth > 0) {
      const foothill = smoothstep(0, 5500, depth);
      const distant = smoothstep(3400, 12000, depth);
      const ridge = fbm2D(x * 0.00039 + 4.8, z * 0.00025 + 11.0, 4);
      h += foothill * (180 + ridge * 420) + distant * (140 + ridge * 520);
    }
  }

  // Flatten clean foundation pads aligned to exact host ring yStep multiples so no outer ring overlaps a structure
  const flattenSites: Array<[number, number, number, number, number]> = [
    [0, 0, 125, 220, 0.0],
    [SITES.jumbo.x, SITES.jumbo.z, 72, 145, 0.5], // Ring 1 yStep = 0.5
    [SITES.sheds.x, SITES.sheds.z, 84, 165, 0.0], // Ring 2 yStep = 1.5
    [SITES.ranch.x, SITES.ranch.z, 92, 175, 3.0], // Ring 2 yStep = 1.5
    [SITES.s10000.x, SITES.s10000.z, 150, 260, 12.0], // Ring 3 yStep = 4.0
    [SITES.w10000.x, SITES.w10000.z, 120, 220, 4.0], // Ring 3 yStep = 4.0
    [SITES.n10000.x, SITES.n10000.z, 120, 220, 4.0], // Ring 3 yStep = 4.0
    [-120, 4600, 90, 175, 4.0], // Mid-range Relay Camp (Ring 3 yStep = 4.0)
    [1580, -320, 62, 135, 0.0], // East-1600 camera outpost (Ring 2 yStep = 1.5)
    [0, -800, 58, 125, 0.0], // North-800 instrument shack (Ring 1 yStep = 0.5)
    [SITES.town.x, SITES.town.z, 125, 225, 1.5], // Engle Junction township (Ring 2 yStep = 1.5)
  ];
  for (let i = 0; i < flattenSites.length; i++) {
    const [sx, sz, rIn, rOut, targetH] = flattenSites[i];
    const d = Math.hypot(x - sx, z - sz);
    if (d < rOut) {
      const f = smoothstep(rIn, rOut, d);
      h = lerp(targetH, h, f);
    }
  }

  return h;
}

/**
 * Quantized terrain height used to place structures and cameras consistently on the desert floor.
 */
export function getTerrainHeight(x: number, z: number): number {
  const h = getContinuousTerrainHeight(x, z);
  const r = Math.hypot(x, z);
  if (r < 240) return Math.round(h / 0.25) * 0.25;
  return Math.round(h / 0.5) * 0.5;
}

// Curated pre-dawn damp Chihuahuan desert microvoxel palette
const PAL_SAND = [0xb39d84, 0xa8927a, 0xbcab95, 0x9c866e, 0xb09980];
const PAL_SIENNA = [0x8d6c56, 0x7e5f4b, 0x99765e, 0x856651];
const PAL_ALKALI = [0xc2b29e, 0xb8a691, 0xcabaa7];
const PAL_ROAD = [0x6e5c4d, 0x796656, 0x655447];
const PAL_ARROYO = [0x6b5849, 0x766151, 0x625042];
const PAL_MTN_STRATA = [0x76645a, 0x897365, 0x625652, 0x9a8474, 0x554c4a, 0x7e6859];

function pickDesertColor(x: number, z: number, h: number, ix: number, iz: number): number {
  const jitterHash = hash2(ix * 13 + 7, iz * 17 - 11);

  // Oscura Mountains stratified limestone & sandstone
  if (h > 48) {
    const stratumIdx = Math.floor((h + (noise2D(x * 0.001, z * 0.001) - 0.5) * 45) / 56);
    const base = PAL_MTN_STRATA[((stratumIdx % PAL_MTN_STRATA.length) + PAL_MTN_STRATA.length) % PAL_MTN_STRATA.length];
    return base;
  }

  // Graded dirt access roads
  const road = getRoadMask(x, z);
  if (road > 0.45) {
    return PAL_ROAD[Math.floor(jitterHash * PAL_ROAD.length)];
  }

  // Ground Zero cleared compacted caliche apron
  const r = Math.hypot(x, z);
  if (r < 52) {
    return jitterHash > 0.5 ? 0x92806d : 0x887664;
  }

  // Dry arroyo dark silt
  if (getArroyoMask(x, z) > 0.38) {
    return PAL_ARROYO[Math.floor(jitterHash * PAL_ARROYO.length)];
  }

  // Patchy damp sienna vs pale alkali gypsum flats
  const soil = fbm2D(x * 0.0014 + 6.2, z * 0.0014 - 3.9, 3);
  if (soil > 0.61) {
    return PAL_ALKALI[Math.floor(jitterHash * PAL_ALKALI.length)];
  }
  if (soil < 0.42) {
    return PAL_SIENNA[Math.floor(jitterHash * PAL_SIENNA.length)];
  }
  return PAL_SAND[Math.floor(jitterHash * PAL_SAND.length)];
}

/**
 * Builds a single culled stepped microvoxel column terrain patch/ring covering
 * [cx - outerHalf, cx + outerHalf] skipping strictly inside |dx|<innerHalf && |dz|<innerHalf.
 */
function buildVoxelTerrainPatch(
  cx: number,
  cz: number,
  outerHalf: number,
  innerHalf: number,
  cellSize: number,
  yStep: number,
  skirtDrop: number,
  yOffset = 0,
  edgeFade = false
): THREE.BufferGeometry {
  const n = Math.round((outerHalf * 2) / cellSize);
  const heights = new Float32Array(n * n);
  const active = new Uint8Array(n * n);
  const startX = cx - outerHalf;
  const startZ = cz - outerHalf;

  let activeCount = 0;
  for (let iz = 0; iz < n; iz++) {
    const wz = startZ + (iz + 0.5) * cellSize;
    for (let ix = 0; ix < n; ix++) {
      const wx = startX + (ix + 0.5) * cellSize;
      const idx = iz * n + ix;
      if (innerHalf > 0 && Math.abs(wx - cx) < innerHalf - cellSize * 0.15 && Math.abs(wz - cz) < innerHalf - cellSize * 0.15) {
        active[idx] = 0;
        heights[idx] = -9999;
        continue;
      }
      active[idx] = 1;
      activeCount++;
      const rawH = getContinuousTerrainHeight(wx, wz);
      let qh = Math.round(rawH / yStep) * yStep + yOffset;
      if (edgeFade) {
        const edgeDist = Math.min(
          outerHalf - Math.abs(wx - cx),
          outerHalf - Math.abs(wz - cz)
        );
        if (edgeDist < cellSize * 2) {
          qh -= (1 - edgeDist / (cellSize * 2)) * 0.18;
        }
      }
      heights[idx] = qh;
    }
  }

  // Exact worst-case 5 faces per column (1 top + 4 sides) prevents any overflow
  const maxQuads = activeCount * 5;
  const positions = new Float32Array(maxQuads * 4 * 3);
  const normals = new Float32Array(maxQuads * 4 * 3);
  const colors = new Float32Array(maxQuads * 4 * 3);
  const indices = new Uint32Array(maxQuads * 6);

  let vCursor = 0;
  let iCursor = 0;

  const pushQuad = (
    x0: number, y0: number, z0: number,
    x1: number, y1: number, z1: number,
    x2: number, y2: number, z2: number,
    x3: number, y3: number, z3: number,
    nx: number, ny: number, nz: number,
    r: number, g: number, b: number
  ) => {
    const vBase = vCursor;
    let p = vBase * 3;
    positions[p] = x0; positions[p + 1] = y0; positions[p + 2] = z0;
    positions[p + 3] = x1; positions[p + 4] = y1; positions[p + 5] = z1;
    positions[p + 6] = x2; positions[p + 7] = y2; positions[p + 8] = z2;
    positions[p + 9] = x3; positions[p + 10] = y3; positions[p + 11] = z3;

    normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
    normals[p + 3] = nx; normals[p + 4] = ny; normals[p + 5] = nz;
    normals[p + 6] = nx; normals[p + 7] = ny; normals[p + 8] = nz;
    normals[p + 9] = nx; normals[p + 10] = ny; normals[p + 11] = nz;

    colors[p] = r; colors[p + 1] = g; colors[p + 2] = b;
    colors[p + 3] = r; colors[p + 4] = g; colors[p + 5] = b;
    colors[p + 6] = r; colors[p + 7] = g; colors[p + 8] = b;
    colors[p + 9] = r; colors[p + 10] = g; colors[p + 11] = b;

    indices[iCursor] = vBase;
    indices[iCursor + 1] = vBase + 1;
    indices[iCursor + 2] = vBase + 2;
    indices[iCursor + 3] = vBase;
    indices[iCursor + 4] = vBase + 2;
    indices[iCursor + 5] = vBase + 3;

    vCursor += 4;
    iCursor += 6;
  };

  for (let iz = 0; iz < n; iz++) {
    const z0 = startZ + iz * cellSize;
    const z1 = z0 + cellSize;
    const wz = z0 + cellSize * 0.5;
    for (let ix = 0; ix < n; ix++) {
      const idx = iz * n + ix;
      if (!active[idx]) continue;

      const x0 = startX + ix * cellSize;
      const x1 = x0 + cellSize;
      const wx = x0 + cellSize * 0.5;
      const h = heights[idx];

      const hex = pickDesertColor(wx, wz, h, ix, iz);
      _tmpCol.setHex(hex);
      const j = (hash2(ix + 101, iz - 53) - 0.5) * 0.075;
      const r = clamp(_tmpCol.r + j, 0.02, 1.0);
      const g = clamp(_tmpCol.g + j * 0.92, 0.02, 1.0);
      const b = clamp(_tmpCol.b + j * 0.85, 0.02, 1.0);

      // Top face (+Y)
      pushQuad(x0, h, z1, x1, h, z1, x1, h, z0, x0, h, z0, 0, 1, 0, r, g, b);

      // Expose side skirts wherever neighbor is lower or missing
      const sR = r * 0.78;
      const sG = g * 0.74;
      const sB = b * 0.72;

      // +X
      const nhPX = ix + 1 < n && active[idx + 1] ? heights[idx + 1] : h - skirtDrop;
      if (nhPX < h - 0.001) {
        pushQuad(x1, nhPX, z1, x1, nhPX, z0, x1, h, z0, x1, h, z1, 1, 0, 0, sR * 1.08, sG * 1.06, sB * 1.02);
      }
      // -X
      const nhNX = ix - 1 >= 0 && active[idx - 1] ? heights[idx - 1] : h - skirtDrop;
      if (nhNX < h - 0.001) {
        pushQuad(x0, nhNX, z0, x0, nhNX, z1, x0, h, z1, x0, h, z0, -1, 0, 0, sR * 0.94, sG * 0.92, sB * 0.94);
      }
      // +Z
      const nhPZ = iz + 1 < n && active[idx + n] ? heights[idx + n] : h - skirtDrop;
      if (nhPZ < h - 0.001) {
        pushQuad(x0, nhPZ, z1, x1, nhPZ, z1, x1, h, z1, x0, h, z1, 0, 0, 1, sR * 1.0, sG * 0.98, sB * 0.96);
      }
      // -Z
      const nhNZ = iz - 1 >= 0 && active[idx - n] ? heights[idx - n] : h - skirtDrop;
      if (nhNZ < h - 0.001) {
        pushQuad(x1, nhNZ, z0, x0, nhNZ, z0, x0, h, z0, x1, h, z0, 0, 0, -1, sR * 0.88, sG * 0.88, sB * 0.92);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions.slice(0, vCursor * 3), 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals.slice(0, vCursor * 3), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors.slice(0, vCursor * 3), 3));
  geo.setIndex(new THREE.BufferAttribute(indices.slice(0, iCursor), 1));
  geo.computeBoundingSphere();
  return geo;
}

const TERRAIN_VERT = /* glsl */ `
  attribute vec3 color;
  uniform float uCraterProgress;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  void main() {
    vColor = color;
    vNormal = normal;
    vec4 wp = modelMatrix * vec4(position, 1.0);

    // Dynamic quantized shallow saucer crater at Ground Zero (r ~ 175 m, depth ~ 3.0 m)
    float r = length(wp.xz);
    if (uCraterProgress > 0.001 && r < 235.0) {
      float u = clamp(r / 172.0, 0.0, 1.0);
      float bowl = -3.2 * pow(max(0.0001, 1.0 - u * u), 1.85);
      float rimQ = (r - 172.0) / 28.0;
      float rim = 1.05 * exp(-(rimQ * rimQ));
      float j = (hash21(floor(wp.xz * 0.45)) - 0.5) * 0.45 * (1.0 - u);
      float disp = (bowl + rim + j) * uCraterProgress;
      // Preserve crisp voxel height quantization
      wp.y += floor(disp * 2.85 + 0.5) / 2.85;
    }

    vWorldPos = wp.xyz;
    vec4 mvPos = viewMatrix * wp;
    vDist = -mvPos.z;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const TERRAIN_FRAG = /* glsl */ `
  uniform float uTime;
  uniform float uCraterProgress;
  uniform float uTrinititeHeat;
  uniform float uThermalDose;
  uniform float uShockRadius;
  uniform float uShockAlpha;
  uniform float uFloodlightsOn;
  uniform float uDawnProgress;

  uniform vec3 uFireballPos;
  uniform vec3 uFireballColor;
  uniform float uFlashIntensity;
  uniform float uVioletGlow;

  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;
  uniform vec3 uFogZenith;

  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  void main() {
    vec3 N = normalize(vNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);
    float rGZ = length(vWorldPos.xz);

    // Subtle crisp microvoxel surface speckle so close-up ground stays richly tactile
    float microFade = 1.0 - smoothstep(140.0, 950.0, vDist);
    float speck = (hash21(floor(vWorldPos.xz * 1.4 + vWorldPos.y * 0.5)) - 0.5) * 0.11 * microFade;
    vec3 albedo = max(vec3(0.02), vColor + speck);

    // Subtle tire-rut detail along graded access road near GZ / S-10000
    if (microFade > 0.05) {
      float rutX = abs(abs(vWorldPos.x) - 1.45);
      float rutZ = abs(abs(vWorldPos.z) - 1.45);
      float rut = (1.0 - smoothstep(0.18, 0.45, min(rutX, rutZ))) * microFade * 0.18;
      if (abs(vWorldPos.x) < 4.5 || abs(vWorldPos.z) < 4.5) {
        albedo *= (1.0 - rut);
      }
    }

    vec3 emissive = vec3(0.0);
    float specStrength = 0.04;
    float specPower = 18.0;

    // Ground Zero crater, scorch ring & Trinitite jade glass
    if (uThermalDose > 0.001) {
      float cellNoise = hash21(floor(vWorldPos.xz * 0.65));
      float macroNoise = vnoise(vWorldPos.xz * 0.035);
      float effectiveR = rGZ + (macroNoise - 0.5) * 42.0;

      // Outer bleached ash halo (240 m - 720 m)
      float bleach = (1.0 - smoothstep(260.0, 740.0, effectiveR)) * uThermalDose * 0.34;
      albedo = mix(albedo, vec3(0.56, 0.53, 0.48), bleach);

      // Inner charred black-slag collar (135 m - 290 m)
      float charMask = (1.0 - smoothstep(160.0, 310.0, effectiveR)) * uThermalDose;
      vec3 charCol = mix(vec3(0.07, 0.06, 0.055), vec3(0.16, 0.13, 0.11), cellNoise);
      albedo = mix(albedo, charCol, charMask * 0.88);

      // Jade-green glazed Trinitite core (r < 162 m)
      float trinMask = (1.0 - smoothstep(105.0, 168.0, effectiveR)) * uCraterProgress;
      if (trinMask > 0.001) {
        vec3 trinJade = mix(vec3(0.19, 0.34, 0.21), vec3(0.46, 0.61, 0.42), cellNoise);
        trinJade = mix(trinJade, vec3(0.11, 0.15, 0.12), smoothstep(0.72, 0.95, macroNoise));
        albedo = mix(albedo, trinJade, trinMask * 0.92);
        specStrength = mix(specStrength, 0.58, trinMask);
        specPower = mix(specPower, 56.0, trinMask);

        // Molten glowing glass phase cooling into dark cracks then cool jade
        float crack = smoothstep(0.28, 0.85, macroNoise + (cellNoise - 0.5) * 0.35);
        float heat = uTrinititeHeat * trinMask * (0.45 + 0.55 * crack);
        vec3 moltenCol = mix(vec3(0.95, 0.16, 0.02), vec3(1.0, 0.72, 0.24), clamp(heat * 1.4, 0.0, 1.0));
        moltenCol = mix(moltenCol, vec3(1.28, 1.22, 1.08), smoothstep(0.72, 1.0, heat));
        emissive += moltenCol * pow(max(0.0001, heat), 1.35) * 2.4;
      }
    }

    // Travelling radial Mach-stem shockwave ring across the desert floor
    if (uShockAlpha > 0.001 && uShockRadius > 20.0) {
      float bandWidth = max(14.0, uShockRadius * 0.028);
      float dShock = rGZ - uShockRadius;
      float shockQ = dShock / (bandWidth * 0.38);
      float frontRing = exp(-(shockQ * shockQ));
      float dustWake = smoothstep(-bandWidth * 5.2, -bandWidth * 0.4, dShock) *
                       (1.0 - smoothstep(-bandWidth * 0.2, bandWidth * 0.45, dShock));
      float dustNoise = 0.65 + 0.35 * vnoise(vWorldPos.xz * 0.045);
      albedo = mix(albedo, vec3(0.72, 0.63, 0.54), dustWake * uShockAlpha * 0.72 * dustNoise);
      albedo = mix(albedo, vec3(0.96, 0.94, 0.91), frontRing * uShockAlpha * 0.65);
      emissive += vec3(0.42, 0.44, 0.48) * frontRing * uShockAlpha * 0.48;
    }

    // ---- LIGHTING ----
    // 1. Pre-dawn cool hemisphere ambient
    vec3 skyAmb = mix(vec3(0.11, 0.16, 0.27), vec3(0.18, 0.24, 0.36), uDawnProgress);
    vec3 gndAmb = vec3(0.08, 0.065, 0.055);
    vec3 lighting = mix(gndAmb, skyAmb, N.y * 0.5 + 0.5) * 1.35;

    // 2. Soft rising eastern dawn directional light (+X, low angle behind Oscura Mtns)
    vec3 dawnDir = normalize(vec3(0.92, 0.26, -0.28));
    float dawnNdotL = max(0.0, dot(N, dawnDir));
    vec3 dawnCol = mix(vec3(0.95, 0.52, 0.30), vec3(1.0, 0.68, 0.44), uDawnProgress);
    lighting += dawnCol * dawnNdotL * mix(0.28, 0.52, uDawnProgress);

    // 3. Blazing radial nuclear blast illumination (illuminates entire desert & Oscura west cliffs!)
    if (uFlashIntensity > 0.001) {
      vec3 toBlast = uFireballPos - vWorldPos;
      float distBlast = length(toBlast);
      vec3 L = toBlast / max(distBlast, 0.001);
      // Slight grazing lift so horizontal sand catches intense dramatic flash brightness
      float ndl = clamp(dot(N, L) * 0.82 + 0.24 * max(0.0, N.y), 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, distBlast) / 4800.0, 1.45));
      float closeBoost = 1.0 + 2.05 / (1.0 + distBlast / 650.0);
      vec3 blastLight = uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 2.85;

      // Subtle violet ionized-air scatter tint
      blastLight += vec3(0.52, 0.26, 0.82) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.72;

      // Specular glint on glassy Trinitite & damp alkali
      vec3 H = normalize(L + V);
      float spec = pow(max(0.0001, dot(N, H)), specPower) * specStrength * uFlashIntensity * atten * 1.95;

      lighting += blastLight;
      emissive += uFireballColor * spec;
    }

    // 4. Local warm tungsten floodlight pools around Ground Zero Shot Tower (pre-detonation)
    if (uFloodlightsOn > 0.01) {
      if (rGZ < 130.0) {
        float pool = exp(-pow(max(0.0001, rGZ) / 44.0, 1.75)) * uFloodlightsOn;
        float coreQ = rGZ / 18.0;
        float corePool = exp(-(coreQ * coreQ)) * uFloodlightsOn;
        lighting += vec3(1.15, 0.78, 0.42) * (pool * 0.95 + corePool * 1.15) * (0.4 + 0.6 * max(0.0, N.y));
        // Soft ground-contact AO shadow directly beneath the 4 tower legs
        float towerAO = exp(-pow(max(0.0001, rGZ) / 5.2, 2.4)) * 0.35;
        lighting *= (1.0 - towerAO);
      }
    }

    // 5. Subtle warm lantern/headlight pools at Jumbo, McDonald Ranch, and S-10000
    float dS10 = length(vWorldPos.xz - vec2(0.0, 9144.0));
    if (dS10 < 75.0) {
      float p = exp(-pow(max(0.0001, dS10) / 28.0, 1.8));
      lighting += vec3(0.95, 0.66, 0.34) * p * 0.65;
    }
    float dRanch = length(vWorldPos.xz - vec2(1420.0, 2888.0));
    if (dRanch < 55.0) {
      float p = exp(-pow(max(0.0001, dRanch) / 22.0, 1.8));
      lighting += vec3(0.95, 0.62, 0.28) * p * 0.42;
    }
    float dJumbo = length(vWorldPos.xz - vec2(-518.0, -518.0));
    if (dJumbo < 50.0) {
      float p = exp(-pow(max(0.0001, dJumbo) / 20.0, 1.8));
      lighting += vec3(0.95, 0.68, 0.36) * p * 0.48 * (1.0 - smoothstep(0.95, 1.15, uTime));
    }

    vec3 col = albedo * lighting + emissive;

    // 6. Directional atmospheric aerial perspective matching the dynamic sky dome
    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    float eastFactor = smoothstep(-0.35, 0.85, viewDir.x);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, eastFactor);
    float heightAtten = exp(-max(0.0, vWorldPos.y) / 3800.0);
    float fogAmount = 1.0 - exp(-pow(max(0.0001, vDist) / 22500.0, 1.48) * (0.45 + 0.55 * heightAtten));
    fogAmount = clamp(fogAmount, 0.0, 0.92);
    col = mix(col, fogCol, fogAmount);

    gl_FragColor = vec4(col, 1.0);
  }
`;

export interface TerrainSystem {
  group: THREE.Group;
  update: (
    blast: BlastState,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color
  ) => void;
}

export function createTerrainSystem(): TerrainSystem {
  const group = new THREE.Group();
  group.name = 'DesertTerrain';

  const uniforms = {
    uTime: { value: -3.0 },
    uCraterProgress: { value: 0 },
    uTrinititeHeat: { value: 0 },
    uThermalDose: { value: 0 },
    uShockRadius: { value: 0 },
    uShockAlpha: { value: 0 },
    uFloodlightsOn: { value: 1 },
    uDawnProgress: { value: 0 },
    uFireballPos: { value: new THREE.Vector3(0, 29, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
    uFogZenith: { value: new THREE.Color(0x0c1324) },
  };

  const material = new THREE.ShaderMaterial({
    vertexShader: TERRAIN_VERT,
    fragmentShader: TERRAIN_FRAG,
    uniforms,
    side: THREE.FrontSide,
  });

  // 5 concentric stepped microvoxel rings covering 52 km x 52 km
  const rings: Array<[number, number, number, number, number]> = [
    // outerHalf, innerHalf, cellSize, yStep, skirtDrop
    [220, 0, 2.5, 0.25, 4.0],
    [1100, 220, 11.0, 0.5, 6.0],
    [3800, 1100, 36.0, 1.5, 10.0],
    [11200, 3800, 100.0, 4.0, 22.0],
    [26000, 11200, 240.0, 24.0, 120.0],
  ];

  for (let i = 0; i < rings.length; i++) {
    const [outerH, innerH, cell, yStep, skirt] = rings[i];
    const geo = buildVoxelTerrainPatch(0, 0, outerH, innerH, cell, yStep, skirt, 0, false);
    const mesh = new THREE.Mesh(geo, material);
    mesh.frustumCulled = false;
    group.add(mesh);
  }

  // High-detail local 2.2 m microvoxel ground pads beneath each remote vantage structure
  const localPads: Array<[number, number, number]> = [
    [SITES.jumbo.x, SITES.jumbo.z, 76],
    [SITES.sheds.x, SITES.sheds.z, 84],
    [SITES.ranch.x, SITES.ranch.z, 92],
    [SITES.s10000.x, SITES.s10000.z, 98],
    [SITES.town.x, SITES.town.z, 125],
  ];
  for (const [px, pz, half] of localPads) {
    const geo = buildVoxelTerrainPatch(px, pz, half, 0, 2.2, 0.25, 3.0, 0.14, true);
    const mesh = new THREE.Mesh(geo, material);
    group.add(mesh);
  }

  // ---- Instanced Microvoxel Desert Flora (Creosote, Yucca) & Rocks ----
  const scrubUniforms = {
    uShockRadius: uniforms.uShockRadius,
    uFireballRadius: { value: 0 },
    uFireballPos: uniforms.uFireballPos,
    uFireballColor: uniforms.uFireballColor,
    uFlashIntensity: uniforms.uFlashIntensity,
    uThermalDose: uniforms.uThermalDose,
    uFloodlightsOn: uniforms.uFloodlightsOn,
    uDawnProgress: uniforms.uDawnProgress,
    uFogHorizonWest: uniforms.uFogHorizonWest,
    uFogHorizonEast: uniforms.uFogHorizonEast,
  };

  const scrubGeo = new THREE.BoxGeometry(1, 1, 1);
  // Shift pivot to bottom center so bushes bend flat cleanly from their roots
  scrubGeo.translate(0, 0.5, 0);

  const scrubCount = 4600;
  const scrubMat = new THREE.ShaderMaterial({
    uniforms: scrubUniforms,
    vertexShader: /* glsl */ `
      attribute vec3 aOffset;
      attribute vec3 aScale;
      attribute vec3 aColor;
      attribute float aKind; // 0 = rock (rigid), 1 = scrub (flattens & chars)
      uniform float uShockRadius;
      uniform float uFireballRadius;
      uniform float uThermalDose;
      varying vec3 vColor;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vDist;

      void main() {
        float rGZ = length(aOffset.xz);
        // Vaporized inside inner fireball
        float vaporized = step(rGZ, uFireballRadius * 1.05 + 4.0) * step(1.0, uFireballRadius);
        vec3 p = position * aScale * (1.0 - vaporized);
        vec3 n = normal;

        // Flatten scrub outward when shockwave slams past
        float charAmt = 0.0;
        if (aKind > 0.5) {
          float passed = smoothstep(rGZ - 8.0, rGZ + 35.0, uShockRadius);
          float strength = clamp(1.0 - rGZ / 2600.0, 0.0, 1.0);
          float bend = passed * strength;
          vec2 outDir = rGZ > 0.1 ? aOffset.xz / rGZ : vec2(1.0, 0.0);
          p.xz += outDir * p.y * bend * 1.45;
          p.y *= (1.0 - bend * 0.72);
          charAmt = (1.0 - smoothstep(260.0, 1150.0, rGZ)) * uThermalDose;
        }

        vec3 wp = aOffset + p;
        vColor = mix(aColor, vec3(0.08, 0.07, 0.065), charAmt * 0.85);
        vNormal = normalize(n);
        vWorldPos = wp;
        vec4 mv = viewMatrix * vec4(wp, 1.0);
        vDist = -mv.z;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uFireballPos;
      uniform vec3 uFireballColor;
      uniform float uFlashIntensity;
      uniform float uFloodlightsOn;
      uniform float uDawnProgress;
      uniform vec3 uFogHorizonWest;
      uniform vec3 uFogHorizonEast;
      varying vec3 vColor;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vDist;

      void main() {
        vec3 N = normalize(vNormal);
        vec3 amb = mix(vec3(0.07, 0.06, 0.05), vec3(0.13, 0.19, 0.30), N.y * 0.5 + 0.5) * 1.3;
        vec3 dawnDir = normalize(vec3(0.92, 0.26, -0.28));
        vec3 light = amb + vec3(0.98, 0.58, 0.36) * max(0.0, dot(N, dawnDir)) * mix(0.28, 0.5, uDawnProgress);

        if (uFlashIntensity > 0.001) {
          vec3 toB = uFireballPos - vWorldPos;
          float dB = length(toB);
          float ndl = clamp(dot(N, toB / max(dB, 0.001)) * 0.85 + 0.2, 0.0, 1.0);
          float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 4500.0, 1.45));
          light += uFireballColor * uFlashIntensity * ndl * atten * 4.2;
        }

        float rGZ = length(vWorldPos.xz);
        if (uFloodlightsOn > 0.01 && rGZ < 120.0) {
          light += vec3(1.15, 0.78, 0.42) * exp(-pow(max(0.0001, rGZ) / 44.0, 1.8)) * uFloodlightsOn * 0.95;
        }
        float dS10 = length(vWorldPos.xz - vec2(0.0, 9144.0));
        if (dS10 < 70.0) {
          light += vec3(0.95, 0.66, 0.34) * exp(-pow(max(0.0001, dS10) / 26.0, 1.8)) * 0.62;
        }

        vec3 col = vColor * light;
        vec3 viewDir = normalize(vWorldPos - cameraPosition);
        vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
        float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 22500.0, 1.48)), 0.0, 0.92);
        gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
      }
    `,
  });

  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = scrubGeo.index;
  instGeo.attributes.position = scrubGeo.attributes.position;
  instGeo.attributes.normal = scrubGeo.attributes.normal;

  const offsets = new Float32Array(scrubCount * 3);
  const scales = new Float32Array(scrubCount * 3);
  const cols = new Float32Array(scrubCount * 3);
  const kinds = new Float32Array(scrubCount);

  const rand = mulberry32(19450716);
  const palScrub = [0x444e38, 0x38412e, 0x525c44, 0x5d5841, 0x4c543e];
  const palRock = [0x7c6c5d, 0x6b5d51, 0x8d7b6a, 0x5f5349];

  // Cluster densely around each vantage point so microvoxel foreground is lush and authentic
  const clusters: Array<[number, number, number, number, number]> = [
    // cx, cz, minR, maxR, weight
    [0, 0, 28, 220, 0.34],
    [SITES.jumbo.x, SITES.jumbo.z, 22, 160, 0.14],
    [SITES.sheds.x, SITES.sheds.z, 28, 175, 0.14],
    [SITES.ranch.x, SITES.ranch.z, 32, 185, 0.14],
    [SITES.s10000.x, SITES.s10000.z, 32, 195, 0.14],
    [0, 0, 220, 1450, 0.10],
  ];

  let placed = 0;
  let guard = 0;
  while (placed < scrubCount && guard < scrubCount * 4) {
    guard++;
    const pick = rand();
    let acc = 0;
    let cl = clusters[0];
    for (const c of clusters) {
      acc += c[4];
      if (pick <= acc) {
        cl = c;
        break;
      }
    }
    const ang = rand() * Math.PI * 2;
    const rad = cl[2] + Math.sqrt(rand()) * (cl[3] - cl[2]);
    const x = cl[0] + Math.cos(ang) * rad;
    const z = cl[1] + Math.sin(ang) * rad;
    if (getRoadMask(x, z) > 0.25) continue;

    const y = getContinuousTerrainHeight(x, z) - 0.08;
    const isRock = rand() < 0.34;
    const isYucca = !isRock && rand() < 0.12;

    if (isRock) {
      const s = 0.45 + rand() * 1.15;
      offsets[placed * 3] = x;
      offsets[placed * 3 + 1] = y;
      offsets[placed * 3 + 2] = z;
      scales[placed * 3] = s * (0.8 + rand() * 0.6);
      scales[placed * 3 + 1] = s * (0.35 + rand() * 0.45);
      scales[placed * 3 + 2] = s * (0.8 + rand() * 0.6);
      _tmpCol.setHex(palRock[Math.floor(rand() * palRock.length)]);
      cols[placed * 3] = _tmpCol.r;
      cols[placed * 3 + 1] = _tmpCol.g;
      cols[placed * 3 + 2] = _tmpCol.b;
      kinds[placed] = 0;
      placed++;
    } else if (isYucca) {
      // Soaptree yucca (New Mexico state flower!): dark tuft + slender pale bloom stalk
      offsets[placed * 3] = x;
      offsets[placed * 3 + 1] = y;
      offsets[placed * 3 + 2] = z;
      scales[placed * 3] = 0.75;
      scales[placed * 3 + 1] = 1.05;
      scales[placed * 3 + 2] = 0.75;
      _tmpCol.setHex(0x4b573b);
      cols[placed * 3] = _tmpCol.r;
      cols[placed * 3 + 1] = _tmpCol.g;
      cols[placed * 3 + 2] = _tmpCol.b;
      kinds[placed] = 1;
      placed++;
      if (placed < scrubCount) {
        offsets[placed * 3] = x;
        offsets[placed * 3 + 1] = y + 0.9;
        offsets[placed * 3 + 2] = z;
        scales[placed * 3] = 0.22;
        scales[placed * 3 + 1] = 1.65 + rand() * 0.8;
        scales[placed * 3 + 2] = 0.22;
        _tmpCol.setHex(0xbcb296);
        cols[placed * 3] = _tmpCol.r;
        cols[placed * 3 + 1] = _tmpCol.g;
        cols[placed * 3 + 2] = _tmpCol.b;
        kinds[placed] = 1;
        placed++;
      }
    } else {
      // Stepped 2-box creosote shrub cluster
      const s = 0.75 + rand() * 1.35;
      const h = 0.55 + rand() * 0.85;
      const hex = palScrub[Math.floor(rand() * palScrub.length)];
      _tmpCol.setHex(hex);
      offsets[placed * 3] = x;
      offsets[placed * 3 + 1] = y;
      offsets[placed * 3 + 2] = z;
      scales[placed * 3] = s;
      scales[placed * 3 + 1] = h;
      scales[placed * 3 + 2] = s * (0.8 + rand() * 0.4);
      cols[placed * 3] = _tmpCol.r;
      cols[placed * 3 + 1] = _tmpCol.g;
      cols[placed * 3 + 2] = _tmpCol.b;
      kinds[placed] = 1;
      placed++;
      if (placed < scrubCount && rand() < 0.55) {
        offsets[placed * 3] = x + (rand() - 0.5) * s * 0.65;
        offsets[placed * 3 + 1] = y + h * 0.45;
        offsets[placed * 3 + 2] = z + (rand() - 0.5) * s * 0.65;
        scales[placed * 3] = s * 0.58;
        scales[placed * 3 + 1] = h * 0.62;
        scales[placed * 3 + 2] = s * 0.58;
        cols[placed * 3] = _tmpCol.r * 1.12;
        cols[placed * 3 + 1] = _tmpCol.g * 1.12;
        cols[placed * 3 + 2] = _tmpCol.b * 1.12;
        kinds[placed] = 1;
        placed++;
      }
    }
  }

  instGeo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(offsets, 3));
  instGeo.setAttribute('aScale', new THREE.InstancedBufferAttribute(scales, 3));
  instGeo.setAttribute('aColor', new THREE.InstancedBufferAttribute(cols, 3));
  instGeo.setAttribute('aKind', new THREE.InstancedBufferAttribute(kinds, 1));
  instGeo.instanceCount = placed;
  instGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 16000);

  const scrubMesh = new THREE.Mesh(instGeo, scrubMat);
  scrubMesh.frustumCulled = false;
  group.add(scrubMesh);

  const update = (
    blast: BlastState,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color
  ) => {
    uniforms.uTime.value = blast.t;
    uniforms.uCraterProgress.value = blast.craterProgress;
    uniforms.uTrinititeHeat.value = blast.trinititeHeat;
    uniforms.uThermalDose.value = blast.thermalDose;
    uniforms.uShockRadius.value = blast.shockRadius;
    uniforms.uShockAlpha.value = blast.shockAlpha;
    uniforms.uFloodlightsOn.value = blast.detonated ? Math.max(0, 1 - blast.t * 400) : 1.0;
    uniforms.uDawnProgress.value = dawnProgress;
    uniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    uniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    uniforms.uFlashIntensity.value = blast.flashIntensity;
    uniforms.uVioletGlow.value = blast.violetGlow;
    uniforms.uFogHorizonWest.value.copy(fogWest);
    uniforms.uFogHorizonEast.value.copy(fogEast);
    uniforms.uFogZenith.value.copy(fogZenith);

    // Keep early vaporization radius pinned near ground footprint
    scrubUniforms.uFireballRadius.value = blast.detonated
      ? Math.min(260, blast.fireballRadius)
      : 0;
  };

  return { group, update };
}
