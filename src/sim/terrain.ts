import * as THREE from 'three';
import {
  BlastState,
  MapId,
  SITES,
  YIELD_KT,
  clamp,
  fbm2D,
  hash2,
  lerp,
  mulberry32,
  noise2D,
  smoothstep,
} from './physics';
import { VoxelBuilder } from './voxelBuilder';

const _tmpCol = new THREE.Color();

export const WATER_Y = -1.6;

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

export const HIGHWAY_X = -4000.0;
export const HIGHWAY_Z_MIN = -92000.0;
export const HIGHWAY_Z_MAX = 36000.0;

/**
 * Returns [0..1] paved US-85 / CO Highway corridor mask at (x, z).
 */
export function getHighwayMask(x: number, z: number): number {
  const dMain = distToSegment(x, z, HIGHWAY_X, HIGHWAY_Z_MIN, HIGHWAY_X, HIGHWAY_Z_MAX);
  const dWestStop = distToSegment(x, z, HIGHWAY_X, 0, SITES.weststop.x, SITES.weststop.z);
  const dStark = distToSegment(x, z, HIGHWAY_X, SITES.co_starkville.z, SITES.co_starkville.x + 30, SITES.co_starkville.z);
  const dSalida = distToSegment(x, z, HIGHWAY_X, SITES.co_salida.z, SITES.co_salida.x + 30, SITES.co_salida.z);
  const dSilver = distToSegment(x, z, HIGHWAY_X, SITES.co_silverton.z, SITES.co_silverton.x + 30, SITES.co_silverton.z);
  const dTrinidad = distToSegment(x, z, HIGHWAY_X, SITES.co_trinidad.z, SITES.co_trinidad.x + 30, SITES.co_trinidad.z);
  const d = Math.min(dMain, dWestStop, dStark, dSalida, dSilver, dTrinidad);
  return 1.0 - smoothstep(6.8, 10.5, d);
}

/**
 * Returns [0..1] graded dirt road intensity at (x, z).
 */
export function getRoadMask(x: number, z: number): number {
  const dNS = distToSegment(x, z, 0, -22000, 0, 22000);
  const dW = distToSegment(x, z, -28000, 0, 0, 0);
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
  const dTown = distToSegment(x, z, 0, 0, 11000, -11000);
  const dPerimSW = distToSegment(x, z, SITES.w10000.x, SITES.w10000.z, SITES.s10000.x, SITES.s10000.z);
  const dPerimNW = distToSegment(x, z, SITES.w10000.x, SITES.w10000.z, SITES.n10000.x, SITES.n10000.z);
  const dWestSpur = distToSegment(x, z, SITES.weststop.x, SITES.weststop.z, SITES.weststop.x, 42);
  const dNorthSpur = distToSegment(x, z, SITES.northsiding.x, SITES.northsiding.z, 42, SITES.northsiding.z);
  const d = Math.min(
    dNS,
    dW,
    dJumbo,
    dSheds,
    dRanch,
    dRanchMain,
    dCamp,
    dEast,
    dTown,
    dPerimSW,
    dPerimNW,
    dWestSpur,
    dNorthSpur
  );
  return 1.0 - smoothstep(4.2, 8.8, d);
}

/**
 * Centerline X of Main Timberline River as a function of Z.
 * Crosses West access road cleanly at (-260, 0) for Bridge #1, stays clear of Jumbo & Relay.
 */
export function getMainRiverX(z: number): number {
  const wander =
    (Math.sin(z * 0.0014) * 52 + (fbm2D(z * 0.00032 + 2.1, 3.7, 3) - 0.5) * 90) *
    smoothstep(45, 280, Math.abs(z));
  const relayDodge = -smoothstep(2800, 4200, z) * 95 * (1 - smoothstep(5200, 6800, z));
  return -260 + wander + relayDodge;
}

/**
 * Centerline Z of East Pine Creek tributary as a function of X.
 * Crosses North road at (0, -286) and Engle Junction road at (440, -440) for Bridges #2 & #3,
 * merging cleanly into the Main River near (-260, -216).
 */
export function getTributaryZ(x: number): number {
  const bridgePin = smoothstep(38, 200, Math.abs(x)) * smoothstep(38, 200, Math.abs(x - 440));
  const wander = Math.sin(x * 0.0028) * 34 * bridgePin;
  return -286 - x * 0.35 + wander;
}

/**
 * Centerline Z of West Timber Creek flowing SE from western foothills across the SW perimeter road
 * at (-4772, 4372) for Bridge #4, joining the Main River south of GZ.
 */
export function getWestCreekZ(x: number): number {
  const bridgePin = smoothstep(45, 220, Math.abs(x + 4772));
  const wander = Math.sin(x * 0.0018) * 32 * bridgePin;
  return 3850.72 + (-2600 - x) * 0.24 + wander;
}

/**
 * Site clearing protection [0 = protected flat site, 1 = open terrain] so rivers never flood buildings.
 */
function getSiteProtectionMask(x: number, z: number): number {
  const sites: Array<[number, number, number]> = [
    [0, 0, 195],
    [SITES.jumbo.x, SITES.jumbo.z, 130],
    [SITES.sheds.x, SITES.sheds.z, 150],
    [SITES.ranch.x, SITES.ranch.z, 160],
    [SITES.weststop.x, SITES.weststop.z, 165],
    [SITES.highway4k.x, SITES.highway4k.z, 120],
    [SITES.northsiding.x, SITES.northsiding.z, 165],
    [SITES.s10000.x, SITES.s10000.z, 220],
    [SITES.w10000.x, SITES.w10000.z, 195],
    [SITES.n10000.x, SITES.n10000.z, 195],
    [SITES.southstation.x, SITES.southstation.z, 160],
    [SITES.co_starkville.x, SITES.co_starkville.z, 260],
    [SITES.co_salida.x, SITES.co_salida.z, 260],
    [SITES.co_silverton.x, SITES.co_silverton.z, 260],
    [SITES.co_trinidad.x, SITES.co_trinidad.z, 260],
    [-120, 4600, 160],
    [1580, -320, 125],
    [0, -800, 120],
    [SITES.town.x, SITES.town.z, 210],
    [-325, 155, 58], // Riverside sawmill & watchtower clearing
  ];
  let m = 1.0;
  for (let i = 0; i < sites.length; i++) {
    const [sx, sz, rad] = sites[i];
    const d = Math.hypot(x - sx, z - sz);
    if (d < rad + 45) {
      m = Math.min(m, smoothstep(rad, rad + 45, d));
    }
  }
  return m;
}

/**
 * Returns [0..1] river water/channel mask (> 0.38 is submerged channel) for river_valley.
 */
export function getRiverMask(x: number, z: number, mapId: MapId = 'desert'): number {
  if (mapId !== 'river_valley') return 0;
  const protect = getSiteProtectionMask(x, z);
  if (protect <= 0.01) return 0;

  // Main N-S river
  const dMain = Math.abs(x - getMainRiverX(z));
  const mainMask = 1.0 - smoothstep(16.0, 36.0, dMain);

  // East Pine Creek tributary (from NE mountain foothills x=16000 down to confluence at Main River)
  let tribMask = 0;
  const rxAtZ = getMainRiverX(z);
  if (x > rxAtZ - 12 && x < 16000) {
    const dTrib = Math.abs(z - getTributaryZ(x));
    const endFade = smoothstep(rxAtZ - 12, rxAtZ + 12, x) * (1.0 - smoothstep(13800, 16000, x));
    tribMask = (1.0 - smoothstep(11.0, 26.0, dTrib)) * endFade;
  }

  // West Timber Creek tributary (from western foothills x=-14500 down to confluence at Main River)
  let westMask = 0;
  if (x < rxAtZ + 12 && x > -14500) {
    const dWest = Math.abs(z - getWestCreekZ(x));
    const endFade = smoothstep(rxAtZ + 12, rxAtZ - 12, x) * (1.0 - smoothstep(-12200, -14500, x));
    westMask = (1.0 - smoothstep(11.0, 26.0, dWest)) * endFade;
  }

  return Math.max(mainMask, tribMask, westMask) * protect;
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
 * Raw continuous elevation of the terrain & surrounding mountain ranges (meters).
 */
export function getContinuousTerrainHeight(x: number, z: number, mapId: MapId = 'desert'): number {
  const r = Math.hypot(x, z);
  const isValley = mapId === 'river_valley';

  // Subtle basin / valley undulations
  const nBroad = (fbm2D(x * 0.00018 + 3.1, z * 0.00018 + 7.4, 4) - 0.5) * (isValley ? 34.0 : 28.0);
  const nMid = (fbm2D(x * 0.0009 - 5.2, z * 0.0009 + 2.8, 3) - 0.5) * (isValley ? 6.2 : 4.5);
  const nFine = (noise2D(x * 0.0065 + 1.7, z * 0.0065 - 8.3) - 0.5) * 0.85;

  // Flat inner floor around Ground Zero & inner test zone
  const basinFlat = smoothstep(260, 2200, r);
  let h = (nBroad + nMid) * basinFlat + nFine * smoothstep(55, 220, r);

  if (isValley) {
    // Gentle valley walls sloping slightly higher away from the river corridor
    const dRiv = Math.abs(x - getMainRiverX(z));
    h += smoothstep(900, 5200, dRiv) * 14.0;
  } else {
    // Gentle dip for desert arroyo washes
    h -= getArroyoMask(x, z) * 2.4;
  }

  // Gentle rise moving south toward S-10000
  h += smoothstep(4500, 11000, z) * 14.0;

  // Dramatic stepped eastern escarpment / Timberline ridges
  const ridgeWarp = (fbm2D(z * 0.00022 + 19.0, 2.3, 4) - 0.5) * 3400;
  const oscuraX = x - (9400 + ridgeWarp);
  if (oscuraX > -2400) {
    const t = clamp((oscuraX + 2400) / 7200, 0, 1.5);
    const scarp = Math.pow(clamp(t, 0, 1), 1.65) * 1040;
    const mesaDetail = (fbm2D(x * 0.00038 + 4.1, z * 0.00038 - 1.9, 5) - 0.42) * 520;
    const peakBoost =
      Math.exp(-Math.pow((z + 1800) / 5200, 2)) * 290 +
      Math.exp(-Math.pow((z - 6800) / 4800, 2)) * 210;
    const rawMtn = Math.max(0, (scarp + peakBoost + mesaDetail) * smoothstep(-2400, 1200, oscuraX));
    const strata = Math.floor(rawMtn / 78) * 78 + smoothstep(0, 78, rawMtn % 78) * 42;
    h += lerp(rawMtn, strata, isValley ? 0.28 : 0.55);
  }

  // Western mountain spine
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

  // Open North-South valley corridor mask: keeps the central basin & Colorado Front Range highway corridor
  // (x in ~[-7600, +6200]) clear of tall mountain walls so distant towns never sit behind obstructing ridges
  // and always have an unobstructed horizon view toward Ground Zero.
  const valleyOpenCorridor =
    1.0 - smoothstep(-9200, -6800, x) * (1.0 - smoothstep(4200, 8200, x));

  // Northward mesas / timber ridges (flanking east & west beyond the open valley corridor)
  if (z < -9700 && valleyOpenCorridor > 0.001) {
    const wanderingFront = (noise2D(x * 0.00025 - 6.1, 8.8) - 0.5) * 2000;
    const depth = -z - 10800 + wanderingFront;
    if (depth > 0) {
      const mesa = smoothstep(0, 5200, depth);
      const farSpine = smoothstep(3300, 11500, depth);
      const ridge = fbm2D(x * 0.00041 - 12.0, z * 0.00017 + 5.8, 4);
      const butte = Math.pow(Math.max(0, Math.sin(x * 0.00075 + ridge * 2.8)), 2.0);
      const rawMesa = mesa * (210 + ridge * 530) + farSpine * (200 + butte * 480);
      h +=
        lerp(rawMesa, Math.floor(rawMesa / 82) * 82 + (rawMesa % 82) * 0.46, isValley ? 0.25 : 0.46) *
        valleyOpenCorridor;
    }
  }

  // Southern distant rim (flanking east & west beyond the open valley corridor)
  if (z > 11000 && valleyOpenCorridor > 0.001) {
    const wanderingFront = (noise2D(x * 0.00024 + 2.7, -9.1) - 0.5) * 1500;
    const depth = z - 12200 + wanderingFront;
    if (depth > 0) {
      const foothill = smoothstep(0, 5500, depth);
      const distant = smoothstep(3400, 12000, depth);
      const ridge = fbm2D(x * 0.00039 + 4.8, z * 0.00025 + 11.0, 4);
      h += (foothill * (180 + ridge * 420) + distant * (140 + ridge * 520)) * valleyOpenCorridor;
    }
  }

  // Broad outer highland & distant Colorado Front Range mountains flanking east/west out to ±135 km
  if (r > 20000 && valleyOpenCorridor > 0.001) {
    const outerBand = smoothstep(20000, 62000, r);
    const outerRidge = fbm2D(x * 0.000075 + 4.4, z * 0.000075 - 2.9, 4);
    const outerPeaks = Math.pow(Math.max(0, fbm2D(x * 0.00016 - 7.1, z * 0.00016 + 5.2, 3)), 1.6);
    h += outerBand * (160 + outerRidge * 560 + outerPeaks * 520) * valleyOpenCorridor;
  }

  // Graded Rocky Mountain highway & town valley floor along x = -4000 (z = -94 km .. +38 km)
  // Wide flat valley floor at h = 0.0 m (exact multiple of every ring's yStep) so highway, wires, cars & towns align cleanly.
  if (z >= HIGHWAY_Z_MIN - 3500 && z <= HIGHWAY_Z_MAX + 3500) {
    const dxHwy = Math.abs(x - HIGHWAY_X);
    if (dxHwy < 4200) {
      const endFade =
        smoothstep(HIGHWAY_Z_MIN - 3500, HIGHWAY_Z_MIN - 600, z) *
        (1.0 - smoothstep(HIGHWAY_Z_MAX + 600, HIGHWAY_Z_MAX + 3500, z));
      const corridorMask = (1.0 - smoothstep(1400, 4200, dxHwy)) * endFade;
      h = lerp(h, 0.0, corridorMask);
    }
  }

  // Flatten clean foundation pads aligned to host ring yStep multiples
  const flattenSites: Array<[number, number, number, number, number]> = [
    [0, 0, 125, 220, 0.0],
    [SITES.jumbo.x, SITES.jumbo.z, 72, 145, 0.5],
    [SITES.sheds.x, SITES.sheds.z, 84, 165, 0.0],
    [SITES.ranch.x, SITES.ranch.z, 92, 175, 3.0],
    [SITES.weststop.x, SITES.weststop.z, 86, 165, 0.0],
    [SITES.highway4k.x, SITES.highway4k.z, 95, 190, 0.0],
    [SITES.northsiding.x, SITES.northsiding.z, 86, 165, 4.0],
    [SITES.s10000.x, SITES.s10000.z, 150, 260, 12.0],
    [SITES.w10000.x, SITES.w10000.z, 125, 225, 4.0],
    [SITES.n10000.x, SITES.n10000.z, 125, 225, 4.0],
    [SITES.southstation.x, SITES.southstation.z, 95, 185, 14.0],
    [SITES.co_starkville.x, SITES.co_starkville.z, 260, 640, 0.0],
    [SITES.co_salida.x, SITES.co_salida.z, 260, 640, 0.0],
    [SITES.co_silverton.x, SITES.co_silverton.z, 260, 640, 0.0],
    [SITES.co_trinidad.x, SITES.co_trinidad.z, 260, 640, 0.0],
    [-120, 4600, 90, 175, 4.0],
    [1580, -320, 62, 135, 0.0],
    [0, -800, 58, 125, 0.0],
    [SITES.town.x, SITES.town.z, 125, 225, 1.5],
  ];
  if (isValley) {
    flattenSites.push([-325, 155, 28, 56, 0.0]); // Riverside sawmill pad
  }
  for (let i = 0; i < flattenSites.length; i++) {
    const [sx, sz, rIn, rOut, targetH] = flattenSites[i];
    const d = Math.hypot(x - sx, z - sz);
    if (d < rOut) {
      const f = smoothstep(rIn, rOut, d);
      h = lerp(targetH, h, f);
    }
  }

  // Carve river channels below WATER_Y = -1.6 in valley map
  if (isValley) {
    const riv = getRiverMask(x, z, mapId);
    if (riv > 0.001) {
      h = lerp(h, -4.4, smoothstep(0.05, 0.85, riv));
    }
  }

  return h;
}

/**
 * Quantized terrain height used to place structures and cameras consistently on the floor.
 */
export function getTerrainHeight(x: number, z: number, mapId: MapId = 'desert'): number {
  const h = getContinuousTerrainHeight(x, z, mapId);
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

// Curated Timberline River Valley microvoxel palette
const PAL_MEADOW = [0x4c6b3b, 0x567743, 0x425f33, 0x5e7d47, 0x496638];
const PAL_FOREST_MOSS = [0x344e2b, 0x3b5830, 0x2d4425, 0x415f35];
const PAL_RIVER_BANK = [0x6b604f, 0x5e5344, 0x786c58, 0x4f473a];
const PAL_VALLEY_ROAD = [0x736353, 0x665749, 0x7e6d5c];
const PAL_VALLEY_MTN = [0x4e5954, 0x606b63, 0x424b48, 0x727c73, 0x3b443e, 0x59645a];

function pickTerrainColor(
  x: number,
  z: number,
  h: number,
  ix: number,
  iz: number,
  mapId: MapId
): number {
  const jitterHash = hash2(ix * 13 + 7, iz * 17 - 11);

  if (mapId === 'river_valley') {
    if (h > 48) {
      const stratumIdx = Math.floor((h + (noise2D(x * 0.001, z * 0.001) - 0.5) * 45) / 56);
      return PAL_VALLEY_MTN[
        ((stratumIdx % PAL_VALLEY_MTN.length) + PAL_VALLEY_MTN.length) % PAL_VALLEY_MTN.length
      ];
    }
    const riv = getRiverMask(x, z, mapId);
    if (riv > 0.16) {
      return PAL_RIVER_BANK[Math.floor(jitterHash * PAL_RIVER_BANK.length)];
    }
    if (getHighwayMask(x, z) > 0.35) {
      return jitterHash > 0.5 ? 0x2a2e33 : 0x31363c;
    }
    if (getRoadMask(x, z) > 0.45) {
      return PAL_VALLEY_ROAD[Math.floor(jitterHash * PAL_VALLEY_ROAD.length)];
    }
    const r = Math.hypot(x, z);
    if (r < 52) {
      return jitterHash > 0.5 ? 0x7d7263 : 0x726759;
    }
    const soil = fbm2D(x * 0.0014 + 6.2, z * 0.0014 - 3.9, 3);
    if (soil < 0.48) {
      return PAL_FOREST_MOSS[Math.floor(jitterHash * PAL_FOREST_MOSS.length)];
    }
    return PAL_MEADOW[Math.floor(jitterHash * PAL_MEADOW.length)];
  }

  // Desert mode (authentic Trinity Jornada del Muerto)
  if (h > 48) {
    const stratumIdx = Math.floor((h + (noise2D(x * 0.001, z * 0.001) - 0.5) * 45) / 56);
    return PAL_MTN_STRATA[
      ((stratumIdx % PAL_MTN_STRATA.length) + PAL_MTN_STRATA.length) % PAL_MTN_STRATA.length
    ];
  }
  if (getHighwayMask(x, z) > 0.35) {
    return jitterHash > 0.5 ? 0x2b2f35 : 0x33383e;
  }
  const road = getRoadMask(x, z);
  if (road > 0.45) {
    return PAL_ROAD[Math.floor(jitterHash * PAL_ROAD.length)];
  }
  const r = Math.hypot(x, z);
  if (r < 52) {
    return jitterHash > 0.5 ? 0x92806d : 0x887664;
  }
  if (getArroyoMask(x, z) > 0.38) {
    return PAL_ARROYO[Math.floor(jitterHash * PAL_ARROYO.length)];
  }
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
  mapId: MapId,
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
      if (
        innerHalf > 0 &&
        Math.abs(wx - cx) < innerHalf - cellSize * 0.15 &&
        Math.abs(wz - cz) < innerHalf - cellSize * 0.15
      ) {
        active[idx] = 0;
        heights[idx] = -9999;
        continue;
      }
      active[idx] = 1;
      activeCount++;
      const rawH = getContinuousTerrainHeight(wx, wz, mapId);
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
    const p = vBase * 3;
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

      const hex = pickTerrainColor(wx, wz, h, ix, iz, mapId);
      _tmpCol.setHex(hex);
      const j = (hash2(ix + 101, iz - 53) - 0.5) * 0.075;
      const r = clamp(_tmpCol.r + j, 0.02, 1.0);
      const g = clamp(_tmpCol.g + j * 0.92, 0.02, 1.0);
      const b = clamp(_tmpCol.b + j * 0.85, 0.02, 1.0);

      // Top face (+Y)
      pushQuad(x0, h, z1, x1, h, z1, x1, h, z0, x0, h, z0, 0, 1, 0, r, g, b);

      const sR = r * 0.78;
      const sG = g * 0.74;
      const sB = b * 0.72;

      const nhPX = ix + 1 < n && active[idx + 1] ? heights[idx + 1] : h - skirtDrop;
      if (nhPX < h - 0.001) {
        pushQuad(x1, nhPX, z1, x1, nhPX, z0, x1, h, z0, x1, h, z1, 1, 0, 0, sR * 1.08, sG * 1.06, sB * 1.02);
      }
      const nhNX = ix - 1 >= 0 && active[idx - 1] ? heights[idx - 1] : h - skirtDrop;
      if (nhNX < h - 0.001) {
        pushQuad(x0, nhNX, z0, x0, nhNX, z1, x0, h, z1, x0, h, z0, -1, 0, 0, sR * 0.94, sG * 0.92, sB * 0.94);
      }
      const nhPZ = iz + 1 < n && active[idx + n] ? heights[idx + n] : h - skirtDrop;
      if (nhPZ < h - 0.001) {
        pushQuad(x0, nhPZ, z1, x1, nhPZ, z1, x1, h, z1, x0, h, z1, 0, 0, 1, sR * 1.0, sG * 0.98, sB * 0.96);
      }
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

/**
 * Builds the 3D river & tributary water mesh strictly along carved river corridors in river_valley.
 */
function buildRiverWaterGeo(): THREE.BufferGeometry {
  const cell = 18.0;
  const maxQuads = 48000;
  const positions = new Float32Array(maxQuads * 4 * 3);
  const uvs = new Float32Array(maxQuads * 4 * 2);
  const indices = new Uint32Array(maxQuads * 6);
  const visited = new Set<string>();

  let vCursor = 0;
  let iCursor = 0;

  const pushCell = (ix: number, iz: number) => {
    if (vCursor / 4 >= maxQuads) return;
    const key = `${ix},${iz}`;
    if (visited.has(key)) return;
    const x0 = ix * cell;
    const z0 = iz * cell;
    const wx = x0 + cell * 0.5;
    const wz = z0 + cell * 0.5;
    if (Math.hypot(wx, wz) < 195) return;
    if (getContinuousTerrainHeight(wx, wz, 'river_valley') > WATER_Y + 0.35) return;
    visited.add(key);

    const x1 = x0 + cell;
    const z1 = z0 + cell;
    const vBase = vCursor;
    const p = vBase * 3;
    positions[p] = x0; positions[p + 1] = WATER_Y; positions[p + 2] = z1;
    positions[p + 3] = x1; positions[p + 4] = WATER_Y; positions[p + 5] = z1;
    positions[p + 6] = x1; positions[p + 7] = WATER_Y; positions[p + 8] = z0;
    positions[p + 9] = x0; positions[p + 10] = WATER_Y; positions[p + 11] = z0;

    const u = vBase * 2;
    uvs[u] = x0; uvs[u + 1] = z1;
    uvs[u + 2] = x1; uvs[u + 3] = z1;
    uvs[u + 4] = x1; uvs[u + 5] = z0;
    uvs[u + 6] = x0; uvs[u + 7] = z0;

    indices[iCursor] = vBase;
    indices[iCursor + 1] = vBase + 1;
    indices[iCursor + 2] = vBase + 2;
    indices[iCursor + 3] = vBase;
    indices[iCursor + 4] = vBase + 2;
    indices[iCursor + 5] = vBase + 3;

    vCursor += 4;
    iCursor += 6;
  };

  // Scan along Main N-S river corridor [-36000 .. +36000]
  for (let z = -36000; z <= 36000; z += cell) {
    const iz = Math.floor(z / cell);
    const rx = getMainRiverX(z);
    const ixMin = Math.floor((rx - 44) / cell);
    const ixMax = Math.floor((rx + 44) / cell);
    for (let ix = ixMin; ix <= ixMax; ix++) {
      pushCell(ix, iz);
    }
  }

  // Scan along East Pine Creek tributary [-360 .. 16000]
  for (let x = -360; x <= 16000; x += cell) {
    const ix = Math.floor(x / cell);
    const tz = getTributaryZ(x);
    const izMin = Math.floor((tz - 34) / cell);
    const izMax = Math.floor((tz + 34) / cell);
    for (let iz = izMin; iz <= izMax; iz++) {
      pushCell(ix, iz);
    }
  }

  // Scan along West Timber Creek tributary [-14500 .. -180]
  for (let x = -14500; x <= -180; x += cell) {
    const ix = Math.floor(x / cell);
    const wz = getWestCreekZ(x);
    const izMin = Math.floor((wz - 34) / cell);
    const izMax = Math.floor((wz + 34) / cell);
    for (let iz = izMin; iz <= izMax; iz++) {
      pushCell(ix, iz);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions.slice(0, vCursor * 3), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs.slice(0, vCursor * 2), 2));
  geo.setIndex(new THREE.BufferAttribute(indices.slice(0, iCursor), 1));
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Builds a composite microvoxel pine/conifer tree geometry (root flare, trunk + upper spire,
 * and 5 stepped bough tiers) with bottom-center pivot at y = 0, normalized height = 1.0,
 * and per-vertex aPart attribute (0 = wood trunk, 1 = conifer foliage).
 */
function buildCompositeTreeGeometry(): THREE.BufferGeometry {
  const trunkVB = new VoxelBuilder(778899);
  trunkVB.addCentered(0, 0, 0, 0.22, 0.10, 0.22, 0x3b2c20, 0.04);
  trunkVB.addCentered(0, 0.06, 0, 0.13, 0.44, 0.13, 0x4d392b, 0.05);
  trunkVB.addCentered(0, 0.46, 0, 0.085, 0.34, 0.085, 0x443225, 0.04);
  const trunkGeo = trunkVB.build();

  const foliageVB = new VoxelBuilder(778900);
  const foliageTiers: Array<[number, number, number, number]> = [
    [0.24, 0.24, 0.62, 0x94a390],
    [0.45, 0.22, 0.46, 0xa8b8a4],
    [0.65, 0.20, 0.31, 0xbeceb9],
  ];
  for (const [ty, th, tw, col] of foliageTiers) {
    foliageVB.addCentered(0, ty, 0, tw, th, tw, col, 0.06);
  }
  foliageVB.addCentered(0, 0.85, 0, 0.16, 0.17, 0.16, 0xd4e4ce, 0.04);
  const foliageGeo = foliageVB.build();

  const tPos = trunkGeo.attributes.position.array as Float32Array;
  const fPos = foliageGeo.attributes.position.array as Float32Array;
  const tNorm = trunkGeo.attributes.normal.array as Float32Array;
  const fNorm = foliageGeo.attributes.normal.array as Float32Array;
  const tCol = trunkGeo.attributes.color.array as Float32Array;
  const fCol = foliageGeo.attributes.color.array as Float32Array;
  const tIdx = trunkGeo.index!.array;
  const fIdx = foliageGeo.index!.array;

  const tVerts = tPos.length / 3;
  const fVerts = fPos.length / 3;
  const totalVerts = tVerts + fVerts;

  const pos = new Float32Array(totalVerts * 3);
  pos.set(tPos, 0);
  pos.set(fPos, tPos.length);

  const norm = new Float32Array(totalVerts * 3);
  norm.set(tNorm, 0);
  norm.set(fNorm, tNorm.length);

  const col = new Float32Array(totalVerts * 3);
  col.set(tCol, 0);
  col.set(fCol, tCol.length);

  const part = new Float32Array(totalVerts);
  part.fill(0.0, 0, tVerts);
  part.fill(1.0, tVerts, totalVerts);

  const idx = new Uint32Array(tIdx.length + fIdx.length);
  for (let i = 0; i < tIdx.length; i++) idx[i] = tIdx[i];
  for (let i = 0; i < fIdx.length; i++) idx[tIdx.length + i] = fIdx[i] + tVerts;

  trunkGeo.dispose();
  foliageGeo.dispose();

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setAttribute('aPart', new THREE.BufferAttribute(part, 1));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeBoundingSphere();
  return geo;
}

const TERRAIN_VERT = /* glsl */ `
  attribute vec3 color;
  uniform float uCraterProgress;
  uniform float uCraterRadius;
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

    // Dynamic quantized shallow saucer crater at Ground Zero scaled to yield
    float r = length(wp.xz);
    float cRad = max(22.0, uCraterRadius);
    if (uCraterProgress > 0.001 && r < cRad * 1.42) {
      float u = clamp(r / cRad, 0.0, 1.0);
      float depthScale = clamp(cRad / 172.0, 0.35, 3.8);
      float bowl = -3.2 * depthScale * pow(max(0.0001, 1.0 - u * u), 1.85);
      float rimQ = (r - cRad) / (cRad * 0.165);
      float rim = 1.05 * depthScale * exp(-(rimQ * rimQ));
      float j = (hash21(floor(wp.xz * 0.45)) - 0.5) * 0.45 * (1.0 - u);
      float disp = (bowl + rim + j) * uCraterProgress;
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
  uniform float uCraterRadius;
  uniform float uScorchRadius;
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
    p = mod(p, 256.0);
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

    float microFade = 1.0 - smoothstep(140.0, 950.0, vDist);
    float speck = (hash21(floor(vWorldPos.xz * 1.4 + vWorldPos.y * 0.5)) - 0.5) * 0.11 * microFade;
    vec3 albedo = max(vec3(0.02), vColor + speck);

    if (microFade > 0.05) {
      float rutX = abs(abs(vWorldPos.x) - 1.45);
      float rutZ = abs(abs(vWorldPos.z) - 1.45);
      float rut = (1.0 - smoothstep(0.18, 0.45, min(rutX, rutZ))) * microFade * 0.18;
      if (abs(vWorldPos.x) < 4.5 || abs(vWorldPos.z) < 4.5) {
        albedo *= (1.0 - rut);
      }
    }

    // Continuous crisp paved 2-lane US-85 / Colorado Highway at x = -4000 (4 km W of GZ)
    float hwyFade = 1.0 - smoothstep(1400.0, 5600.0, vDist);
    if (hwyFade > 0.01 && vWorldPos.z >= -92000.0 && vWorldPos.z <= 36000.0) {
      float dHwy = abs(vWorldPos.x + 4000.0);
      if (dHwy < 10.5) {
        float shoulder = (1.0 - smoothstep(7.2, 9.6, dHwy)) * hwyFade;
        float asphalt = (1.0 - smoothstep(5.4, 6.2, dHwy)) * hwyFade;
        vec3 gravelCol = vec3(0.46, 0.42, 0.37) * (0.94 + speck * 0.8);
        vec3 asphCol = vec3(0.13, 0.145, 0.165) * (0.92 + speck * 0.9);
        albedo = mix(albedo, gravelCol, shoulder * 0.72);
        albedo = mix(albedo, asphCol, asphalt * 0.96);

        // Dashed amber center stripe + white edge stripes when close
        float stripeFade = 1.0 - smoothstep(260.0, 1450.0, vDist);
        if (stripeFade > 0.02 && dHwy < 5.6) {
          float dash = step(0.48, fract(vWorldPos.z * 0.075));
          float centerLine = (1.0 - smoothstep(0.11, 0.22, dHwy)) * dash * stripeFade;
          float edgeLine = (1.0 - smoothstep(0.08, 0.18, abs(dHwy - 4.85))) * stripeFade;
          albedo = mix(albedo, vec3(0.86, 0.66, 0.22), centerLine * 0.88);
          albedo = mix(albedo, vec3(0.80, 0.81, 0.82), edgeLine * 0.72);
        }
      }
    }

    vec3 emissive = vec3(0.0);
    float specStrength = 0.04;
    float specPower = 18.0;

    // Ground Zero crater, yield-scaled scorch ring & Trinitite jade glass
    if (uThermalDose > 0.001) {
      float cRad = max(22.0, uCraterRadius);
      float sRad = max(90.0, uScorchRadius);
      float cellNoise = hash21(floor(vWorldPos.xz * 0.65));
      float macroNoise = vnoise(vWorldPos.xz * 0.035);
      float effectiveR = rGZ + (macroNoise - 0.5) * max(16.0, cRad * 0.24);

      // Outer bleached ash halo
      float bleach = (1.0 - smoothstep(sRad * 0.35, sRad, effectiveR)) * uThermalDose * 0.34;
      albedo = mix(albedo, vec3(0.56, 0.53, 0.48), bleach);

      // Inner charred black-slag collar
      float charMask = (1.0 - smoothstep(cRad * 0.92, cRad * 1.82, effectiveR)) * uThermalDose;
      vec3 charCol = mix(vec3(0.07, 0.06, 0.055), vec3(0.16, 0.13, 0.11), cellNoise);
      albedo = mix(albedo, charCol, charMask * 0.88);

      // Jade-green glazed Trinitite core
      float trinMask = (1.0 - smoothstep(cRad * 0.62, cRad * 0.98, effectiveR)) * uCraterProgress;
      if (trinMask > 0.001) {
        vec3 trinJade = mix(vec3(0.19, 0.34, 0.21), vec3(0.46, 0.61, 0.42), cellNoise);
        trinJade = mix(trinJade, vec3(0.11, 0.15, 0.12), smoothstep(0.72, 0.95, macroNoise));
        albedo = mix(albedo, trinJade, trinMask * 0.92);
        specStrength = mix(specStrength, 0.58, trinMask);
        specPower = mix(specPower, 56.0, trinMask);

        float crack = smoothstep(0.28, 0.85, macroNoise + (cellNoise - 0.5) * 0.35);
        float heat = uTrinititeHeat * trinMask * (0.45 + 0.55 * crack);
        vec3 moltenCol = mix(vec3(0.95, 0.16, 0.02), vec3(1.0, 0.72, 0.24), clamp(heat * 1.4, 0.0, 1.0));
        moltenCol = mix(moltenCol, vec3(1.28, 1.22, 1.08), smoothstep(0.72, 1.0, heat));
        emissive += moltenCol * pow(max(0.0001, heat), 1.35) * 2.4;
      }
    }

    // Travelling radial Mach-stem shockwave ring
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
    vec3 skyAmb = mix(vec3(0.11, 0.16, 0.27), vec3(0.18, 0.24, 0.36), uDawnProgress);
    vec3 gndAmb = vec3(0.08, 0.065, 0.055);
    vec3 lighting = mix(gndAmb, skyAmb, N.y * 0.5 + 0.5) * 1.35;

    vec3 dawnDir = normalize(vec3(0.92, 0.26, -0.28));
    float dawnNdotL = max(0.0, dot(N, dawnDir));
    vec3 dawnCol = mix(vec3(0.95, 0.52, 0.30), vec3(1.0, 0.68, 0.44), uDawnProgress);
    lighting += dawnCol * dawnNdotL * mix(0.28, 0.52, uDawnProgress);

    if (uFlashIntensity > 0.001) {
      vec3 toBlast = uFireballPos - vWorldPos;
      float distBlast = length(toBlast);
      vec3 L = toBlast / max(distBlast, 0.001);
      float ndl = clamp(dot(N, L) * 0.82 + 0.24 * max(0.0, N.y), 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, distBlast) / 6800.0, 1.40));
      float closeBoost = 1.0 + 2.05 / (1.0 + distBlast / 650.0);
      vec3 blastLight = uFireballColor * uFlashIntensity * ndl * atten * closeBoost * 2.85;
      blastLight += vec3(0.52, 0.26, 0.82) * uVioletGlow * (0.25 + 0.75 * ndl) * atten * 0.72;

      vec3 H = normalize(L + V);
      float spec = pow(max(0.0001, dot(N, H)), specPower) * specStrength * uFlashIntensity * atten * 1.95;

      lighting += blastLight;
      emissive += uFireballColor * spec;
    }

    if (uFloodlightsOn > 0.01 && rGZ < 130.0) {
      float pool = exp(-pow(max(0.0001, rGZ) / 44.0, 1.75)) * uFloodlightsOn;
      float coreQ = rGZ / 18.0;
      float corePool = exp(-(coreQ * coreQ)) * uFloodlightsOn;
      lighting += vec3(1.15, 0.78, 0.42) * (pool * 0.95 + corePool * 1.15) * (0.4 + 0.6 * max(0.0, N.y));
      float towerAO = exp(-pow(max(0.0001, rGZ) / 5.2, 2.4)) * 0.35;
      lighting *= (1.0 - towerAO);
    }

    float dS10 = length(vWorldPos.xz - vec2(0.0, 9144.0));
    if (dS10 < 75.0) {
      lighting += vec3(0.95, 0.66, 0.34) * exp(-pow(max(0.0001, dS10) / 28.0, 1.8)) * 0.65;
    }
    float dRanch = length(vWorldPos.xz - vec2(1420.0, 2888.0));
    if (dRanch < 55.0) {
      lighting += vec3(0.95, 0.62, 0.28) * exp(-pow(max(0.0001, dRanch) / 22.0, 1.8)) * 0.42;
    }
    float dJumbo = length(vWorldPos.xz - vec2(-518.0, -518.0));
    if (dJumbo < 50.0) {
      lighting += vec3(0.95, 0.68, 0.36) * pFactor(dJumbo) * 0.48 * (1.0 - smoothstep(0.95, 1.15, uTime));
    }

    vec3 col = albedo * lighting + emissive;

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    float eastFactor = smoothstep(-0.35, 0.85, viewDir.x);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, eastFactor);
    float heightAtten = exp(-max(0.0, vWorldPos.y) / 6200.0);
    float fogAmount = 1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48) * (0.45 + 0.55 * heightAtten));
    fogAmount = clamp(fogAmount, 0.0, 0.90);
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
    fogZenith: THREE.Color,
    wallTime?: number
  ) => void;
  dispose: () => void;
}

export function createTerrainSystem(mapId: MapId = 'desert'): TerrainSystem {
  const isValley = mapId === 'river_valley';
  const group = new THREE.Group();
  group.name = isValley ? 'RiverValleyTerrain' : 'DesertTerrain';

  // Helper injected cleanly into TERRAIN_FRAG before compiling
  const terrainFragSource = TERRAIN_FRAG.replace(
    'pFactor(dJumbo)',
    'exp(-pow(max(0.0001, dJumbo) / 20.0, 1.8))'
  );

  const uniforms = {
    uTime: { value: -3.0 },
    uCraterProgress: { value: 0 },
    uCraterRadius: { value: 172 },
    uScorchRadius: { value: 740 },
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
    fragmentShader: terrainFragSource,
    uniforms,
    side: THREE.FrontSide,
  });

  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [material];

  // 7 concentric stepped microvoxel rings covering 270 km x 270 km (up to ±135 km for 50 Mt reach)
  const rings: Array<[number, number, number, number, number]> = [
    [220, 0, 2.5, 0.25, 4.0],
    [1100, 220, 11.0, 0.5, 6.0],
    [3800, 1100, 36.0, 1.5, 10.0],
    [12000, 3800, 110.0, 4.0, 24.0],
    [34000, 12000, 320.0, 20.0, 90.0],
    [76000, 34000, 720.0, 40.0, 220.0],
    [135000, 76000, 1400.0, 80.0, 380.0],
  ];

  for (let i = 0; i < rings.length; i++) {
    const [outerH, innerH, cell, yStep, skirt] = rings[i];
    const geo = buildVoxelTerrainPatch(0, 0, outerH, innerH, cell, yStep, skirt, mapId, 0, false);
    disposableGeos.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    mesh.frustumCulled = false;
    group.add(mesh);
  }

  // High-detail local 2.2 m / 3.5 m microvoxel ground pads beneath key sites & distant Colorado towns
  const localPads: Array<[number, number, number, number]> = [
    [SITES.jumbo.x, SITES.jumbo.z, 76, 2.2],
    [SITES.sheds.x, SITES.sheds.z, 84, 2.2],
    [SITES.ranch.x, SITES.ranch.z, 92, 2.2],
    [SITES.weststop.x, SITES.weststop.z, 86, 2.2],
    [SITES.highway4k.x, SITES.highway4k.z, 105, 2.2],
    [SITES.northsiding.x, SITES.northsiding.z, 86, 2.2],
    [SITES.s10000.x, SITES.s10000.z, 98, 2.2],
    [SITES.w10000.x, SITES.w10000.z, 88, 2.2],
    [SITES.n10000.x, SITES.n10000.z, 88, 2.2],
    [SITES.southstation.x, SITES.southstation.z, 80, 2.2],
    [SITES.town.x, SITES.town.z, 125, 2.2],
    [SITES.co_starkville.x, SITES.co_starkville.z, 165, 3.0],
    [SITES.co_salida.x, SITES.co_salida.z, 165, 3.0],
    [SITES.co_silverton.x, SITES.co_silverton.z, 165, 3.0],
    [SITES.co_trinidad.x, SITES.co_trinidad.z, 165, 3.0],
  ];
  for (const [px, pz, half, cell] of localPads) {
    const padOffset = half >= 150 ? 0.24 : 0.14;
    const geo = buildVoxelTerrainPatch(px, pz, half, 0, cell, 0.25, 3.0, mapId, padOffset, true);
    disposableGeos.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    group.add(mesh);
  }

  // ---- River Valley Water Surface Mesh ----
  const waterUniforms = {
    uWallTime: { value: 0 },
    uDawnProgress: uniforms.uDawnProgress,
    uShockRadius: uniforms.uShockRadius,
    uShockAlpha: uniforms.uShockAlpha,
    uFireballRadius: { value: 0 },
    uFireballPos: uniforms.uFireballPos,
    uFireballColor: uniforms.uFireballColor,
    uFlashIntensity: uniforms.uFlashIntensity,
    uFogHorizonWest: uniforms.uFogHorizonWest,
    uFogHorizonEast: uniforms.uFogHorizonEast,
  };

  if (isValley) {
    const waterGeo = buildRiverWaterGeo();
    disposableGeos.push(waterGeo);
    const waterMat = new THREE.ShaderMaterial({
      uniforms: waterUniforms,
      transparent: true,
      depthWrite: true,
      vertexShader: /* glsl */ `
        uniform float uWallTime;
        uniform float uShockRadius;
        uniform float uShockAlpha;
        varying vec3 vWorldPos;
        varying float vDist;
        varying vec2 vUv;
        void main() {
          vUv = uv;
          vec4 wp = modelMatrix * vec4(position, 1.0);
          float rGZ = length(wp.xz);
          float ripple = sin(wp.x * 0.24 + uWallTime * 2.3) * cos(wp.z * 0.22 - uWallTime * 1.9) * 0.08;
          if (uShockAlpha > 0.01 && uShockRadius > 20.0) {
            float dS = (rGZ - uShockRadius) / max(12.0, uShockRadius * 0.02);
            ripple += exp(-(dS * dS)) * 0.42 * uShockAlpha;
          }
          wp.y += ripple;
          vWorldPos = wp.xyz;
          vec4 mv = viewMatrix * wp;
          vDist = -mv.z;
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uWallTime;
        uniform float uDawnProgress;
        uniform float uShockRadius;
        uniform float uShockAlpha;
        uniform float uFireballRadius;
        uniform vec3 uFireballPos;
        uniform vec3 uFireballColor;
        uniform float uFlashIntensity;
        uniform vec3 uFogHorizonWest;
        uniform vec3 uFogHorizonEast;
        varying vec3 vWorldPos;
        varying float vDist;
        varying vec2 vUv;

        void main() {
          float rGZ = length(vWorldPos.xz);
          if (uFireballRadius > 2.0 && rGZ < uFireballRadius * 0.96) discard;

          vec3 V = normalize(cameraPosition - vWorldPos);
          // Animated river current ripples
          float flow = vUv.y * 0.35 - uWallTime * 2.6;
          float wave1 = sin(vUv.x * 0.65 + flow) * cos(vUv.y * 0.55 - uWallTime * 1.8);
          float wave2 = sin(vUv.x * 1.35 - uWallTime * 2.1 + vUv.y * 0.9);
          vec3 N = normalize(vec3((wave1 + wave2 * 0.5) * 0.14, 1.0, (wave1 - wave2 * 0.5) * 0.14));

          float fresnel = pow(max(0.0001, 1.0 - max(0.0, dot(N, V))), 3.2);
          vec3 skyRefl = mix(vec3(0.16, 0.25, 0.34), vec3(0.38, 0.42, 0.46), smoothstep(-0.3, 0.85, V.x) * 0.5 + uDawnProgress * 0.3);
          vec3 deepWater = vec3(0.05, 0.14, 0.18);
          vec3 col = mix(deepWater, skyRefl, clamp(fresnel * 0.85 + 0.18, 0.0, 0.92));

          // Dawn sheen + fireball blinding reflection on water
          vec3 dawnDir = normalize(vec3(0.92, 0.22, -0.28));
          vec3 Hd = normalize(dawnDir + V);
          col += vec3(0.98, 0.64, 0.38) * pow(max(0.0001, dot(N, Hd)), 42.0) * (0.3 + 0.5 * uDawnProgress);

          if (uFlashIntensity > 0.001) {
            vec3 toB = uFireballPos - vWorldPos;
            float dB = length(toB);
            vec3 L = toB / max(dB, 0.001);
            vec3 H = normalize(L + V);
            float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 6800.0, 1.35));
            float spec = pow(max(0.0001, dot(N, H)), 52.0);
            col += uFireballColor * uFlashIntensity * atten * (0.45 + spec * 3.4);
          }

          // Boiling steam rim & shockwave whitewater ring
          if (uFireballRadius > 2.0) {
            float steamRim = 1.0 - smoothstep(uFireballRadius * 0.96, uFireballRadius * 1.18, rGZ);
            col = mix(col, vec3(0.95, 0.92, 0.88), steamRim * 0.72);
          }
          if (uShockAlpha > 0.005 && uShockRadius > 20.0) {
            float dS = (rGZ - uShockRadius) / max(10.0, uShockRadius * 0.025);
            float foam = exp(-(dS * dS)) * uShockAlpha;
            col = mix(col, vec3(0.92, 0.96, 1.0), foam * 0.82);
          }

          vec3 viewDir = normalize(vWorldPos - cameraPosition);
          vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
          float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
          gl_FragColor = vec4(mix(col, fogCol, fogAmt), 0.92);
        }
      `,
    });
    disposableMats.push(waterMat);
    const waterMesh = new THREE.Mesh(waterGeo, waterMat);
    waterMesh.frustumCulled = false;
    group.add(waterMesh);
  }

  // ---- Instanced Microvoxel Flora (Creosote/Yucca/Rocks OR Forested Trees) ----
  const scrubUniforms = {
    uWallTime: { value: 0 },
    uShockRadius: uniforms.uShockRadius,
    uScorchRadius: uniforms.uScorchRadius,
    uBlowdownRadius: { value: 760 },
    uDamageRadius: { value: 1850 },
    uGustRadius: { value: 5200 },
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
  scrubGeo.translate(0, 0.5, 0);
  disposableGeos.push(scrubGeo);

  const scrubCount = isValley ? 2600 : 3800;
  const scrubMat = new THREE.ShaderMaterial({
    uniforms: scrubUniforms,
    vertexShader: /* glsl */ `
      attribute vec3 aOffset;
      attribute vec3 aScale;
      attribute vec3 aColor;
      attribute float aKind; // 0 = rock (rigid), 1 = scrub (flattens & chars)
      uniform float uShockRadius;
      uniform float uScorchRadius;
      uniform float uFireballRadius;
      uniform float uThermalDose;
      varying vec3 vColor;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vDist;

      void main() {
        float dCam = length(aOffset.xz - cameraPosition.xz);
        if (dCam > 12000.0) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          return;
        }
        float rGZ = length(aOffset.xz);
        float vaporized = step(rGZ, uFireballRadius * 1.05 + 4.0) * step(1.0, uFireballRadius);
        vec3 p = position * aScale * (1.0 - vaporized);
        vec3 n = normal;

        float charAmt = 0.0;
        if (aKind > 0.5) {
          float passed = smoothstep(rGZ - 8.0, rGZ + 35.0, uShockRadius);
          float strength = clamp(1.0 - rGZ / max(1200.0, uScorchRadius * 2.5), 0.0, 1.0);
          float bend = passed * strength;
          vec2 outDir = rGZ > 0.1 ? aOffset.xz / rGZ : vec2(1.0, 0.0);
          p.xz += outDir * p.y * bend * 1.45;
          p.y *= (1.0 - bend * 0.72);
          charAmt = (1.0 - smoothstep(uScorchRadius * 0.35, uScorchRadius * 1.35, rGZ)) * uThermalDose;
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
          float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 6400.0, 1.40));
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
        float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
        gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
      }
    `,
  });
  disposableMats.push(scrubMat);

  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = scrubGeo.index;
  instGeo.attributes.position = scrubGeo.attributes.position;
  instGeo.attributes.normal = scrubGeo.attributes.normal;
  disposableGeos.push(instGeo);

  const offsets = new Float32Array(scrubCount * 3);
  const scales = new Float32Array(scrubCount * 3);
  const cols = new Float32Array(scrubCount * 3);
  const kinds = new Float32Array(scrubCount);

  const rand = mulberry32(isValley ? 99450716 : 19450716);
  const palScrub = isValley
    ? [0x3d5832, 0x324a29, 0x4b683c, 0x526b42]
    : [0x444e38, 0x38412e, 0x525c44, 0x5d5841, 0x4c543e];
  const palRock = isValley
    ? [0x686b66, 0x585c57, 0x777973, 0x4f534e]
    : [0x7c6c5d, 0x6b5d51, 0x8d7b6a, 0x5f5349];

  const clusters: Array<[number, number, number, number, number]> = [
    [0, 0, 28, 220, 0.22],
    [SITES.jumbo.x, SITES.jumbo.z, 24, 160, 0.09],
    [SITES.sheds.x, SITES.sheds.z, 28, 175, 0.09],
    [SITES.ranch.x, SITES.ranch.z, 32, 185, 0.09],
    [SITES.weststop.x, SITES.weststop.z, 32, 185, 0.06],
    [SITES.northsiding.x, SITES.northsiding.z, 32, 185, 0.06],
    [SITES.s10000.x, SITES.s10000.z, 36, 195, 0.08],
    [SITES.w10000.x, SITES.w10000.z, 36, 200, 0.05],
    [SITES.n10000.x, SITES.n10000.z, 36, 200, 0.05],
    [0, 0, 220, 4200, 0.14],
    [0, 0, 4200, 9500, 0.07],
  ];

  let placed = 0;
  let guard = 0;
  while (placed < scrubCount && guard < scrubCount * 5) {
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
    if (getRoadMask(x, z) > 0.25 || getHighwayMask(x, z) > 0.15) continue;
    if (isValley && getRiverMask(x, z, mapId) > 0.05) continue;

    const y = getContinuousTerrainHeight(x, z, mapId) - 0.08;
    const isRock = rand() < (isValley ? 0.42 : 0.34);
    const isYucca = !isValley && !isRock && rand() < 0.12;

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
  instGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 24000);

  const scrubMesh = new THREE.Mesh(instGeo, scrubMat);
  scrubMesh.frustumCulled = false;
  group.add(scrubMesh);

  // ---- Instanced Composite Microvoxel Forest Trees (river_valley only) ----
  if (isValley) {
    const baseTreeGeo = buildCompositeTreeGeometry();
    disposableGeos.push(baseTreeGeo);

    const treeCount = 9000;
    const tOffsets = new Float32Array(treeCount * 3);
    const tScales = new Float32Array(treeCount * 3);
    const tTints = new Float32Array(treeCount * 3);
    const tYaws = new Float32Array(treeCount);
    const tSeeds = new Float32Array(treeCount * 2);

    const treeClearings: Array<[number, number, number]> = [
      [0, 0, 74],
      [SITES.jumbo.x, SITES.jumbo.z, 38],
      [SITES.sheds.x, SITES.sheds.z, 44],
      [SITES.ranch.x, SITES.ranch.z, 46],
      [SITES.town.x, SITES.town.z, 114],
      [SITES.weststop.x, SITES.weststop.z, 48],
      [SITES.highway4k.x, SITES.highway4k.z, 36],
      [SITES.northsiding.x, SITES.northsiding.z, 48],
      [SITES.s10000.x, SITES.s10000.z, 68],
      [SITES.w10000.x, SITES.w10000.z, 54],
      [SITES.n10000.x, SITES.n10000.z, 54],
      [SITES.southstation.x, SITES.southstation.z, 44],
      [SITES.co_starkville.x, SITES.co_starkville.z, 130],
      [SITES.co_salida.x, SITES.co_salida.z, 130],
      [SITES.co_silverton.x, SITES.co_silverton.z, 130],
      [SITES.co_trinidad.x, SITES.co_trinidad.z, 130],
      [-120, 4600, 46],
      [1580, -320, 30],
      [0, -800, 26],
      [-325, 155, 34], // Sawmill clearing
      [-260, 0, 42], // Bridge 1
      [440, -440, 42], // Bridge 2
      [0, -286, 34], // Bridge 3
      [-4772, 4372, 42], // Bridge 4
    ];

    const treeZones: Array<[number, number, number, number, number]> = [
      [-260, 0, 42, 520, 0.05], // West river corridor near GZ
      [440, -440, 40, 520, 0.05], // East Pine Creek corridor
      [-4772, 4372, 42, 620, 0.04], // West Timber Creek corridor
      [0, 0, 85, 1600, 0.14], // Dense inner forest & blowdown showcase zone
      [SITES.town.x, SITES.town.z, 114, 720, 0.05], // Town woodland belt
      [SITES.ranch.x, SITES.ranch.z, 46, 600, 0.03], // Ranch groves
      [SITES.weststop.x, SITES.weststop.z, 50, 580, 0.03], // West Stop pines
      [SITES.northsiding.x, SITES.northsiding.z, 50, 580, 0.03], // North Siding pines
      [SITES.s10000.x, SITES.s10000.z, 70, 680, 0.03], // S-10000 pine belt
      [SITES.co_starkville.x, SITES.co_starkville.z, 140, 1200, 0.04],
      [SITES.co_salida.x, SITES.co_salida.z, 140, 1200, 0.04],
      [SITES.co_silverton.x, SITES.co_silverton.z, 140, 1200, 0.04],
      [SITES.co_trinidad.x, SITES.co_trinidad.z, 140, 1200, 0.04],
      [0, 0, 1600, 6200, 0.18], // Broad mid-valley timberland
      [0, 0, 6200, 24000, 0.21], // Outer valley & mountain timber slopes
    ];

    const palTree = [0x33532d, 0x2c4827, 0x3b5e32, 0x456638, 0x274023, 0x365934];
    const tRand = mulberry32(45071999);
    let tPlaced = 0;
    let tGuard = 0;

    while (tPlaced < treeCount && tGuard < treeCount * 8) {
      tGuard++;
      const pick = tRand();
      let acc = 0;
      let zone = treeZones[0];
      for (const zc of treeZones) {
        acc += zc[4];
        if (pick <= acc) {
          zone = zc;
          break;
        }
      }
      const ang = tRand() * Math.PI * 2;
      const rad = zone[2] + Math.sqrt(tRand()) * (zone[3] - zone[2]);
      const x = zone[0] + Math.cos(ang) * rad;
      const z = zone[1] + Math.sin(ang) * rad;

      if (getRoadMask(x, z) > 0.12 || getHighwayMask(x, z) > 0.12) continue;
      if (getRiverMask(x, z, mapId) > 0.03) continue;

      let blocked = false;
      for (let i = 0; i < treeClearings.length; i++) {
        const [cx, cz, cr] = treeClearings[i];
        if (Math.hypot(x - cx, z - cz) < cr) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;

      const y = getContinuousTerrainHeight(x, z, mapId) - 0.15;
      if (y < WATER_Y + 0.35 || y > 480) continue;

      const outerBoost = Math.hypot(x, z) > 1600 ? 1.12 : 1.0;
      const h = (7.5 + tRand() * 13.5) * outerBoost;
      const w = h * (0.46 + tRand() * 0.26);
      tOffsets[tPlaced * 3] = x;
      tOffsets[tPlaced * 3 + 1] = y;
      tOffsets[tPlaced * 3 + 2] = z;
      tScales[tPlaced * 3] = w;
      tScales[tPlaced * 3 + 1] = h;
      tScales[tPlaced * 3 + 2] = w;

      _tmpCol.setHex(palTree[Math.floor(tRand() * palTree.length)]);
      tTints[tPlaced * 3] = _tmpCol.r * 1.45;
      tTints[tPlaced * 3 + 1] = _tmpCol.g * 1.45;
      tTints[tPlaced * 3 + 2] = _tmpCol.b * 1.45;
      tYaws[tPlaced] = tRand() * Math.PI * 2;
      tSeeds[tPlaced * 2] = tRand();
      tSeeds[tPlaced * 2 + 1] = tRand();
      tPlaced++;
    }

    const treeInstGeo = new THREE.InstancedBufferGeometry();
    treeInstGeo.index = baseTreeGeo.index;
    treeInstGeo.attributes.position = baseTreeGeo.attributes.position;
    treeInstGeo.attributes.normal = baseTreeGeo.attributes.normal;
    treeInstGeo.attributes.color = baseTreeGeo.attributes.color;
    treeInstGeo.attributes.aPart = baseTreeGeo.attributes.aPart;
    treeInstGeo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(tOffsets, 3));
    treeInstGeo.setAttribute('aScale', new THREE.InstancedBufferAttribute(tScales, 3));
    treeInstGeo.setAttribute('aTint', new THREE.InstancedBufferAttribute(tTints, 3));
    treeInstGeo.setAttribute('aYaw', new THREE.InstancedBufferAttribute(tYaws, 1));
    treeInstGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(tSeeds, 2));
    treeInstGeo.instanceCount = tPlaced;
    treeInstGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 20, 0), 98000);
    disposableGeos.push(treeInstGeo);

    const treeMat = new THREE.ShaderMaterial({
      uniforms: scrubUniforms,
      vertexShader: /* glsl */ `
        attribute vec3 color;
        attribute float aPart;
        attribute vec3 aOffset;
        attribute vec3 aScale;
        attribute vec3 aTint;
        attribute float aYaw;
        attribute vec2 aSeed;
        uniform float uWallTime;
        uniform float uShockRadius;
        uniform float uScorchRadius;
        uniform float uBlowdownRadius;
        uniform float uDamageRadius;
        uniform float uGustRadius;
        uniform float uFireballRadius;
        uniform float uThermalDose;
        varying vec3 vColor;
        varying vec3 vEmissive;
        varying vec3 vNormal;
        varying vec3 vWorldPos;
        varying float vDist;

        void main() {
          float dCam = length(aOffset.xz - cameraPosition.xz);
          if (dCam > 19000.0) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
          }
          float rGZ = length(aOffset.xz);
          float vaporized = step(rGZ, uFireballRadius * 1.08 + 5.0) * step(1.0, uFireballRadius);
          float isFoliage = step(0.5, aPart);

          float passed = smoothstep(rGZ - 8.0, rGZ + 30.0, uShockRadius);
          float blastFront = smoothstep(rGZ - 10.0, rGZ + 14.0, uShockRadius) *
                             (1.0 - smoothstep(rGZ + 14.0, rGZ + 210.0, uShockRadius));

          float snapMask = 1.0 - smoothstep(
            uBlowdownRadius * (0.68 + aSeed.x * 0.42),
            uBlowdownRadius * (1.18 + aSeed.x * 0.35),
            rGZ
          );
          float heavyMask = 1.0 - smoothstep(
            uDamageRadius * (0.72 + aSeed.y * 0.35),
            uDamageRadius * (1.35 + aSeed.y * 0.35),
            rGZ
          );
          float gustMask = 1.0 - smoothstep(uGustRadius * 0.50, uGustRadius * 1.25, rGZ);

          // Supersonic blast wind strips & shears needles downwind
          float stripAmt = passed * isFoliage * clamp(snapMask * 0.88 + heavyMask * 0.54, 0.0, 0.90);
          vec3 localP = position * aScale * (1.0 - vaporized);
          if (isFoliage > 0.5) {
            localP.xz *= (1.0 - stripAmt * (0.68 + 0.24 * aSeed.y));
            localP.y = mix(localP.y, position.y * aScale.y * 0.88, stripAmt * 0.35);
          }

          // Rotate around Y
          float cs = cos(aYaw);
          float sn = sin(aYaw);
          vec3 pr = vec3(localP.x * cs - localP.z * sn, localP.y, localP.x * sn + localP.z * cs);
          vec3 nr = vec3(normal.x * cs - normal.z * sn, normal.y, normal.x * sn + normal.z * cs);

          // Radial blast direction with subtle natural scatter
          vec2 outDir = rGZ > 0.1 ? aOffset.xz / rGZ : vec2(1.0, 0.0);
          float scatter = (aSeed.y - 0.5) * 0.30 * (0.3 + 0.7 * snapMask);
          float csS = cos(scatter);
          float snS = sin(scatter);
          vec2 blastDir = vec2(outDir.x * csS - outDir.y * snS, outDir.x * snS + outDir.y * csS);

          // Dynamic shock-front whip + rigid stump-hinge blowdown snap
          float fallAngle =
            snapMask * (1.42 + aSeed.x * 0.08) +
            (1.0 - snapMask) * heavyMask * (0.42 + aSeed.x * 0.58) +
            (1.0 - heavyMask) * gustMask * (0.06 + aSeed.y * 0.16);
          float whipPhase = clamp((uShockRadius - rGZ) * 0.075, 0.0, 6.28318);
          float whip = blastFront * (0.18 + 0.38 * max(heavyMask, gustMask)) * sin(whipPhase + aSeed.x * 2.2);
          float theta = clamp(passed * fallAngle + whip * (1.0 - snapMask * 0.55), 0.0, 1.51);

          float hingeY = (0.13 + aSeed.x * 0.09) * aScale.y;
          if (pr.y > hingeY && theta > 0.001) {
            float dy = pr.y - hingeY;
            float radXZ = dot(pr.xz, blastDir);
            vec2 perpDir = vec2(-blastDir.y, blastDir.x);
            float perpXZ = dot(pr.xz, perpDir);
            float csT = cos(theta);
            float snT = sin(theta);
            float newRad = radXZ * csT + dy * snT;
            float newY = max(0.08, hingeY + dy * csT - radXZ * snT);
            pr.xz = blastDir * newRad + perpDir * perpXZ;
            pr.y = newY;

            // Transient downwind shear during shock wave passage
            pr.xz += blastDir * (blastFront * isFoliage * max(heavyMask, snapMask) * aScale.y * 0.22);

            float nRad = dot(nr.xz, blastDir);
            float nPerp = dot(nr.xz, perpDir);
            nr = vec3(
              blastDir.x * (nRad * csT + nr.y * snT) + perpDir.x * nPerp,
              nr.y * csT - nRad * snT,
              blastDir.y * (nRad * csT + nr.y * snT) + perpDir.y * nPerp
            );
          }

          vec3 wp = aOffset + pr;
          // Directional thermal charring & pre-shock canopy pyrolysis (snuffed out by blast wind)
          float gzFacing = clamp(dot(normalize(nr.xz + vec2(0.0001)), -outDir) * 0.65 + 0.35, 0.0, 1.0);
          float scorch = (1.0 - smoothstep(uScorchRadius * 0.28, uScorchRadius * 1.45, rGZ)) * uThermalDose;
          float fireZone = (1.0 - smoothstep(uScorchRadius * 0.18, uScorchRadius * 0.92, rGZ)) * uThermalDose;
          vec3 baseCol = color * mix(vec3(1.0), aTint, isFoliage);
          vec3 charCol = mix(vec3(0.11, 0.085, 0.065), vec3(0.055, 0.048, 0.045), isFoliage);
          vColor = mix(
            baseCol,
            charCol,
            clamp(scorch * (0.55 + 0.45 * isFoliage) * (0.45 + 0.55 * gzFacing), 0.0, 0.94)
          );

          float flicker = 0.78 + 0.22 * sin(uWallTime * 11.0 + aSeed.x * 37.0 + aSeed.y * 19.0);
          float preShockFire =
            fireZone * isFoliage * (1.0 - passed * 0.88) * (0.45 + 0.55 * gzFacing) * flicker;
          float postShockEmber =
            fireZone *
            (0.22 + 0.35 * (1.0 - isFoliage)) *
            passed *
            (1.0 - smoothstep(uScorchRadius * 0.65, uScorchRadius * 1.15, rGZ));
          vEmissive =
            vec3(1.25, 0.46, 0.08) * preShockFire * 1.35 +
            vec3(0.75, 0.18, 0.03) * postShockEmber * 0.55;

          vNormal = normalize(nr);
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
        uniform float uDawnProgress;
        uniform vec3 uFogHorizonWest;
        uniform vec3 uFogHorizonEast;
        varying vec3 vColor;
        varying vec3 vEmissive;
        varying vec3 vNormal;
        varying vec3 vWorldPos;
        varying float vDist;

        void main() {
          vec3 N = normalize(vNormal);
          vec3 amb = mix(vec3(0.07, 0.08, 0.07), vec3(0.14, 0.20, 0.28), N.y * 0.5 + 0.5) * 1.35;
          vec3 dawnDir = normalize(vec3(0.92, 0.26, -0.28));
          vec3 light = amb + vec3(0.98, 0.62, 0.40) * max(0.0, dot(N, dawnDir)) * mix(0.30, 0.56, uDawnProgress);

          if (uFlashIntensity > 0.001) {
            vec3 toB = uFireballPos - vWorldPos;
            float dB = length(toB);
            float ndl = clamp(dot(N, toB / max(dB, 0.001)) * 0.85 + 0.2, 0.0, 1.0);
            float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 6400.0, 1.40));
            light += uFireballColor * uFlashIntensity * ndl * atten * 3.8;
          }

          vec3 col = vColor * light + vEmissive;
          vec3 viewDir = normalize(vWorldPos - cameraPosition);
          vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
          float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 78000.0, 1.48)), 0.0, 0.90);
          gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
        }
      `,
    });
    disposableMats.push(treeMat);

    const treeMesh = new THREE.Mesh(treeInstGeo, treeMat);
    treeMesh.frustumCulled = false;
    group.add(treeMesh);
  }

  const update = (
    blast: BlastState,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color,
    wallTime = 0
  ) => {
    uniforms.uTime.value = blast.t;
    uniforms.uCraterProgress.value = blast.craterProgress;
    uniforms.uCraterRadius.value = blast.craterRadius;
    uniforms.uScorchRadius.value = blast.scorchRadius;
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

    waterUniforms.uWallTime.value = wallTime;
    scrubUniforms.uWallTime.value = wallTime;
    const blastScale = Math.cbrt(Math.max(0.001, blast.yieldKt) / YIELD_KT);
    scrubUniforms.uBlowdownRadius.value = 760.0 * blastScale;
    scrubUniforms.uDamageRadius.value = 1850.0 * blastScale;
    scrubUniforms.uGustRadius.value = 5200.0 * blastScale;
    const earlyR = blast.detonated ? Math.min(blast.craterRadius * 1.45, blast.earlyFireballRadius) : 0;
    scrubUniforms.uFireballRadius.value = earlyR;
    waterUniforms.uFireballRadius.value = earlyR;
  };

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
  };

  return { group, update, dispose };
}
