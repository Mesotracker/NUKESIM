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
import type { ForestFireState } from './fire';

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
export const METRO_RIVER_X = -1560.0;

/**
 * Returns true if integer 120 m city grid cell (gx, gz) is a designated municipal or suburban park.
 */
export function isCityParkCell(gx: number, gz: number): boolean {
  // Emerald Central Park (360 m x 360 m)
  if (gx >= 2 && gx <= 4 && gz >= 2 && gz <= 4) return true;
  // North Oaks Neighborhood Park
  if (gx >= -1 && gx <= 0 && gz >= -24 && gz <= -23) return true;
  // Westpark Creek Park
  if (gx === -22 && gz >= 2 && gz <= 3) return true;
  // Eastview Community Park
  if (gx >= 22 && gx <= 23 && gz >= -2 && gz <= -1) return true;
  // Southgate Memorial Park
  if (gx >= -3 && gx <= -2 && gz >= 21 && gz <= 22) return true;
  // Outer East Meadow Park
  if (gx >= 38 && gx <= 39 && gz >= -3 && gz <= -2) return true;
  // Outer North Oaks Park
  if (gx >= -1 && gx <= 0 && gz >= -40 && gz <= -39) return true;
  // State University Quad Park
  if (gx === -9 && gz >= -10 && gz <= -9) return true;
  return false;
}

export function isCityBridgeZ(kz: number): boolean {
  return (
    kz === 0 ||
    kz === 4 ||
    kz === -4 ||
    kz === 8 ||
    kz === -8 ||
    kz === 16 ||
    kz === -16 ||
    kz === 24 ||
    kz === -24 ||
    kz === 32 ||
    kz === -32
  );
}

/**
 * Returns [0..1] paved city road / sidewalk mask for the 120 m urban & suburban grid.
 */
export function getCityStreetMask(x: number, z: number): number {
  if (Math.abs(x) > 7680 || Math.abs(z) > 7680) return 0;
  if (Math.abs(x - HIGHWAY_X) < 52) return 0;
  // Stadium & Regional Airport superblocks (internal cross-streets suppressed; perimeter roads kept)
  if (x > -955 && x < -725 && z > 965 && z < 1195) return 0;
  if (x > 2765 && x < 3595 && z > -2875 && z < -1925) return 0;
  const r = Math.hypot(x, z);
  if (r < 126) return 1.0; // Grand Civic Plaza paving

  const kx = Math.round(x / 120);
  const kz = Math.round(z / 120);
  const gx = Math.floor(x / 120);
  const gz = Math.floor(z / 120);

  const dx = Math.abs(x - kx * 120);
  const dz = Math.abs(z - kz * 120);

  const tierWidth = (k: number) => {
    const ak = Math.abs(k);
    if (ak % 10 === 0) return 17.5;
    if (ak % 2 === 0) return 12.0;
    return 8.2;
  };

  let onX = false;
  if (dx < 18.0 && Math.abs(kx * 120 - METRO_RIVER_X) > 38) {
    const leftPark = isCityParkCell(kx - 1, gz);
    const rightPark = isCityParkCell(kx, gz);
    if (!(leftPark && rightPark) && dx < tierWidth(kx)) {
      onX = true;
    }
  }

  let onZ = false;
  if (dz < 18.0) {
    const topPark = isCityParkCell(gx, kz - 1);
    const botPark = isCityParkCell(gx, kz);
    const overRiver = Math.abs(x - METRO_RIVER_X) < 42 && !isCityBridgeZ(kz);
    if (!(topPark && botPark) && !overRiver && dz < tierWidth(kz)) {
      onZ = true;
    }
  }

  return onX || onZ ? 1.0 : 0.0;
}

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
 * Returns [0..1] river water/channel mask (> 0.38 is submerged channel) for river_valley or city.
 */
export function getRiverMask(x: number, z: number, mapId: MapId = 'desert'): number {
  if (mapId === 'city') {
    const dMetro = Math.abs(x - METRO_RIVER_X);
    if (dMetro > 44) return 0;
    const endFade = 1.0 - smoothstep(14500, 17500, Math.abs(z));
    return (1.0 - smoothstep(26.0, 42.0, dMetro)) * endFade;
  }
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
  const isCity = mapId === 'city';

  // Subtle basin / valley undulations
  const nBroad = (fbm2D(x * 0.00018 + 3.1, z * 0.00018 + 7.4, 4) - 0.5) * (isValley ? 34.0 : 28.0);
  const nMid = (fbm2D(x * 0.0009 - 5.2, z * 0.0009 + 2.8, 3) - 0.5) * (isValley ? 6.2 : 4.5);
  const nFine = (noise2D(x * 0.0065 + 1.7, z * 0.0065 - 8.3) - 0.5) * 0.85;

  // Flat inner floor around Ground Zero (or wide flat metropolis grade out to 8.4 km)
  const basinFlat = isCity ? smoothstep(8400, 12200, r) : smoothstep(260, 2200, r);
  let h = (nBroad + nMid) * basinFlat + nFine * (isCity ? smoothstep(7800, 10400, r) : smoothstep(55, 220, r));

  if (isValley) {
    // Gentle valley walls sloping slightly higher away from the river corridor
    const dRiv = Math.abs(x - getMainRiverX(z));
    h += smoothstep(900, 5200, dRiv) * 14.0;
  } else if (!isCity) {
    // Gentle dip for desert arroyo washes
    h -= getArroyoMask(x, z) * 2.4;
  }

  // Gentle rise moving south toward S-10000 (kept outside city suburbs in city mode)
  h += (isCity ? smoothstep(8600, 14000, z) : smoothstep(4500, 11000, z)) * 14.0;

  // Smooth sculptural eastern escarpment / Timberline massif (pushed further out in City mode)
  const ridgeWarp = (fbm2D(z * 0.00018 + 19.0, 2.3, 4) - 0.5) * 3200;
  const mtnEastBase = isCity ? 12400 : 9600;
  const oscuraX = x - (mtnEastBase + ridgeWarp);
  if (oscuraX > -2800) {
    const t = clamp((oscuraX + 2800) / 8600, 0, 1.5);
    const baseMassif = Math.pow(clamp(t, 0, 1), 1.45) * 860;
    const ridgeSample = fbm2D(x * 0.00024 + 4.1, z * 0.00024 - 1.9, 4);
    const roundedRidge = Math.pow(1.0 - Math.abs(ridgeSample * 2.0 - 1.0), 1.35);
    const subRoll = (fbm2D(x * 0.00055 - 2.3, z * 0.00055 + 6.1, 3) - 0.5) * 140;
    const peakBoost =
      Math.exp(-Math.pow((z + 1800) / 6200, 2)) * 280 +
      Math.exp(-Math.pow((z - 6800) / 5600, 2)) * 210;
    const mask = smoothstep(-2800, 1800, oscuraX);
    h += Math.max(0, (baseMassif * (0.55 + 0.65 * roundedRidge) + peakBoost * (0.65 + 0.55 * ridgeSample) + subRoll) * mask);
  }

  // Smooth western mountain spine (eroded foothills + rolling alpine ridges)
  if (x < (isCity ? -12000 : -9400)) {
    const wanderingFront = (fbm2D(z * 0.00019 + 13.7, 2.4, 3) - 0.5) * 2200;
    const depth = -x - (isCity ? 12800 : 10300) + wanderingFront;
    if (depth > 0) {
      const foothill = smoothstep(0, 5600, depth);
      const spine = smoothstep(2800, 12800, depth);
      const ridgeN = fbm2D(z * 0.00022 + 7.2, x * 0.00018 - 3.6, 4);
      const ridgeCrest = Math.pow(1.0 - Math.abs(ridgeN * 2.0 - 1.0), 1.4);
      const saddle = fbm2D(z * 0.00048 - 1.4, x * 0.00032 + 5.1, 3);
      h += foothill * (180 + ridgeN * 280) + spine * (220 + ridgeCrest * 390 + saddle * 180);
    }
  }

  // Open North-South valley corridor mask: keeps the central basin & Colorado Front Range highway corridor
  // (x in ~[-7600, +6200]) clear of tall mountain walls so distant towns never sit behind obstructing ridges
  // and always have an unobstructed horizon view toward Ground Zero.
  const valleyOpenCorridor =
    1.0 - smoothstep(-9200, -6800, x) * (1.0 - smoothstep(4200, 8200, x));

  // Northward mesas / Front Range foothills (smooth layered massifs, zero stair-step spikes)
  if (z < (isCity ? -12200 : -9700) && valleyOpenCorridor > 0.001) {
    const wanderingFront = (fbm2D(x * 0.00018 - 6.1, 8.8, 3) - 0.5) * 2400;
    const depth = -z - (isCity ? 13200 : 10800) + wanderingFront;
    if (depth > 0) {
      const mesa = smoothstep(0, 6200, depth);
      const farSpine = smoothstep(3800, 13600, depth);
      const ridge = fbm2D(x * 0.00021 - 12.0, z * 0.00015 + 5.8, 4);
      const crest = Math.pow(1.0 - Math.abs(ridge * 2.0 - 1.0), 1.35);
      const roll = fbm2D(x * 0.00046 + 3.2, z * 0.00035 - 4.4, 3);
      const rawMesa = mesa * (170 + ridge * 310) + farSpine * (180 + crest * 380 + roll * 140);
      h += rawMesa * valleyOpenCorridor;
    }
  }

  // Southern distant rim (flanking east & west beyond the open valley corridor)
  if (z > (isCity ? 13200 : 11000) && valleyOpenCorridor > 0.001) {
    const wanderingFront = (fbm2D(x * 0.00019 + 2.7, -9.1, 3) - 0.5) * 1900;
    const depth = z - (isCity ? 14200 : 12200) + wanderingFront;
    if (depth > 0) {
      const foothill = smoothstep(0, 6400, depth);
      const distant = smoothstep(3800, 13800, depth);
      const ridge = fbm2D(x * 0.00023 + 4.8, z * 0.00019 + 11.0, 4);
      const crest = Math.pow(1.0 - Math.abs(ridge * 2.0 - 1.0), 1.35);
      h += (foothill * (150 + ridge * 280) + distant * (160 + crest * 360)) * valleyOpenCorridor;
    }
  }

  // Broad outer highland & distant Colorado Front Range mountains flanking east/west out to ±135 km
  if (r > 20000 && valleyOpenCorridor > 0.001) {
    const outerBand = smoothstep(20000, 66000, r);
    const outerRidge = fbm2D(x * 0.000065 + 4.4, z * 0.000065 - 2.9, 4);
    const outerCrest = Math.pow(1.0 - Math.abs(outerRidge * 2.0 - 1.0), 1.3);
    const outerDetail = fbm2D(x * 0.00014 - 7.1, z * 0.00014 + 5.2, 3);
    h += outerBand * (140 + outerRidge * 410 + outerCrest * 420 + outerDetail * 140) * valleyOpenCorridor;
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
  const flattenSites: Array<[number, number, number, number, number]> = isCity
    ? [
        [0, 0, 160, 260, 0.0],
        [-840, 1080, 180, 310, 0.0],
        [3180, -2400, 560, 820, 0.0],
        [SITES.highway4k.x, SITES.highway4k.z, 95, 190, 0.0],
        [SITES.s10000.x, SITES.s10000.z, 150, 260, 12.0],
        [SITES.w10000.x, SITES.w10000.z, 125, 225, 4.0],
        [SITES.n10000.x, SITES.n10000.z, 125, 225, 4.0],
        [SITES.southstation.x, SITES.southstation.z, 95, 185, 14.0],
        [SITES.co_starkville.x, SITES.co_starkville.z, 260, 640, 0.0],
        [SITES.co_salida.x, SITES.co_salida.z, 260, 640, 0.0],
        [SITES.co_silverton.x, SITES.co_silverton.z, 260, 640, 0.0],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 260, 640, 0.0],
      ]
    : [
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

  // Carve river channels below WATER_Y = -1.6 in valley & city maps
  if (isValley || isCity) {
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

// Curated Metropolis & Suburbs palette
const PAL_CITY_LAWN = [0x3e6b35, 0x46753c, 0x36602e, 0x4c7a42];
const PAL_CITY_SLAB = [0x5d6168, 0x676b72, 0x53575e];

function pickTerrainColor(
  x: number,
  z: number,
  h: number,
  ix: number,
  iz: number,
  mapId: MapId
): number {
  const jitterHash = hash2(ix * 13 + 7, iz * 17 - 11);

  if (mapId === 'city') {
    if (h > 48) {
      const stratumIdx = Math.floor((h + (noise2D(x * 0.001, z * 0.001) - 0.5) * 45) / 56);
      return PAL_VALLEY_MTN[
        ((stratumIdx % PAL_VALLEY_MTN.length) + PAL_VALLEY_MTN.length) % PAL_VALLEY_MTN.length
      ];
    }
    const riv = getRiverMask(x, z, mapId);
    if (riv > 0.16) {
      return 0x5f6368;
    }
    if (getHighwayMask(x, z) > 0.35) {
      return jitterHash > 0.5 ? 0x2a2e33 : 0x31363c;
    }
    if (Math.max(Math.abs(x), Math.abs(z)) < 7850) {
      const gx = Math.floor(x / 120);
      const gz = Math.floor(z / 120);
      if (getCityStreetMask(x, z) > 0.5) {
        return jitterHash > 0.5 ? 0x353940 : 0x3d4148;
      }
      if (isCityParkCell(gx, gz) || Math.hypot(x, z) > 2350) {
        return PAL_CITY_LAWN[Math.floor(jitterHash * PAL_CITY_LAWN.length)];
      }
      return PAL_CITY_SLAB[Math.floor(jitterHash * PAL_CITY_SLAB.length)];
    }
    const soil = fbm2D(x * 0.0014 + 6.2, z * 0.0014 - 3.9, 3);
    if (soil < 0.46) {
      return PAL_FOREST_MOSS[Math.floor(jitterHash * PAL_FOREST_MOSS.length)];
    }
    return PAL_MEADOW[Math.floor(jitterHash * PAL_MEADOW.length)];
  }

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
 * Builds a continuous shared-vertex 3D triangulated terrain ring covering
 * [-outerHalf..outerHalf] skipping inside [-innerHalf..innerHalf], with
 * analytic finite-difference 3D normals and overlapping inner/outer boundary skirts
 * so distant mountains & plains have rich 3D shading and zero ring-seam cracks.
 */
function buildSmoothTerrainRing(
  outerHalf: number,
  innerHalf: number,
  cellSize: number,
  skirtDrop: number,
  mapId: MapId
): THREE.BufferGeometry {
  const n = Math.round((outerHalf * 2) / cellSize);
  const stride = n + 1;
  const vertCount = stride * stride;
  const heights = new Float32Array(vertCount);
  const normX = new Float32Array(vertCount);
  const normY = new Float32Array(vertCount);
  const normZ = new Float32Array(vertCount);
  const colR = new Float32Array(vertCount);
  const colG = new Float32Array(vertCount);
  const colB = new Float32Array(vertCount);

  const eps = Math.max(12.0, cellSize * 0.35);
  for (let iz = 0; iz <= n; iz++) {
    const wz = -outerHalf + iz * cellSize;
    for (let ix = 0; ix <= n; ix++) {
      const wx = -outerHalf + ix * cellSize;
      const idx = iz * stride + ix;
      const h = getContinuousTerrainHeight(wx, wz, mapId);
      const hxP = getContinuousTerrainHeight(wx + eps, wz, mapId);
      const hxN = getContinuousTerrainHeight(wx - eps, wz, mapId);
      const hzP = getContinuousTerrainHeight(wx, wz + eps, mapId);
      const hzN = getContinuousTerrainHeight(wx, wz - eps, mapId);

      const dhdx = (hxP - hxN) / (2 * eps);
      const dhdz = (hzP - hzN) / (2 * eps);
      const invLen = 1.0 / Math.hypot(dhdx, 1.0, dhdz);
      const ny = invLen;

      heights[idx] = h;
      normX[idx] = -dhdx * invLen;
      normY[idx] = ny;
      normZ[idx] = -dhdz * invLen;

      const hex = pickTerrainColor(wx, wz, h, ix, iz, mapId);
      _tmpCol.setHex(hex);
      // Subtle slope darkening & rock strata exposure on steeper 3D mountain faces
      const slopeRock = smoothstep(0.95, 0.72, ny);
      const strataBand = Math.sin(h * 0.045 + (noise2D(wx * 0.00025, wz * 0.00025) - 0.5) * 3.0) * 0.05;
      const j = (hash2(ix * 19 + 31, iz * 23 - 17) - 0.5) * 0.045 + strataBand;
      const rockTint = mapId === 'river_valley' ? 0.86 : 0.90;
      colR[idx] = clamp(lerp(_tmpCol.r, _tmpCol.r * rockTint, slopeRock * 0.45) + j, 0.02, 1.0);
      colG[idx] = clamp(lerp(_tmpCol.g, _tmpCol.g * rockTint * 0.96, slopeRock * 0.45) + j * 0.92, 0.02, 1.0);
      colB[idx] = clamp(lerp(_tmpCol.b, _tmpCol.b * rockTint * 0.94, slopeRock * 0.45) + j * 0.85, 0.02, 1.0);
    }
  }

  // Count active quads (any quad whose center is outside the inner cutout)
  const activeQuad = new Uint8Array(n * n);
  let activeCount = 0;
  for (let iz = 0; iz < n; iz++) {
    const cz = -outerHalf + (iz + 0.5) * cellSize;
    for (let ix = 0; ix < n; ix++) {
      const cx = -outerHalf + (ix + 0.5) * cellSize;
      if (innerHalf > 0 && Math.abs(cx) < innerHalf && Math.abs(cz) < innerHalf) continue;
      activeQuad[iz * n + ix] = 1;
      activeCount++;
    }
  }

  // Map used grid vertices to compact mesh vertices + reserve room for edge skirt quads
  const gridToMesh = new Int32Array(vertCount).fill(-1);
  let usedVerts = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      if (!activeQuad[iz * n + ix]) continue;
      const v00 = iz * stride + ix;
      const v10 = v00 + 1;
      const v01 = (iz + 1) * stride + ix;
      const v11 = v01 + 1;
      if (gridToMesh[v00] < 0) gridToMesh[v00] = usedVerts++;
      if (gridToMesh[v10] < 0) gridToMesh[v10] = usedVerts++;
      if (gridToMesh[v01] < 0) gridToMesh[v01] = usedVerts++;
      if (gridToMesh[v11] < 0) gridToMesh[v11] = usedVerts++;
    }
  }

  // Count boundary edges for downward skirts (eliminates any ring boundary seam)
  let borderEdges = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      if (!activeQuad[iz * n + ix]) continue;
      if (ix + 1 === n || !activeQuad[iz * n + (ix + 1)]) borderEdges++;
      if (ix === 0 || !activeQuad[iz * n + (ix - 1)]) borderEdges++;
      if (iz + 1 === n || !activeQuad[(iz + 1) * n + ix]) borderEdges++;
      if (iz === 0 || !activeQuad[(iz - 1) * n + ix]) borderEdges++;
    }
  }

  const totalVerts = usedVerts + borderEdges * 4;
  const totalIndices = activeCount * 6 + borderEdges * 6;
  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);
  const indices = new Uint32Array(totalIndices);

  for (let iz = 0; iz <= n; iz++) {
    const wz = -outerHalf + iz * cellSize;
    for (let ix = 0; ix <= n; ix++) {
      const idx = iz * stride + ix;
      const mv = gridToMesh[idx];
      if (mv < 0) continue;
      const wx = -outerHalf + ix * cellSize;
      const p = mv * 3;
      positions[p] = wx;
      positions[p + 1] = heights[idx];
      positions[p + 2] = wz;
      normals[p] = normX[idx];
      normals[p + 1] = normY[idx];
      normals[p + 2] = normZ[idx];
      colors[p] = colR[idx];
      colors[p + 1] = colG[idx];
      colors[p + 2] = colB[idx];
    }
  }

  let iCursor = 0;
  for (let iz = 0; iz < n; iz++) {
    for (let ix = 0; ix < n; ix++) {
      if (!activeQuad[iz * n + ix]) continue;
      const a = gridToMesh[iz * stride + ix];
      const b = gridToMesh[iz * stride + ix + 1];
      const c = gridToMesh[(iz + 1) * stride + ix + 1];
      const d = gridToMesh[(iz + 1) * stride + ix];
      // Winding matches +Y up (CCW looking down -Y: a=(x0,z0), d=(x0,z1), c=(x1,z1), b=(x1,z0))
      indices[iCursor++] = a;
      indices[iCursor++] = d;
      indices[iCursor++] = c;
      indices[iCursor++] = a;
      indices[iCursor++] = c;
      indices[iCursor++] = b;
    }
  }

  let vCursor = usedVerts;
  const pushSkirt = (gA: number, wxA: number, wzA: number, gB: number, wxB: number, wzB: number, sNx: number, sNz: number) => {
    const hA = heights[gA];
    const hB = heights[gB];
    const rA = colR[gA] * 0.76;
    const gCA = colG[gA] * 0.74;
    const bCA = colB[gA] * 0.72;
    const rB = colR[gB] * 0.76;
    const gCB = colG[gB] * 0.74;
    const bCB = colB[gB] * 0.72;
    const base = vCursor;
    const p = base * 3;
    positions[p] = wxA; positions[p + 1] = hA - skirtDrop; positions[p + 2] = wzA;
    positions[p + 3] = wxB; positions[p + 4] = hB - skirtDrop; positions[p + 5] = wzB;
    positions[p + 6] = wxB; positions[p + 7] = hB; positions[p + 8] = wzB;
    positions[p + 9] = wxA; positions[p + 10] = hA; positions[p + 11] = wzA;

    for (let k = 0; k < 4; k++) {
      normals[p + k * 3] = sNx;
      normals[p + k * 3 + 1] = 0;
      normals[p + k * 3 + 2] = sNz;
    }
    colors[p] = rA; colors[p + 1] = gCA; colors[p + 2] = bCA;
    colors[p + 3] = rB; colors[p + 4] = gCB; colors[p + 5] = bCB;
    colors[p + 6] = rB; colors[p + 7] = gCB; colors[p + 8] = bCB;
    colors[p + 9] = rA; colors[p + 10] = gCA; colors[p + 11] = bCA;

    indices[iCursor++] = base;
    indices[iCursor++] = base + 1;
    indices[iCursor++] = base + 2;
    indices[iCursor++] = base;
    indices[iCursor++] = base + 2;
    indices[iCursor++] = base + 3;
    vCursor += 4;
  };

  for (let iz = 0; iz < n; iz++) {
    const z0 = -outerHalf + iz * cellSize;
    const z1 = z0 + cellSize;
    for (let ix = 0; ix < n; ix++) {
      if (!activeQuad[iz * n + ix]) continue;
      const x0 = -outerHalf + ix * cellSize;
      const x1 = x0 + cellSize;
      if (ix + 1 === n || !activeQuad[iz * n + (ix + 1)]) {
        pushSkirt((iz + 1) * stride + (ix + 1), x1, z1, iz * stride + (ix + 1), x1, z0, 1, 0);
      }
      if (ix === 0 || !activeQuad[iz * n + (ix - 1)]) {
        pushSkirt(iz * stride + ix, x0, z0, (iz + 1) * stride + ix, x0, z1, -1, 0);
      }
      if (iz + 1 === n || !activeQuad[(iz + 1) * n + ix]) {
        pushSkirt((iz + 1) * stride + ix, x0, z1, (iz + 1) * stride + (ix + 1), x1, z1, 0, 1);
      }
      if (iz === 0 || !activeQuad[(iz - 1) * n + ix]) {
        pushSkirt(iz * stride + (ix + 1), x1, z0, iz * stride + ix, x0, z0, 0, -1);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Builds the 3D river & tributary water mesh strictly along carved river corridors in river_valley or city.
 */
function buildRiverWaterGeo(mapId: MapId): THREE.BufferGeometry {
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
    if (getContinuousTerrainHeight(wx, wz, mapId) > WATER_Y + 0.35) return;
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

  if (mapId === 'city') {
    for (let z = -17500; z <= 17500; z += cell) {
      const iz = Math.floor(z / cell);
      const ixMin = Math.floor((METRO_RIVER_X - 42) / cell);
      const ixMax = Math.floor((METRO_RIVER_X + 42) / cell);
      for (let ix = ixMin; ix <= ixMax; ix++) {
        pushCell(ix, iz);
      }
    }
  } else {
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
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions.slice(0, vCursor * 3), 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs.slice(0, vCursor * 2), 2));
  geo.setIndex(new THREE.BufferAttribute(indices.slice(0, iCursor), 1));
  geo.computeBoundingSphere();
  return geo;
}

type TreeArchetype = 'spruce' | 'ponderosa' | 'aspen' | 'juniper';

function mergeTrunkFoliage(
  trunkVB: VoxelBuilder,
  foliageVB: VoxelBuilder
): THREE.BufferGeometry {
  const trunkGeo = trunkVB.build();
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

/**
 * Builds 4 distinct composite microvoxel tree archetypes (bottom-center pivot y=0, height=1.0,
 * aPart 0=bark/wood trunk, 1=foliage/needles).
 */
function buildTreeArchetypeGeometry(archetype: TreeArchetype): THREE.BufferGeometry {
  if (archetype === 'spruce') {
    const trunkVB = new VoxelBuilder(778899);
    trunkVB.addCentered(0, 0, 0, 0.20, 0.09, 0.20, 0x392a1e, 0.04);
    trunkVB.addCentered(0, 0.06, 0, 0.12, 0.48, 0.12, 0x4b3729, 0.05);
    trunkVB.addCentered(0, 0.50, 0, 0.075, 0.36, 0.075, 0x433124, 0.04);

    const foliageVB = new VoxelBuilder(778900);
    const tiers: Array<[number, number, number, number]> = [
      [0.18, 0.20, 0.56, 0x8ea08d],
      [0.36, 0.19, 0.46, 0x9cae99],
      [0.53, 0.18, 0.35, 0xaec0aa],
      [0.69, 0.16, 0.24, 0xc0d2bc],
    ];
    for (const [ty, th, tw, col] of tiers) {
      foliageVB.addCentered(0, ty, 0, tw, th, tw, col, 0.05);
    }
    foliageVB.addCentered(0, 0.84, 0, 0.13, 0.16, 0.13, 0xd4e5ce, 0.04);
    return mergeTrunkFoliage(trunkVB, foliageVB);
  }

  if (archetype === 'ponderosa') {
    const trunkVB = new VoxelBuilder(778911);
    trunkVB.addCentered(0, 0, 0, 0.23, 0.11, 0.23, 0x4f3524, 0.04);
    trunkVB.addCentered(0, 0.08, 0, 0.14, 0.52, 0.14, 0x69452e, 0.05);
    trunkVB.addCentered(0, 0.56, 0, 0.09, 0.28, 0.09, 0x5c3c28, 0.04);
    trunkVB.addCentered(0.11, 0.48, 0.04, 0.18, 0.055, 0.055, 0x5c3c28, 0.03);
    trunkVB.addCentered(-0.10, 0.58, -0.05, 0.16, 0.05, 0.05, 0x5c3c28, 0.03);

    const foliageVB = new VoxelBuilder(778912);
    foliageVB.addCentered(0.06, 0.42, 0.03, 0.64, 0.19, 0.60, 0x99ab92, 0.06);
    foliageVB.addCentered(-0.04, 0.58, -0.04, 0.58, 0.18, 0.56, 0xa8ba9f, 0.06);
    foliageVB.addCentered(0.02, 0.74, 0.02, 0.44, 0.16, 0.44, 0xb9cbb0, 0.05);
    foliageVB.addCentered(0, 0.87, 0, 0.24, 0.13, 0.24, 0xcbdcc2, 0.04);
    return mergeTrunkFoliage(trunkVB, foliageVB);
  }

  if (archetype === 'aspen') {
    const trunkVB = new VoxelBuilder(778921);
    trunkVB.addCentered(0, 0, 0, 0.17, 0.10, 0.17, 0x9d978c, 0.04);
    trunkVB.addCentered(0, 0.08, 0, 0.105, 0.46, 0.105, 0xc8c2b4, 0.05);
    trunkVB.addCentered(0.08, 0.46, 0.03, 0.065, 0.24, 0.065, 0xc2bcb0, 0.04);
    trunkVB.addCentered(-0.07, 0.49, -0.04, 0.065, 0.22, 0.065, 0xbab4a8, 0.04);

    const foliageVB = new VoxelBuilder(778922);
    foliageVB.addCentered(0, 0.50, 0, 0.58, 0.24, 0.56, 0xb9c593, 0.06);
    foliageVB.addCentered(0.15, 0.62, 0.10, 0.44, 0.22, 0.44, 0xc9d39c, 0.06);
    foliageVB.addCentered(-0.14, 0.65, -0.10, 0.42, 0.21, 0.42, 0xc2cd98, 0.06);
    foliageVB.addCentered(0, 0.78, 0, 0.46, 0.20, 0.44, 0xd4dc9f, 0.05);
    return mergeTrunkFoliage(trunkVB, foliageVB);
  }

  // pinyon / juniper gnarled foothill woodland tree
  const trunkVB = new VoxelBuilder(778931);
  trunkVB.addCentered(0, 0, 0, 0.24, 0.14, 0.24, 0x4b3b2d, 0.04);
  trunkVB.addCentered(-0.07, 0.12, 0.04, 0.12, 0.34, 0.12, 0x5c4939, 0.04);
  trunkVB.addCentered(0.09, 0.16, -0.05, 0.11, 0.32, 0.11, 0x574536, 0.04);

  const foliageVB = new VoxelBuilder(778932);
  foliageVB.addCentered(-0.14, 0.36, 0.09, 0.52, 0.25, 0.48, 0x9aa991, 0.06);
  foliageVB.addCentered(0.16, 0.42, -0.10, 0.50, 0.26, 0.50, 0xa8b79e, 0.06);
  foliageVB.addCentered(0.0, 0.58, 0.02, 0.56, 0.24, 0.52, 0xb6c5ac, 0.06);
  return mergeTrunkFoliage(trunkVB, foliageVB);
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
  uniform float uFireTime;
  uniform float uCraterProgress;
  uniform float uCraterRadius;
  uniform float uScorchRadius;
  uniform float uTrinititeHeat;
  uniform float uThermalDose;
  uniform float uShockRadius;
  uniform float uShockAlpha;
  uniform float uWildfireRadius;
  uniform float uForestBurn;
  uniform float uForestSmolder;
  uniform float uValleyFloor;
  uniform float uCityMode;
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
    // Subtle macro-to-mid 3D terrain relief shading so distant plains & mountains never look 2D/flat
    float midDetail = (vnoise(vWorldPos.xz * 0.0045) - 0.5) * 0.14 + (vnoise(vWorldPos.xz * 0.019) - 0.5) * 0.07;
    float rockNoise = (vnoise(vec2(vWorldPos.x * 0.0022 + vWorldPos.y * 0.015, vWorldPos.z * 0.0022)) - 0.5) * 0.18;
    float slopeAmt = clamp((1.0 - N.y) * 3.8, 0.0, 1.0);
    vec3 albedo = max(vec3(0.02), vColor * (1.0 + midDetail + rockNoise * slopeAmt) + speck);

    if (uCityMode < 0.5 && microFade > 0.05) {
      float rutX = abs(abs(vWorldPos.x) - 1.45);
      float rutZ = abs(abs(vWorldPos.z) - 1.45);
      float rut = (1.0 - smoothstep(0.18, 0.45, min(rutX, rutZ))) * microFade * 0.18;
      if (abs(vWorldPos.x) < 4.5 || abs(vWorldPos.z) < 4.5) {
        albedo *= (1.0 - rut);
      }
    }

    // Crisp procedural Metropolis & Suburbs street grid, Civic Plaza, Parks, Stadium, Airport & Suburban lots
    float cityStreetGlow = 0.0;
    if (uCityMode > 0.5 && max(abs(vWorldPos.x), abs(vWorldPos.z)) < 7740.0 && abs(vWorldPos.x + 4000.0) > 42.0) {
      float cityFade = 1.0 - smoothstep(4200.0, 12800.0, vDist);
      vec2 gridIdx = floor(vWorldPos.xz / 120.0 + 0.5);
      vec2 cellCoord = floor(vWorldPos.xz / 120.0);
      vec2 nearestRoad = gridIdx * 120.0;
      float dxR = abs(vWorldPos.x - nearestRoad.x);
      float dzR = abs(vWorldPos.z - nearestRoad.y);

      float isBlvdX = 1.0 - step(0.1, abs(mod(gridIdx.x + 1000.0, 10.0)));
      float isBlvdZ = 1.0 - step(0.1, abs(mod(gridIdx.y + 1000.0, 10.0)));
      float isAveX = 1.0 - step(0.1, abs(mod(gridIdx.x + 1000.0, 2.0)));
      float isAveZ = 1.0 - step(0.1, abs(mod(gridIdx.y + 1000.0, 2.0)));

      float asphHalfX = mix(mix(5.2, 8.2, isAveX), 12.6, isBlvdX);
      float sideHalfX = asphHalfX + 3.4;
      float asphHalfZ = mix(mix(5.2, 8.2, isAveZ), 12.6, isBlvdZ);
      float sideHalfZ = asphHalfZ + 3.4;

      // Park bounds (Emerald Central Park + neighborhood & outer suburban parks + University quad)
      float inCentralPark = step(242.0, vWorldPos.x) * step(vWorldPos.x, 598.0) * step(242.0, vWorldPos.z) * step(vWorldPos.z, 598.0);
      float inNorthPark = step(-118.0, vWorldPos.x) * step(vWorldPos.x, 118.0) * step(-2878.0, vWorldPos.z) * step(vWorldPos.z, -2642.0);
      float inWestPark = step(-2638.0, vWorldPos.x) * step(vWorldPos.x, -2522.0) * step(242.0, vWorldPos.z) * step(vWorldPos.z, 478.0);
      float inEastPark = step(2642.0, vWorldPos.x) * step(vWorldPos.x, 2878.0) * step(-238.0, vWorldPos.z) * step(vWorldPos.z, -2.0);
      float inSouthPark = step(-358.0, vWorldPos.x) * step(vWorldPos.x, -122.0) * step(2522.0, vWorldPos.z) * step(vWorldPos.z, 2758.0);
      float inOuterEastPark = step(4562.0, vWorldPos.x) * step(vWorldPos.x, 4798.0) * step(-358.0, vWorldPos.z) * step(vWorldPos.z, -122.0);
      float inOuterNorthPark = step(-118.0, vWorldPos.x) * step(vWorldPos.x, 118.0) * step(-4798.0, vWorldPos.z) * step(vWorldPos.z, -4562.0);
      float inUnivPark = step(-1078.0, vWorldPos.x) * step(vWorldPos.x, -962.0) * step(-1198.0, vWorldPos.z) * step(vWorldPos.z, -962.0);
      float inPark = clamp(inCentralPark + inNorthPark + inWestPark + inEastPark + inSouthPark + inOuterEastPark + inOuterNorthPark + inUnivPark, 0.0, 1.0);

      // Stadium & Regional Airport superblocks (internal roads cleared; custom turf & runway markings)
      float inStadium = step(-954.0, vWorldPos.x) * step(vWorldPos.x, -726.0) * step(966.0, vWorldPos.z) * step(vWorldPos.z, 1194.0);
      float inAirport = step(2766.0, vWorldPos.x) * step(vWorldPos.x, 3594.0) * step(-2874.0, vWorldPos.z) * step(vWorldPos.z, -1926.0);
      float inSpecial = clamp(inStadium + inAirport, 0.0, 1.0);

      float overRiver = 1.0 - smoothstep(32.0, 44.0, abs(vWorldPos.x + 1560.0));
      float inPlaza = 1.0 - smoothstep(118.0, 134.0, rGZ);

      float roadMaskX = (1.0 - smoothstep(sideHalfX - 0.5, sideHalfX + 0.5, dxR)) *
                        step(40.0, abs(nearestRoad.x + 1560.0)) * (1.0 - inPark) * (1.0 - inPlaza) * (1.0 - inSpecial);
      float roadMaskZ = (1.0 - smoothstep(sideHalfZ - 0.5, sideHalfZ + 0.5, dzR)) *
                        (1.0 - overRiver) * (1.0 - inPark) * (1.0 - inPlaza) * (1.0 - inSpecial);
      float asphMaskX = (1.0 - smoothstep(asphHalfX - 0.4, asphHalfX + 0.4, dxR)) *
                        step(40.0, abs(nearestRoad.x + 1560.0)) * (1.0 - inPark) * (1.0 - inPlaza) * (1.0 - inSpecial);
      float asphMaskZ = (1.0 - smoothstep(asphHalfZ - 0.4, asphHalfZ + 0.4, dzR)) *
                        (1.0 - overRiver) * (1.0 - inPark) * (1.0 - inPlaza) * (1.0 - inSpecial);

      float anySidewalk = clamp(max(roadMaskX, roadMaskZ), 0.0, 1.0);
      float anyAsphalt = clamp(max(asphMaskX, asphMaskZ), 0.0, 1.0);

      vec3 urbanBlockCol = mix(vec3(0.30, 0.31, 0.33), vec3(0.35, 0.36, 0.38), hash21(cellCoord + 19.0)) + speck * 0.45;
      float isSuburb = smoothstep(2350.0, 2650.0, max(abs(vWorldPos.x), abs(vWorldPos.z)));
      float grassN = vnoise(vWorldPos.xz * 0.045);
      vec3 suburbLawn = mix(vec3(0.16, 0.33, 0.14), vec3(0.24, 0.42, 0.18), grassN) + speck * 0.35;

      // Residential house driveways along edges of suburban lots
      vec2 inBlockPos = vWorldPos.xz - (cellCoord * 120.0 + vec2(60.0));
      float drivewayBand = step(20.0, abs(inBlockPos.y)) * (1.0 - smoothstep(2.0, 3.2, abs(mod(abs(inBlockPos.x) + 12.0, 26.0) - 13.0)));
      suburbLawn = mix(suburbLawn, vec3(0.42, 0.43, 0.45), drivewayBand * isSuburb * 0.65 * microFade);

      vec3 baseLot = mix(urbanBlockCol, suburbLawn, isSuburb);
      if (inPark > 0.5) {
        vec3 parkGrass = mix(vec3(0.15, 0.36, 0.14), vec3(0.23, 0.45, 0.19), grassN) + speck * 0.3;
        float walkPath = 1.0 - smoothstep(2.2, 3.4, abs(inBlockPos.x * 0.72 + inBlockPos.y * 0.68));
        baseLot = mix(parkGrass, vec3(0.56, 0.53, 0.48), walkPath * 0.75);
      }
      if (inStadium > 0.5) {
        vec2 stP = vWorldPos.xz - vec2(-840.0, 1080.0);
        float inPitch = step(abs(stP.x), 46.0) * step(abs(stP.y), 68.0);
        float mowStripe = mod(floor((stP.y + 68.0) / 8.5), 2.0);
        vec3 turfCol = mix(vec3(0.14, 0.42, 0.16), vec3(0.18, 0.49, 0.20), mowStripe);
        float yardLine = (1.0 - smoothstep(0.22, 0.45, abs(mod(stP.y + 68.0, 13.6) - 6.8))) * step(abs(stP.x), 43.0);
        float midCircle = (1.0 - smoothstep(0.35, 0.75, abs(length(stP) - 11.0)));
        turfCol = mix(turfCol, vec3(0.90, 0.92, 0.90), clamp(yardLine + midCircle, 0.0, 1.0) * 0.85);
        baseLot = mix(vec3(0.34, 0.35, 0.38) + speck * 0.4, turfCol, inPitch);
      }
      if (inAirport > 0.5) {
        vec3 tarmac = vec3(0.22, 0.23, 0.25) + speck * 0.45;
        vec3 runwayCol = vec3(0.11, 0.12, 0.135) + speck * 0.5;
        float onRunway = step(3272.0, vWorldPos.x) * step(vWorldPos.x, 3336.0) * step(-2840.0, vWorldPos.z) * step(vWorldPos.z, -1960.0);
        float onTaxi = step(3170.0, vWorldPos.x) * step(vWorldPos.x, 3272.0) * step(-2680.0, vWorldPos.z) * step(vWorldPos.z, -2120.0);
        float rwyStripe = (1.0 - smoothstep(0.45, 0.85, abs(vWorldPos.x - 3304.0))) * step(0.42, fract(vWorldPos.z * 0.025)) * onRunway;
        float edgeStripe = (1.0 - smoothstep(0.35, 0.7, abs(abs(vWorldPos.x - 3304.0) - 29.5))) * onRunway;
        float pianoKeys = (step(2810.0, -vWorldPos.z) + step(vWorldPos.z, -2810.0)) * step(0.45, fract(vWorldPos.x * 0.22)) * step(abs(vWorldPos.x - 3304.0), 26.0) * onRunway;
        runwayCol = mix(runwayCol, vec3(0.90, 0.90, 0.86), clamp(rwyStripe + edgeStripe + pianoKeys, 0.0, 1.0) * 0.88);
        baseLot = mix(tarmac, runwayCol, clamp(onRunway + onTaxi * 0.75, 0.0, 1.0));
      }
      if (inPlaza > 0.05) {
        float checker = mod(floor(vWorldPos.x * 0.25) + floor(vWorldPos.z * 0.25), 2.0);
        vec3 granite = mix(vec3(0.44, 0.43, 0.41), vec3(0.52, 0.51, 0.49), checker * 0.6);
        float lawnRing = (1.0 - smoothstep(94.0, 99.0, rGZ)) * smoothstep(76.0, 81.0, rGZ);
        granite = mix(granite, vec3(0.19, 0.38, 0.16), lawnRing * 0.9);
        baseLot = mix(baseLot, granite, inPlaza);
      }

      // Sidewalk & asphalt composite
      float tileGrid = mod(floor(vWorldPos.x * 0.4) + floor(vWorldPos.z * 0.4), 2.0) * 0.03 * microFade;
      vec3 sidewalkCol = vec3(0.46, 0.47, 0.49) + tileGrid + speck * 0.35;
      vec3 asphCol = vec3(0.105, 0.115, 0.13) + speck * 0.55;

      // Crisp yellow centerlines & zebra crosswalk bars
      float stripeFade = 1.0 - smoothstep(380.0, 1850.0, vDist);
      if (stripeFade > 0.02 && anyAsphalt > 0.4) {
        float dashZ = step(0.45, fract(vWorldPos.z * 0.08));
        float dashX = step(0.45, fract(vWorldPos.x * 0.08));
        float centerX = (1.0 - smoothstep(0.12, 0.26, dxR)) * step(18.0, dzR) * asphMaskX * mix(dashZ, 1.0, isBlvdX);
        float centerZ = (1.0 - smoothstep(0.12, 0.26, dzR)) * step(18.0, dxR) * asphMaskZ * mix(dashX, 1.0, isBlvdZ);
        asphCol = mix(asphCol, vec3(0.84, 0.65, 0.20), clamp(centerX + centerZ, 0.0, 1.0) * stripeFade * 0.85);

        float crossBarX = step(0.48, fract(vWorldPos.x * 0.42)) * (1.0 - smoothstep(sideHalfZ - 0.5, sideHalfZ + 3.2, dzR)) * smoothstep(sideHalfZ - 1.2, sideHalfZ - 0.3, dzR) * asphMaskX;
        float crossBarZ = step(0.48, fract(vWorldPos.z * 0.42)) * (1.0 - smoothstep(sideHalfX - 0.5, sideHalfX + 3.2, dxR)) * smoothstep(sideHalfX - 1.2, sideHalfX - 0.3, dxR) * asphMaskZ;
        asphCol = mix(asphCol, vec3(0.82, 0.83, 0.85), clamp(crossBarX + crossBarZ, 0.0, 1.0) * stripeFade * 0.78);
      }

      vec3 citySurf = mix(baseLot, sidewalkCol, anySidewalk);
      citySurf = mix(citySurf, asphCol, anyAsphalt);
      albedo = mix(albedo, citySurf, cityFade * (1.0 - overRiver));

      // Warm pre-dawn streetlamp glow pools at intersections & boulevards
      float dCorner = length(vec2(dxR - sideHalfX, dzR - sideHalfZ));
      float dInter = length(vec2(dxR, dzR));
      cityStreetGlow = (exp(-pow(dCorner / 11.0, 2.0)) * 0.55 + exp(-pow(dInter / 19.0, 2.0)) * 0.35) * (1.0 - inPark) * (1.0 - overRiver) * (1.0 - inSpecial);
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

      // Wildfire / urban conflagration burned ground charcoal & smoldering ember veins
      if (uWildfireRadius > 90.0 && (uForestBurn > 0.01 || uForestSmolder > 0.01)) {
        float wfN = vnoise(vWorldPos.xz * 0.012);
        float wfDist = rGZ + (wfN - 0.5) * 140.0;
        float burnZone = smoothstep(cRad * 1.1, cRad * 1.6, rGZ) * (1.0 - smoothstep(uWildfireRadius * 0.72, uWildfireRadius * 1.08, wfDist));
        float patchMask = smoothstep(0.32, 0.76, wfN) * burnZone * mix(0.28, 0.88, max(uValleyFloor, uCityMode * 0.85));
        float sootAmt = patchMask * clamp(uForestBurn * 0.65 + uForestSmolder * 0.85, 0.0, 0.92);
        albedo = mix(albedo, vec3(0.055, 0.048, 0.044), sootAmt);
        float coalVeins = smoothstep(0.76, 0.96, vnoise(vWorldPos.xz * 0.28) + (cellNoise - 0.5) * 0.35);
        float coalGlow = coalVeins * patchMask * clamp(uForestBurn * 0.7 + uForestSmolder * 0.9, 0.0, 1.0) * (0.65 + 0.35 * sin(uFireTime * 2.6 + wfN * 14.0));
        emissive += vec3(1.0, 0.28, 0.04) * coalGlow * 1.05;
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

    if (uCityMode > 0.5 && cityStreetGlow > 0.001) {
      float gridOn = step(uShockRadius + 25.0, rGZ) * (1.0 - smoothstep(0.65, 1.0, uDawnProgress) * 0.55);
      lighting += vec3(1.05, 0.72, 0.34) * cityStreetGlow * gridOn * 0.55;
    }

    float dS10 = length(vWorldPos.xz - vec2(0.0, 9144.0));
    if (dS10 < 75.0) {
      lighting += vec3(0.95, 0.66, 0.34) * exp(-pow(max(0.0001, dS10) / 28.0, 1.8)) * 0.65;
    }
    if (uCityMode < 0.5) {
      float dRanch = length(vWorldPos.xz - vec2(1420.0, 2888.0));
      if (dRanch < 55.0) {
        lighting += vec3(0.95, 0.62, 0.28) * exp(-pow(max(0.0001, dRanch) / 22.0, 1.8)) * 0.42;
      }
      float dJumbo = length(vWorldPos.xz - vec2(-518.0, -518.0));
      if (dJumbo < 50.0) {
        lighting += vec3(0.95, 0.68, 0.36) * pFactor(dJumbo) * 0.48 * (1.0 - smoothstep(0.95, 1.15, uTime));
      }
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
    wallTime?: number,
    forestFire?: ForestFireState,
    fireTime?: number
  ) => void;
  dispose: () => void;
}

export function createTerrainSystem(mapId: MapId = 'desert'): TerrainSystem {
  const isValley = mapId === 'river_valley';
  const isCity = mapId === 'city';
  const group = new THREE.Group();
  group.name = isCity ? 'CityTerrain' : isValley ? 'RiverValleyTerrain' : 'DesertTerrain';

  // Helper injected cleanly into TERRAIN_FRAG before compiling
  const terrainFragSource = TERRAIN_FRAG.replace(
    'pFactor(dJumbo)',
    'exp(-pow(max(0.0001, dJumbo) / 20.0, 1.8))'
  );

  const uniforms = {
    uTime: { value: -3.0 },
    uFireTime: { value: 0 },
    uCraterProgress: { value: 0 },
    uCraterRadius: { value: 172 },
    uScorchRadius: { value: 740 },
    uTrinititeHeat: { value: 0 },
    uThermalDose: { value: 0 },
    uShockRadius: { value: 0 },
    uShockAlpha: { value: 0 },
    uWildfireRadius: { value: 0 },
    uForestBurn: { value: 0 },
    uForestSmolder: { value: 0 },
    uValleyFloor: { value: isValley ? 1.0 : 0.0 },
    uCityMode: { value: isCity ? 1.0 : 0.0 },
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

  // Inner microvoxel rings (0..1.1 km) preserve crisp stepped voxels near Ground Zero
  const voxelRings: Array<[number, number, number, number, number]> = [
    [220, 0, 2.5, 0.25, 6.0],
    [1100, 220, 11.0, 0.5, 10.0],
  ];

  for (let i = 0; i < voxelRings.length; i++) {
    const [outerH, innerH, cell, yStep, skirt] = voxelRings[i];
    const geo = buildVoxelTerrainPatch(0, 0, outerH, innerH, cell, yStep, skirt, mapId, 0, false);
    disposableGeos.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    mesh.frustumCulled = false;
    group.add(mesh);
  }

  // Outer continuous 3D triangulated rings (1.05 km .. 138 km) with overlapping boundaries & deep skirts
  // so distant mountains have real 3D relief and zero cracks between rings.
  const smoothRings: Array<[number, number, number, number]> = [
    [3800, 1050, 50, 14.0],
    [12000, 3600, 150, 30.0],
    [36000, 11400, 300, 65.0],
    [80000, 34000, 625, 140.0],
    [138000, 76000, 1150, 260.0],
  ];

  for (let i = 0; i < smoothRings.length; i++) {
    const [outerH, innerH, cell, skirt] = smoothRings[i];
    const geo = buildSmoothTerrainRing(outerH, innerH, cell, skirt, mapId);
    disposableGeos.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    mesh.frustumCulled = false;
    group.add(mesh);
  }

  // High-detail local 2.2 m / 3.0 m microvoxel ground pads beneath key sites & distant Colorado towns
  const localPads: Array<[number, number, number, number]> = isCity
    ? [
        [SITES.highway4k.x, SITES.highway4k.z, 105, 2.2],
        [SITES.s10000.x, SITES.s10000.z, 98, 2.2],
        [SITES.w10000.x, SITES.w10000.z, 88, 2.2],
        [SITES.n10000.x, SITES.n10000.z, 88, 2.2],
        [SITES.southstation.x, SITES.southstation.z, 80, 2.2],
        [SITES.co_starkville.x, SITES.co_starkville.z, 175, 3.5],
        [SITES.co_salida.x, SITES.co_salida.z, 175, 3.5],
        [SITES.co_silverton.x, SITES.co_silverton.z, 175, 3.5],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 175, 3.5],
      ]
    : [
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
        [SITES.co_starkville.x, SITES.co_starkville.z, 175, 3.5],
        [SITES.co_salida.x, SITES.co_salida.z, 175, 3.5],
        [SITES.co_silverton.x, SITES.co_silverton.z, 175, 3.5],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 175, 3.5],
      ];
  for (const [px, pz, half, cell] of localPads) {
    const padOffset = half >= 150 ? 0.16 : 0.12;
    const geo = buildVoxelTerrainPatch(px, pz, half, 0, cell, 0.25, 6.0, mapId, padOffset, true);
    disposableGeos.push(geo);
    const mesh = new THREE.Mesh(geo, material);
    group.add(mesh);
  }

  // ---- River Valley / Metro River Water Surface Mesh ----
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

  if (isValley || isCity) {
    const waterGeo = buildRiverWaterGeo(mapId);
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
    uFireTime: { value: 0 },
    uSimTime: uniforms.uTime,
    uShockRadius: uniforms.uShockRadius,
    uScorchRadius: uniforms.uScorchRadius,
    uWildfireRadius: uniforms.uWildfireRadius,
    uDirectIgniteRadius: { value: 0 },
    uForestBurn: uniforms.uForestBurn,
    uForestStorm: { value: 0 },
    uForestSmolder: uniforms.uForestSmolder,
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

  const scrubCount = isCity ? 1800 : isValley ? 2600 : 3800;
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

  const rand = mulberry32(isCity ? 88450716 : isValley ? 99450716 : 19450716);
  const palScrub = isCity || isValley
    ? [0x3d5832, 0x324a29, 0x4b683c, 0x526b42]
    : [0x444e38, 0x38412e, 0x525c44, 0x5d5841, 0x4c543e];
  const palRock = isCity || isValley
    ? [0x686b66, 0x585c57, 0x777973, 0x4f534e]
    : [0x7c6c5d, 0x6b5d51, 0x8d7b6a, 0x5f5349];

  const clusters: Array<[number, number, number, number, number]> = isCity
    ? [
        [SITES.s10000.x, SITES.s10000.z, 36, 195, 0.12],
        [SITES.w10000.x, SITES.w10000.z, 36, 200, 0.10],
        [SITES.n10000.x, SITES.n10000.z, 36, 200, 0.10],
        [0, 0, 7900, 14500, 0.68],
      ]
    : [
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
    if (isCity) {
      if (Math.max(Math.abs(x), Math.abs(z)) < 7850) continue;
    } else if (getRoadMask(x, z) > 0.25) {
      continue;
    }
    if (getHighwayMask(x, z) > 0.15) continue;
    if ((isValley || isCity) && getRiverMask(x, z, mapId) > 0.05) continue;

    const y = getContinuousTerrainHeight(x, z, mapId) - 0.08;
    const isRock = rand() < (isValley || isCity ? 0.42 : 0.34);
    const isYucca = !isValley && !isCity && !isRock && rand() < 0.12;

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

  // ---- Multi-Species Instanced Microvoxel Forest & Woodland Trees (all maps!) ----
  const treeClearings: Array<[number, number, number]> = isCity
    ? [
        [0, 0, 128],
        [420, 420, 26], // Central Park pond clearing
        [-840, 1080, 130], // Metro Stadium bowl & plaza
        [3180, -2400, 480], // Metro Regional Airport tarmac & runways
        [-780, -900, 95], // Metro General Hospital
        [-1020, -1140, 95], // State University Quad
        [SITES.highway4k.x, SITES.highway4k.z, 36],
        [SITES.s10000.x, SITES.s10000.z, 68],
        [SITES.w10000.x, SITES.w10000.z, 54],
        [SITES.n10000.x, SITES.n10000.z, 54],
        [SITES.southstation.x, SITES.southstation.z, 44],
        [SITES.co_starkville.x, SITES.co_starkville.z, 136],
        [SITES.co_salida.x, SITES.co_salida.z, 136],
        [SITES.co_silverton.x, SITES.co_silverton.z, 136],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 136],
      ]
    : [
        [0, 0, 74],
        [SITES.jumbo.x, SITES.jumbo.z, 38],
        [SITES.sheds.x, SITES.sheds.z, 44],
        [SITES.ranch.x, SITES.ranch.z, 48],
        [SITES.town.x, SITES.town.z, 126],
        [SITES.weststop.x, SITES.weststop.z, 52],
        [SITES.highway4k.x, SITES.highway4k.z, 36],
        [SITES.northsiding.x, SITES.northsiding.z, 48],
        [SITES.s10000.x, SITES.s10000.z, 68],
        [SITES.w10000.x, SITES.w10000.z, 54],
        [SITES.n10000.x, SITES.n10000.z, 54],
        [SITES.southstation.x, SITES.southstation.z, 44],
        [SITES.co_starkville.x, SITES.co_starkville.z, 136],
        [SITES.co_salida.x, SITES.co_salida.z, 136],
        [SITES.co_silverton.x, SITES.co_silverton.z, 136],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 136],
        [-120, 4600, 46],
        [1580, -320, 30],
        [0, -800, 26],
        [-325, 155, 34], // Sawmill clearing
        [-260, 0, 42], // Bridge 1
        [440, -440, 42], // Bridge 2
        [0, -286, 34], // Bridge 3
        [-4772, 4372, 42], // Bridge 4
      ];

  const treeZones: Array<[number, number, number, number, number]> = isCity
    ? [
        [420, 420, 28, 175, 0.06], // Emerald Central Park groves
        [0, -2760, 10, 115, 0.02], // North Oaks park
        [-2580, 360, 10, 105, 0.02], // Westpark green
        [2760, -120, 10, 115, 0.02], // Eastview park
        [-240, 2640, 10, 115, 0.02], // Southgate park
        [4680, -240, 10, 115, 0.02], // Outer East park
        [0, -4680, 10, 115, 0.02], // Outer North Oaks park
        [-1020, -1080, 15, 110, 0.02], // University Quad groves
        [0, 0, 2400, 7500, 0.52], // Expanded suburban yards, greenbelts & boulevards
        [SITES.co_starkville.x, SITES.co_starkville.z, 138, 1250, 0.03],
        [SITES.co_salida.x, SITES.co_salida.z, 138, 1250, 0.03],
        [SITES.co_silverton.x, SITES.co_silverton.z, 138, 1250, 0.03],
        [SITES.co_trinidad.x, SITES.co_trinidad.z, 138, 1250, 0.03],
        [0, 0, 7900, 19500, 0.16], // Outer metro hills & foothills
      ]
    : isValley
      ? [
          [-260, 0, 42, 600, 0.05], // West river corridor near GZ
          [440, -440, 40, 620, 0.05], // East Pine Creek corridor
          [-4772, 4372, 42, 680, 0.04], // West Timber Creek corridor
          [0, 0, 82, 1600, 0.14], // Dense inner forest & blowdown showcase zone
          [SITES.town.x, SITES.town.z, 126, 860, 0.05], // Town woodland belt
          [SITES.ranch.x, SITES.ranch.z, 48, 650, 0.03], // Ranch groves
          [SITES.weststop.x, SITES.weststop.z, 54, 620, 0.03], // West Stop pines
          [SITES.northsiding.x, SITES.northsiding.z, 50, 620, 0.03], // North Siding pines
          [SITES.s10000.x, SITES.s10000.z, 70, 720, 0.03], // S-10000 pine belt
          [SITES.co_starkville.x, SITES.co_starkville.z, 138, 1400, 0.05],
          [SITES.co_salida.x, SITES.co_salida.z, 138, 1400, 0.05],
          [SITES.co_silverton.x, SITES.co_silverton.z, 138, 1400, 0.05],
          [SITES.co_trinidad.x, SITES.co_trinidad.z, 138, 1400, 0.05],
          [0, 0, 1600, 6800, 0.16], // Broad mid-valley timberland
          [0, 0, 6800, 26000, 0.19], // Outer valley & mountain timber slopes
        ]
      : [
          [SITES.co_starkville.x, SITES.co_starkville.z, 138, 1250, 0.18], // Front Range town groves
          [SITES.co_salida.x, SITES.co_salida.z, 138, 1250, 0.18],
          [SITES.co_silverton.x, SITES.co_silverton.z, 138, 1250, 0.18],
          [SITES.co_trinidad.x, SITES.co_trinidad.z, 138, 1250, 0.18],
          [SITES.town.x, SITES.town.z, 126, 620, 0.06], // Engle Junction cottonwoods
          [SITES.ranch.x, SITES.ranch.z, 48, 520, 0.05], // Ranch cottonwoods & mesquite
          [SITES.weststop.x, SITES.weststop.z, 54, 480, 0.04],
          [0, 0, 220, 4200, 0.06], // Sparse desert juniper/pinyon scatter
          [0, 0, 4200, 14500, 0.07], // Foothill pinyon & ponderosa belt
        ];

  const totalTreeTarget = isCity ? 18000 : isValley ? 21000 : 6400;
  const archetypeBuckets: Record<
    TreeArchetype,
    {
      offsets: number[];
      scales: number[];
      tints: number[];
      yaws: number[];
      seeds: number[];
    }
  > = {
    spruce: { offsets: [], scales: [], tints: [], yaws: [], seeds: [] },
    ponderosa: { offsets: [], scales: [], tints: [], yaws: [], seeds: [] },
    aspen: { offsets: [], scales: [], tints: [], yaws: [], seeds: [] },
    juniper: { offsets: [], scales: [], tints: [], yaws: [], seeds: [] },
  };

  const palSpruce = [0x2a4828, 0x243f23, 0x31522d, 0x2c4b30];
  const palPonderosa = [0x35582e, 0x3f6434, 0x2e4e28, 0x476c3a];
  const palAspen = [0x6e8537, 0x899a3e, 0x5d7835, 0xa2a442, 0x526e34];
  const palJuniper = [0x4c5d3b, 0x405033, 0x586944, 0x626b46];

  const tRand = mulberry32(isCity ? 45072025 : isValley ? 45071999 : 45071998);
  let tPlaced = 0;
  let tGuard = 0;

  while (tPlaced < totalTreeTarget && tGuard < totalTreeTarget * 9) {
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

    if (getHighwayMask(x, z) > 0.12) continue;
    if (isCity) {
      const inMetroBounds = Math.abs(x) < 7680 && Math.abs(z) < 7680;
      if (inMetroBounds) {
        if (x > -960 && x < -720 && z > 960 && z < 1200) continue;
        if (x > 2760 && x < 3600 && z > -2880 && z < -1920) continue;
        if (getCityStreetMask(x, z) > 0.1) continue;
        if (Math.abs(x - HIGHWAY_X) < 62) continue;
        const gx = Math.floor(x / 120);
        const gz = Math.floor(z / 120);
        const inPark = isCityParkCell(gx, gz);
        const onRiverEsplanade = Math.abs(x - METRO_RIVER_X) > 46 && Math.abs(x - METRO_RIVER_X) < 110;
        if (!inPark && !onRiverEsplanade) {
          if (Math.max(Math.abs(x), Math.abs(z)) < 2380) continue;
          // Inside suburban block: keep clear of house lot bands (|lz| in 13..35)
          const lz = z - (gz * 120 + 60);
          if (Math.abs(lz) > 10 && Math.abs(lz) < 35) continue;
        }
      }
    } else if (getRoadMask(x, z) > 0.12) {
      continue;
    }
    if ((isValley || isCity) && getRiverMask(x, z, mapId) > 0.03) continue;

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
    if (y < WATER_Y + 0.35 || y > 540) continue;

    // Pick species realistically by elevation & moisture
    const nearWater =
      (isValley && Math.abs(x - getMainRiverX(z)) < 320) ||
      (isCity && Math.abs(x - METRO_RIVER_X) < 180);
    const nearCoTown = Math.abs(z) > 12500;
    const spRoll = tRand();
    let species: TreeArchetype;
    let pal: number[];
    let h: number;
    let wRatio: number;

    if (isCity) {
      const inMetro = Math.abs(x) < 7700 && Math.abs(z) < 7700;
      if (inMetro) {
        species = spRoll < 0.62 ? 'aspen' : spRoll < 0.86 ? 'ponderosa' : 'spruce';
      } else if (y > 95) {
        species = spRoll < 0.56 ? 'spruce' : spRoll < 0.86 ? 'ponderosa' : 'juniper';
      } else if (nearWater || nearCoTown) {
        species = spRoll < 0.50 ? 'aspen' : spRoll < 0.80 ? 'ponderosa' : 'spruce';
      } else {
        species = spRoll < 0.42 ? 'ponderosa' : spRoll < 0.72 ? 'aspen' : spRoll < 0.90 ? 'spruce' : 'juniper';
      }
    } else if (isValley) {
      if (y > 95) {
        species = spRoll < 0.60 ? 'spruce' : spRoll < 0.88 ? 'ponderosa' : 'juniper';
      } else if (nearWater || nearCoTown) {
        species = spRoll < 0.42 ? 'aspen' : spRoll < 0.72 ? 'ponderosa' : 'spruce';
      } else {
        species =
          spRoll < 0.34
            ? 'spruce'
            : spRoll < 0.66
              ? 'ponderosa'
              : spRoll < 0.86
                ? 'aspen'
                : 'juniper';
      }
    } else {
      if (nearCoTown) {
        species = spRoll < 0.38 ? 'ponderosa' : spRoll < 0.72 ? 'aspen' : spRoll < 0.88 ? 'spruce' : 'juniper';
      } else if (y > 90) {
        species = spRoll < 0.48 ? 'ponderosa' : spRoll < 0.82 ? 'juniper' : 'spruce';
      } else {
        species = spRoll < 0.74 ? 'juniper' : 'aspen';
      }
    }

    if (species === 'spruce') {
      pal = palSpruce;
      h = (9.0 + tRand() * 14.5) * (Math.hypot(x, z) > 1600 ? 1.12 : 1.0);
      wRatio = 0.40 + tRand() * 0.16;
    } else if (species === 'ponderosa') {
      pal = palPonderosa;
      h = (10.5 + tRand() * 15.0) * (Math.hypot(x, z) > 1600 ? 1.12 : 1.0);
      wRatio = 0.48 + tRand() * 0.22;
    } else if (species === 'aspen') {
      pal = palAspen;
      h = isCity && Math.abs(x) < 7700 && Math.abs(z) < 7700 ? 8.5 + tRand() * 9.5 : 7.2 + tRand() * 10.5;
      wRatio = 0.56 + tRand() * 0.26;
    } else {
      pal = palJuniper;
      h = 4.2 + tRand() * 5.2;
      wRatio = 0.78 + tRand() * 0.32;
    }

    const w = h * wRatio;
    const bucket = archetypeBuckets[species];
    bucket.offsets.push(x, y, z);
    bucket.scales.push(w, h, w);
    _tmpCol.setHex(pal[Math.floor(tRand() * pal.length)]);
    bucket.tints.push(_tmpCol.r * 1.48, _tmpCol.g * 1.48, _tmpCol.b * 1.48);
    bucket.yaws.push(tRand() * Math.PI * 2);
    bucket.seeds.push(tRand(), tRand());
    tPlaced++;
  }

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
      uniform float uFireTime;
      uniform float uSimTime;
      uniform float uShockRadius;
      uniform float uScorchRadius;
      uniform float uWildfireRadius;
      uniform float uDirectIgniteRadius;
      uniform float uForestBurn;
      uniform float uForestStorm;
      uniform float uForestSmolder;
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
        if (dCam > 28000.0) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          return;
        }
        float rGZ = length(aOffset.xz);
        float vaporized = step(rGZ, uFireballRadius * 1.08 + 5.0) * step(1.0, uFireballRadius);
        float isFoliage = step(0.5, aPart);

        float passed = smoothstep(rGZ - 8.0, rGZ + 30.0, uShockRadius);
        float blastFront = smoothstep(rGZ - 10.0, rGZ + 14.0, uShockRadius) *
                           (1.0 - smoothstep(rGZ + 14.0, rGZ + 240.0, uShockRadius));

        float snapMask = 1.0 - smoothstep(
          uBlowdownRadius * (0.65 + aSeed.x * 0.44),
          uBlowdownRadius * (1.20 + aSeed.x * 0.36),
          rGZ
        );
        float heavyMask = 1.0 - smoothstep(
          uDamageRadius * (0.70 + aSeed.y * 0.36),
          uDamageRadius * (1.38 + aSeed.y * 0.38),
          rGZ
        );
        float gustMask = 1.0 - smoothstep(uGustRadius * 0.48, uGustRadius * 1.28, rGZ);

        // Wildfire & thermal ignition reach per tree
        float ignThreshScale = 0.78 + aSeed.x * 0.44;
        float thermalIgnited = (1.0 - smoothstep(uDirectIgniteRadius * ignThreshScale * 0.8, uDirectIgniteRadius * ignThreshScale * 1.15, rGZ)) *
                               step(20.0, uDirectIgniteRadius) * uThermalDose;
        float wildfireMask = (1.0 - smoothstep(uWildfireRadius * (0.75 + aSeed.y * 0.35), uWildfireRadius * (1.02 + aSeed.y * 0.35), rGZ)) *
                             step(40.0, uWildfireRadius) * smoothstep(2.0, 22.0, uSimTime);
        float fireConsumed = max(thermalIgnited, wildfireMask) * smoothstep(14.0, 290.0, max(0.0, uSimTime - 6.0));

        // Supersonic blast wind + wildfire consumption strips & shrinks burned foliage crowns down to blackened limbs
        float stripAmt = clamp(
          passed * isFoliage * clamp(snapMask * 0.90 + heavyMask * 0.62 + gustMask * 0.18, 0.0, 0.92) +
          isFoliage * fireConsumed * 0.58,
          0.0,
          0.95
        );
        vec3 localP = position * aScale * (1.0 - vaporized);
        if (isFoliage > 0.5) {
          localP.xz *= (1.0 - stripAmt * (0.74 + 0.20 * aSeed.y));
          localP.y = mix(localP.y, position.y * aScale.y * 0.82, stripAmt * 0.42);
        }

        // Rotate around Y
        float cs = cos(aYaw);
        float sn = sin(aYaw);
        vec3 pr = vec3(localP.x * cs - localP.z * sn, localP.y, localP.x * sn + localP.z * cs);
        vec3 nr = vec3(normal.x * cs - normal.z * sn, normal.y, normal.x * sn + normal.z * cs);

        // Ambient valley wind sway + cyclonic firestorm wind buffeting when forest firestorm is active
        float ambientBreeze = sin(uFireTime * 1.35 + aOffset.x * 0.025 + aSeed.x * 6.283) * 0.022 * (1.0 - passed * 0.8);
        float stormWind = sin(uFireTime * 4.8 + aSeed.x * 19.0 + aOffset.z * 0.03) * uForestStorm * wildfireMask * 0.068;
        pr.x += (ambientBreeze + stormWind) * pr.y;
        pr.z += cos(uFireTime * 4.2 + aSeed.y * 17.0) * uForestStorm * wildfireMask * 0.045 * pr.y;

        // Radial blast direction with natural terrain scatter
        vec2 outDir = rGZ > 0.1 ? aOffset.xz / rGZ : vec2(1.0, 0.0);
        float scatter = (aSeed.y - 0.5) * 0.34 * (0.3 + 0.7 * snapMask);
        float csS = cos(scatter);
        float snS = sin(scatter);
        vec2 blastDir = vec2(outDir.x * csS - outDir.y * snS, outDir.x * snS + outDir.y * csS);

        // Dynamic shock-front whip + stump-hinge blowdown snap + persistent wind lean
        float fallAngle =
          snapMask * (1.44 + aSeed.x * 0.08) +
          (1.0 - snapMask) * heavyMask * (0.52 + aSeed.x * 0.62) +
          (1.0 - heavyMask) * gustMask * (0.12 + aSeed.y * 0.22);
        float whipPhase = clamp((uShockRadius - rGZ) * 0.072, 0.0, 6.28318);
        float whip = blastFront * (0.20 + 0.42 * max(heavyMask, gustMask)) * sin(whipPhase + aSeed.x * 2.2);
        float theta = clamp(passed * fallAngle + whip * (1.0 - snapMask * 0.55), 0.0, 1.52);

        float hingeY = (0.12 + aSeed.x * 0.11) * aScale.y;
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

          // Transient downwind crown shear during shock wave passage
          pr.xz += blastDir * (blastFront * isFoliage * max(heavyMask, snapMask) * aScale.y * 0.25);

          float nRad = dot(nr.xz, blastDir);
          float nPerp = dot(nr.xz, perpDir);
          nr = vec3(
            blastDir.x * (nRad * csT + nr.y * snT) + perpDir.x * nPerp,
            nr.y * csT - nRad * snT,
            blastDir.y * (nRad * csT + nr.y * snT) + perpDir.y * nPerp
          );
        }

        vec3 wp = aOffset + pr;
        // Directional thermal charring + wildfire soot consumption
        float gzFacing = clamp(dot(normalize(nr.xz + vec2(0.0001)), -outDir) * 0.65 + 0.35, 0.0, 1.0);
        float scorch = (1.0 - smoothstep(uScorchRadius * 0.28, uScorchRadius * 1.48, rGZ)) * uThermalDose;
        float totalChar = clamp(max(scorch * (0.55 + 0.45 * isFoliage) * (0.45 + 0.55 * gzFacing), fireConsumed * 0.92), 0.0, 0.96);
        vec3 baseCol = color * mix(vec3(1.0), aTint, isFoliage);
        vec3 charCol = mix(vec3(0.09, 0.072, 0.058), vec3(0.042, 0.038, 0.036), isFoliage);
        vColor = mix(baseCol, charCol, totalChar);

        // Multi-stage tree fire emission:
        // 1) Pre-shock canopy flashover (flickering yellow-orange on GZ-facing crown)
        // 2) Blast snuff knockdown when supersonic shock wave slams through
        // 3) Re-ignited long-burning wildfire & firestorm trunk/crown blaze + cherry-red smoldering wood coals
        float flicker = 0.72 + 0.28 * sin(uFireTime * 11.5 + aSeed.x * 37.0 + aSeed.y * 19.0);
        float preShockFire =
          thermalIgnited * isFoliage * (1.0 - passed * 0.85) * (0.42 + 0.58 * gzFacing) * flicker;
        float longBurnEnvelope = smoothstep(5.0, 22.0, uSimTime) * (1.0 - smoothstep(260.0, 580.0, uSimTime) * 0.78);
        float wildfireFlame =
          wildfireMask * longBurnEnvelope * (0.35 + 0.65 * clamp(uForestBurn, 0.0, 1.2)) *
          (1.0 - blastFront * 0.70) * (0.52 + 0.48 * (1.0 - isFoliage * 0.35)) * flicker;
        float postSmolder =
          wildfireMask * smoothstep(28.0, 110.0, uSimTime) *
          (0.28 + 0.55 * (1.0 - isFoliage)) * clamp(uForestSmolder + uForestBurn * 0.4, 0.0, 1.0) *
          (0.75 + 0.25 * sin(uFireTime * 3.8 + aSeed.y * 29.0));

        vEmissive =
          vec3(1.25, 0.52, 0.10) * preShockFire * 1.45 +
          vec3(1.18, 0.40, 0.07) * wildfireFlame * (1.35 + uForestStorm * 0.75) +
          vec3(0.85, 0.16, 0.025) * postSmolder * 0.92;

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

  for (const species of ['spruce', 'ponderosa', 'aspen', 'juniper'] as TreeArchetype[]) {
    const bucket = archetypeBuckets[species];
    const count = bucket.yaws.length;
    if (count === 0) continue;

    const baseGeo = buildTreeArchetypeGeometry(species);
    disposableGeos.push(baseGeo);

    const treeInstGeo = new THREE.InstancedBufferGeometry();
    treeInstGeo.index = baseGeo.index;
    treeInstGeo.attributes.position = baseGeo.attributes.position;
    treeInstGeo.attributes.normal = baseGeo.attributes.normal;
    treeInstGeo.attributes.color = baseGeo.attributes.color;
    treeInstGeo.attributes.aPart = baseGeo.attributes.aPart;
    treeInstGeo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(new Float32Array(bucket.offsets), 3));
    treeInstGeo.setAttribute('aScale', new THREE.InstancedBufferAttribute(new Float32Array(bucket.scales), 3));
    treeInstGeo.setAttribute('aTint', new THREE.InstancedBufferAttribute(new Float32Array(bucket.tints), 3));
    treeInstGeo.setAttribute('aYaw', new THREE.InstancedBufferAttribute(new Float32Array(bucket.yaws), 1));
    treeInstGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(bucket.seeds), 2));
    treeInstGeo.instanceCount = count;
    treeInstGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 20, 0), 98000);
    disposableGeos.push(treeInstGeo);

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
    wallTime = 0,
    forestFire?: ForestFireState,
    fireTime = wallTime
  ) => {
    uniforms.uTime.value = blast.t;
    uniforms.uFireTime.value = fireTime;
    uniforms.uCraterProgress.value = blast.craterProgress;
    uniforms.uCraterRadius.value = blast.craterRadius;
    uniforms.uScorchRadius.value = blast.scorchRadius;
    uniforms.uTrinititeHeat.value = blast.trinititeHeat;
    uniforms.uThermalDose.value = blast.thermalDose;
    uniforms.uShockRadius.value = blast.shockRadius;
    uniforms.uShockAlpha.value = blast.shockAlpha;
    uniforms.uWildfireRadius.value = forestFire?.wildfireRadiusM ?? 0;
    uniforms.uForestBurn.value = forestFire?.burnIntensity ?? 0;
    uniforms.uForestSmolder.value = forestFire?.smolderIntensity ?? 0;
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
    scrubUniforms.uFireTime.value = fireTime;
    scrubUniforms.uDirectIgniteRadius.value = forestFire?.directIgniteRadiusM ?? 0;
    scrubUniforms.uForestStorm.value = forestFire?.firestormIntensity ?? 0;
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
