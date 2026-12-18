export const YIELD_KT = 21.0;
export const EFFECTIVE_SURFACE_YIELD_KT = 33.6; // ~1.6x Mach-stem ground reflection factor
export const TOWER_HEIGHT_M = 30.48; // 100-ft steel shot tower
export const BURST_HEIGHT_M = 29.0; // Gadget core center inside cab
export const AMBIENT_PRESSURE_KPA = 84.5; // Jornada del Muerto ~1,500 m elevation
export const AMBIENT_PRESSURE_PSI = 12.256;
export const AMBIENT_DENSITY_KG_M3 = 1.03;
export const SOUND_SPEED_M_S = 343.5; // ~19°C humid pre-dawn air

export const TIME_MIN = -10.0;
export const TIME_MAX = 600.0;

export type MapId = 'desert' | 'river_valley' | 'city';

export interface MapOption {
  id: MapId;
  label: string;
  shortLabel: string;
  subtitle: string;
}

export const MAP_OPTIONS: MapOption[] = [
  {
    id: 'desert',
    label: 'Jornada Desert',
    shortLabel: 'DESERT',
    subtitle: '1945 Alamogordo Basin',
  },
  {
    id: 'river_valley',
    label: 'Timberline River Valley',
    shortLabel: 'VALLEY',
    subtitle: 'Forested Rivers & Bridges',
  },
  {
    id: 'city',
    label: 'Metropolis & Suburbs',
    shortLabel: 'CITY',
    subtitle: 'Downtown Skyline & Suburbs',
  },
];

export type NukeYieldId =
  | 'davy'
  | 'kt_0_5'
  | 'kt_5'
  | 'little_boy'
  | 'trinity'
  | 'kt_125'
  | 'ivy_king'
  | 'castle_bravo'
  | 'tsar_bomba';

export interface NukeYieldConfig {
  id: NukeYieldId;
  name: string;
  shortLabel: string;
  yieldKt: number;
  yieldDisplay: string;
}

export const NUKE_YIELDS: NukeYieldConfig[] = [
  { id: 'davy', name: 'DAVY CROCKETT', shortLabel: '20t', yieldKt: 0.02, yieldDisplay: '20 TONS' },
  { id: 'kt_0_5', name: 'TACTICAL 0.5 KT', shortLabel: '0.5kt', yieldKt: 0.5, yieldDisplay: '0.5 KT' },
  { id: 'kt_5', name: 'TACTICAL 5 KT', shortLabel: '5kt', yieldKt: 5.0, yieldDisplay: '5.0 KT' },
  { id: 'little_boy', name: 'LITTLE BOY', shortLabel: '15kt', yieldKt: 15.0, yieldDisplay: '15.0 KT' },
  { id: 'trinity', name: 'TRINITY', shortLabel: '21kt', yieldKt: 21.0, yieldDisplay: '21.0 KT' },
  { id: 'kt_125', name: 'STRATEGIC 125 KT', shortLabel: '125kt', yieldKt: 125.0, yieldDisplay: '125 KT' },
  { id: 'ivy_king', name: 'IVY KING', shortLabel: '500kt', yieldKt: 500.0, yieldDisplay: '500 KT' },
  { id: 'castle_bravo', name: 'CASTLE BRAVO', shortLabel: '15Mt', yieldKt: 15000.0, yieldDisplay: '15.0 MT' },
  { id: 'tsar_bomba', name: 'TSAR BOMBA', shortLabel: '50Mt', yieldKt: 50000.0, yieldDisplay: '50.0 MT' },
];

export function getYieldConfig(id: NukeYieldId): NukeYieldConfig {
  return (
    NUKE_YIELDS.find((y) => y.id === id) ??
    NUKE_YIELDS.find((y) => y.id === 'trinity') ??
    NUKE_YIELDS[0]
  );
}

// Deterministic PRNG (Mulberry32)
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Fast 2D integer hash -> [0, 1]
export function hash2(x: number, y: number): number {
  let n = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function clamp(x: number, min: number, max: number): number {
  return x < min ? min : x > max ? max : x;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// Smooth 2D value noise in [0, 1]
export function noise2D(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

export function fbm2D(x: number, y: number, octaves = 4): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    value += amp * noise2D(x * freq, y * freq);
    norm += amp;
    freq *= 2.03;
    amp *= 0.5;
  }
  return value / norm;
}

export interface SiteCoord {
  id: string;
  name: string;
  shortLabel: string;
  x: number;
  z: number;
  distanceM: number;
  arrivalS: number;
  peakPsi: number;
  heightOffsetM: number;
}

function getShockRadius21Kt(t: number): number {
  if (t <= 0) return 0;
  const sedov = 544.0 * Math.pow(t, 0.4);
  const decay = Math.pow(1.0 + Math.pow(t / 0.85, 0.9), 0.4444444);
  return SOUND_SPEED_M_S * t + sedov / decay;
}

/**
 * Exact monotonic shockwave radius R_s(t) in meters using Hopkinson-Cranz cube-root scaling
 * anchored to the 21.0 kt Trinity near-surface burst.
 */
export function getShockRadius(t: number, yieldKt = YIELD_KT): number {
  if (t <= 0) return 0;
  const s = Math.cbrt(Math.max(0.001, yieldKt) / YIELD_KT);
  return s * getShockRadius21Kt(t / s);
}

/**
 * Shock front radial velocity dR/dt in m/s (finite difference for strict consistency).
 */
export function getShockVelocity(t: number, yieldKt = YIELD_KT): number {
  if (t <= 0) return 0;
  const dt = Math.max(1e-6, t * 0.002);
  return (
    (getShockRadius(t + dt, yieldKt) - getShockRadius(Math.max(0, t - dt), yieldKt)) /
    (t - dt < 0 ? t + dt : 2 * dt)
  );
}

/**
 * Exact shock arrival time t_s (seconds) at horizontal distance d (meters) via binary search.
 */
export function getShockArrivalTime(distanceM: number, yieldKt = YIELD_KT): number {
  if (distanceM <= 0) return 0;
  let lo = 0;
  let hi = Math.max(0.01, distanceM / SOUND_SPEED_M_S + 2.0);
  while (getShockRadius(hi, yieldKt) < distanceM) hi *= 1.5;
  for (let i = 0; i < 42; i++) {
    const mid = 0.5 * (lo + hi);
    if (getShockRadius(mid, yieldKt) < distanceM) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/**
 * Kinney-Graham peak incident side-on overpressure (psi) at distance d (meters),
 * adjusted for ~1.6x near-surface Mach-stem reflection and 1,500 m elevation.
 */
export function getPeakOverpressurePsi(distanceM: number, yieldKt = YIELD_KT): number {
  const r = Math.max(12, distanceM);
  const wKg = Math.max(0.001, yieldKt) * 1.6 * 1e6;
  const z = r / Math.cbrt(wKg); // scaled distance m / kg^(1/3)
  const num = 808 * (1 + (z / 4.5) * (z / 4.5));
  const d1 = Math.sqrt(1 + (z / 0.048) * (z / 0.048));
  const d2 = Math.sqrt(1 + (z / 0.32) * (z / 0.32));
  const d3 = Math.sqrt(1 + (z / 1.35) * (z / 1.35));
  const ratio = num / (d1 * d2 * d3);
  return ratio * AMBIENT_PRESSURE_PSI;
}

/**
 * Radiant thermal fluence Q (cal/cm²) at horizontal distance d (meters),
 * accounting for 35% thermal partition (1 kt = 10^12 cal), ~28 km Jornada clear-air transmittance,
 * and near-surface ground-scatter reflection.
 */
export function getThermalFluenceCalCm2(distanceM: number, yieldKt = YIELD_KT): number {
  const slantM = Math.max(25, Math.hypot(distanceM, BURST_HEIGHT_M));
  const slantCm = slantM * 100.0;
  const totalCal = Math.max(0.001, yieldKt) * 1.0e12 * 0.35 * 1.18;
  const transmittance = Math.exp(-slantM / 28000.0);
  return (totalCal / (4.0 * Math.PI * slantCm * slantCm)) * transmittance;
}

/**
 * Cumulative fraction [0..1] of the second thermal pulse delivered by simulation time t (seconds).
 */
export function getThermalPulseFraction(t: number, yieldKt = YIELD_KT): number {
  if (t <= 0) return 0;
  const thermalScale = clamp(Math.pow(Math.max(0.001, yieldKt) / YIELD_KT, 0.42), 0.14, 7.5);
  const tEff = t / thermalScale;
  return smoothstep(0.035, 1.35, tEff);
}

/**
 * Approximate blackbody-inspired luminous RGB tint [0..1] for apparent fireball temperature (K).
 */
export function temperatureToRGB(kelvin: number): [number, number, number] {
  const k = clamp(kelvin, 900, 40000);
  if (k > 10000) {
    const u = smoothstep(10000, 32000, k);
    return [lerp(1.0, 0.78, u), lerp(0.98, 0.89, u), 1.0];
  }
  if (k > 6000) {
    const u = (k - 6000) / 4000;
    return [1.0, lerp(0.91, 0.98, u), lerp(0.76, 1.0, u)];
  }
  if (k > 3200) {
    const u = (k - 3200) / 2800;
    return [1.0, lerp(0.56, 0.91, u), lerp(0.22, 0.76, u)];
  }
  if (k > 1700) {
    const u = (k - 1700) / 1500;
    return [lerp(0.86, 1.0, u), lerp(0.21, 0.56, u), lerp(0.06, 0.22, u)];
  }
  const u = (k - 900) / 800;
  return [lerp(0.32, 0.86, u), lerp(0.11, 0.21, u), lerp(0.08, 0.06, u)];
}

export interface BlastState {
  t: number;
  yieldKt: number;
  detonated: boolean;
  phaseLabel: string;
  phaseCode: string;

  // Fireball & Mushroom Cloud Geometry (meters)
  fireballRadius: number;
  earlyFireballRadius: number;
  fireballCenterY: number;
  fireballTopY: number;
  capRadius: number;
  capHeight: number;
  capCenterY: number;
  stemRadiusBase: number;
  stemRadiusWaist: number;
  stemTopY: number;
  stemFactor: number; // 0 = pure dome / non-mushroom plume, 1 = full rising stem + mushroom
  torusMorph: number; // 0 = hemisphere dome, 1 = rolling torus
  anvilFactor: number; // 0 = round dome, 1 = flattened tropopause anvil
  mushroomFactor: number; // 0 for sub-0.25 kt bursts (no mushroom cloud), 1 for >= 0.65 kt
  pileusFactor: number; // 0..1 high-altitude condensation ice-cap dome
  vortexAngle: number; // accumulated poloidal rotation
  stemRise: number; // accumulated vertical suction offset

  // Thermodynamics & Optics
  temperatureK: number;
  luminosity: number; // normalized [0..2.5], includes double-flash
  flashIntensity: number; // sky/scene illumination impulse
  coreHeat: number; // 0..1 internal glowing core visibility
  blisterMottle: number; // 0..1 Brixner honeycomb opacity at 1st thermal minimum
  violetGlow: number; // 0..1 signature Trinity ionized-air purple glow
  flashRGB: [number, number, number];
  ropeTrickFactor: number; // 0..1 guy-wire plasma spikes (0.2 ms - 28 ms)
  ropeTrickLength: number; // meters out from burst along guy wires

  // Shockwave & Condensation
  shockRadius: number;
  shockVelocity: number;
  shockMach: number;
  shockBreakaway: number; // 0 before separation, 1 fully peeled off fireball
  shockAlpha: number;
  wilsonAlpha: number;
  wilsonRadius: number;
  collarFactor: number; // stem condensation skirt rings
  baseSurgeRadius: number;
  baseSurgeHeight: number;
  baseSurgeAlpha: number;

  // Ground Effects
  craterProgress: number; // 0..1
  craterRadius: number; // meters
  scorchRadius: number; // meters
  trinititeHeat: number; // 0..1 (1 = molten orange-white, 0 = cooled jade green)
  thermalDose: number; // 0..1 cumulative radiant scorch
}

const ZERO_STATE: BlastState = {
  t: 0,
  yieldKt: YIELD_KT,
  detonated: false,
  phaseLabel: 'PRE-DETONATION',
  phaseCode: 'ARMED',
  fireballRadius: 0,
  earlyFireballRadius: 0,
  fireballCenterY: BURST_HEIGHT_M,
  fireballTopY: BURST_HEIGHT_M,
  capRadius: 0,
  capHeight: 0,
  capCenterY: BURST_HEIGHT_M,
  stemRadiusBase: 0,
  stemRadiusWaist: 0,
  stemTopY: 0,
  stemFactor: 0,
  torusMorph: 0,
  anvilFactor: 0,
  mushroomFactor: 0,
  pileusFactor: 0,
  vortexAngle: 0,
  stemRise: 0,
  temperatureK: 292,
  luminosity: 0,
  flashIntensity: 0,
  coreHeat: 0,
  blisterMottle: 0,
  violetGlow: 0,
  flashRGB: [1, 0.96, 0.88],
  ropeTrickFactor: 0,
  ropeTrickLength: 0,
  shockRadius: 0,
  shockVelocity: 0,
  shockMach: 1,
  shockBreakaway: 0,
  shockAlpha: 0,
  wilsonAlpha: 0,
  wilsonRadius: 0,
  collarFactor: 0,
  baseSurgeRadius: 0,
  baseSurgeHeight: 0,
  baseSurgeAlpha: 0,
  craterProgress: 0,
  craterRadius: 172,
  scorchRadius: 740,
  trinititeHeat: 0,
  thermalDose: 0,
};

// Empirical Glasstone-Dolan stabilized plume top height (m) & cap radius (m)
const PLUME_KNOTS: Array<{ w: number; topM: number; capR: number }> = [
  { w: 0.005, topM: 220, capR: 48 },
  { w: 0.02, topM: 390, capR: 82 },
  { w: 0.25, topM: 1850, capR: 380 },
  { w: 1.0, topM: 3800, capR: 780 },
  { w: 15.0, topM: 10800, capR: 2100 },
  { w: 21.0, topM: 12200, capR: 2400 },
  { w: 500.0, topM: 22800, capR: 6400 },
  { w: 15000.0, topM: 38500, capR: 24000 },
  { w: 50000.0, topM: 61000, capR: 42000 },
];

function getStabilizedPlumeMetrics(yieldKt: number): { topM: number; capR: number } {
  const w = clamp(yieldKt, 0.005, 100000);
  if (w <= PLUME_KNOTS[0].w) return { topM: PLUME_KNOTS[0].topM, capR: PLUME_KNOTS[0].capR };
  for (let i = 0; i < PLUME_KNOTS.length - 1; i++) {
    const a = PLUME_KNOTS[i];
    const b = PLUME_KNOTS[i + 1];
    if (w <= b.w) {
      const u = (Math.log(w) - Math.log(a.w)) / (Math.log(b.w) - Math.log(a.w));
      return {
        topM: lerp(a.topM, b.topM, u),
        capR: lerp(a.capR, b.capR, u),
      };
    }
  }
  const last = PLUME_KNOTS[PLUME_KNOTS.length - 1];
  const scale = Math.pow(w / last.w, 0.28);
  return { topM: last.topM * scale, capR: last.capR * scale };
}

export function evaluateBlastState(tRaw: number, yieldKt = YIELD_KT): BlastState {
  const t = clamp(tRaw, TIME_MIN, TIME_MAX);
  const w = Math.max(0.001, yieldKt);
  const blastScale = Math.cbrt(w / YIELD_KT);
  const fireballScale = Math.pow(w / YIELD_KT, 0.39);
  const thermalTimeScale = clamp(Math.pow(w / YIELD_KT, 0.42), 0.14, 7.5);
  const cloudScale = clamp(Math.pow(w / YIELD_KT, 0.24), 0.22, 4.4);
  const craterRadius = clamp(172 * blastScale, 24, 2600);
  const scorchRadius = clamp(740 * Math.pow(w / YIELD_KT, 0.38), 110, 18000);

  if (t <= 0) {
    return {
      ...ZERO_STATE,
      t,
      yieldKt: w,
      craterRadius,
      scorchRadius,
      phaseLabel: t > -10 ? 'TERMINAL COUNTDOWN' : 'PRE-DETONATION',
      phaseCode: t >= -3 ? 'ARMED' : 'STANDBY',
    };
  }

  // Shockwave kinematics
  const shockRadius = getShockRadius(t, w);
  const shockVelocity = getShockVelocity(t, w);
  const shockMach = shockVelocity / SOUND_SPEED_M_S;

  // Fireball early luminous radius: Sedov-Taylor up to breakaway, then saturates at ~228 * fireballScale m
  const tEff = t / thermalTimeScale;
  const rHydro = 532.0 * Math.pow(t / blastScale, 0.4) * blastScale;
  const rLuminousMax = 228.0 * fireballScale;
  const rLuminous = rLuminousMax * (1.0 - Math.exp(-Math.pow(tEff / 0.055, 0.52)));
  const hydroBlend = smoothstep(0.012 * thermalTimeScale, 0.09 * thermalTimeScale, t);
  const earlyFireballR = lerp(rHydro, Math.max(rLuminousMax * 0.5, rLuminous), hydroBlend);

  // Double-flash apparent temperature (K), time-scaled to yield
  const firstPulseK = 54000 / Math.pow(1 + tEff / 0.00036, 0.86);
  const minDip = Math.exp(-Math.pow((Math.log(Math.max(1e-6, tEff)) - Math.log(0.016)) / 0.72, 2));
  const minFloorK = 2180 * smoothstep(0.0005, 0.004, tEff) * (1 - smoothstep(0.04, 0.22, tEff));
  const secondMaxK =
    7650 *
    smoothstep(0.016, 0.15, tEff) *
    (1 / Math.pow(1 + Math.max(0, tEff - 0.15) / 1.05, 0.66));
  const lateCoolK = (2250 / Math.pow(1 + tEff / 5.5, 0.58)) * smoothstep(0.3, 1.5, tEff);
  const rawTemp = Math.max(firstPulseK * (1 - 0.42 * minDip), minFloorK, secondMaxK, lateCoolK);
  const temperatureK = clamp(rawTemp, 320, 60000);

  // Brixner mottled honeycomb opacity (peaks right around thermal minimum)
  const blisterMottle =
    smoothstep(0.002, 0.012, tEff) * (1.0 - smoothstep(0.028, 0.16, tEff));

  // Luminous intensity (double-flash signature for scene lighting & bloom)
  const yieldGlowBoost = clamp(Math.pow(w / YIELD_KT, 0.12), 0.65, 1.55);
  const pulse1 = Math.exp(-tEff / 0.009) * 1.48;
  const minBridge = 0.34 * smoothstep(0.002, 0.010, tEff) * (1 - smoothstep(0.06, 0.24, tEff));
  const pulse2 =
    1.22 *
    smoothstep(0.015, 0.14, tEff) *
    Math.pow(1 + Math.max(0, tEff - 0.16) / 1.15, -0.82);
  const glowTail = 0.30 * smoothstep(0.4, 2.0, tEff) * Math.exp(-tEff / 15.0);
  const luminosity = (pulse1 + minBridge + pulse2 + glowTail) * yieldGlowBoost;
  const flashIntensity = clamp(luminosity, 0, 2.15);

  const coreHeat =
    tEff < 0.012
      ? 1.0
      : clamp(
          (1.0 - 0.58 * blisterMottle) *
            Math.pow(1 + Math.max(0, tEff - 0.08) / 2.6, -0.78),
          0,
          1
        );

  // Signature ionized-air violet-purple sheen
  const violetGlow =
    smoothstep(0.5, 2.8, tEff) * (1.0 - smoothstep(14.0, 42.0, tEff)) * 0.78;

  // Buoyant ascent & plume / mushroom cloud growth calibrated to Glasstone-Dolan
  // Yields under 0.25 kt produce a turbulent rising smoke & dust plume rather than a mushroom cloud.
  const mushroomFactor = w < 0.25 ? 0.0 : smoothstep(0.25, 0.65, w);
  const plume = getStabilizedPlumeMetrics(w);

  const tRiseStart = 0.18 * Math.min(2.5, thermalTimeScale);
  const tRise = Math.max(0, t - tRiseStart);
  const riseTau =
    mushroomFactor > 0.01
      ? 118.0 * clamp(Math.pow(w / YIELD_KT, 0.14), 0.42, 1.85)
      : 26.0;
  const capTau =
    mushroomFactor > 0.01
      ? 105.0 * clamp(Math.pow(w / YIELD_KT, 0.14), 0.45, 1.95)
      : 22.0;

  const riseFrac = 1.0 - Math.exp(-Math.pow(tRise / riseTau, 0.86));
  const capFrac = 1.0 - Math.exp(-Math.pow(Math.max(0, t - 0.65 * Math.min(2.0, thermalTimeScale)) / capTau, 0.84));

  const torusMorph =
    mushroomFactor *
    smoothstep(0.85 * Math.min(2.2, thermalTimeScale), 5.8 * Math.min(2.2, thermalTimeScale), t);
  const anvilFactor = mushroomFactor * smoothstep(45.0, 320.0, t);
  const pileusFactor =
    mushroomFactor * smoothstep(6.5, 16.0, t) * (1.0 - smoothstep(85.0, 195.0, t));

  const capRadius = Math.max(earlyFireballR, earlyFireballR * 0.88 + plume.capR * capFrac);
  const aspectY =
    mushroomFactor > 0.01
      ? lerp(0.92, 0.50, torusMorph) * lerp(1.0, 0.44, anvilFactor)
      : lerp(0.90, 1.12, smoothstep(0.5, 24.0, t));
  const capHeight = capRadius * aspectY;

  const targetCapCenterMax =
    mushroomFactor > 0.01
      ? Math.max(80, plume.topM - plume.capR * 0.22)
      : Math.max(68, plume.topM - plume.capR * 0.65);
  const buoyantLift = targetCapCenterMax * riseFrac;

  const fireballCenterY =
    BURST_HEIGHT_M * (1.0 - smoothstep(0.0006, 0.004, t) * 0.55) +
    smoothstep(0.05, 0.8, t) * 44.0 * clamp(fireballScale, 0.35, 3.0) +
    buoyantLift;
  const capCenterY = Math.max(capHeight * 0.38, fireballCenterY);
  const fireballTopY = Math.max(BURST_HEIGHT_M + earlyFireballR, capCenterY + capHeight);
  const fireballRadius = capRadius;

  // Rising dirt stem (suppressed for sub-0.25 kt bursts so they don't form a mushroom stem)
  const stemFactor =
    mushroomFactor *
    smoothstep(0.45 * Math.min(2.0, thermalTimeScale), 2.8 * Math.min(2.0, thermalTimeScale), t);
  const stemTopY = Math.max(0, capCenterY - capHeight * 0.25);
  const waistRatio = lerp(0.11, 0.14, smoothstep(20.0, 50000.0, w));
  const stemRadiusWaist =
    Math.max(18.0, plume.capR * waistRatio) * (1.0 - Math.exp(-t / 34.0)) * stemFactor;
  const stemRadiusBase = stemRadiusWaist * lerp(1.65, 2.35, smoothstep(2.0, 45.0, t));

  const vortexAngle = 1.65 * Math.log(1 + t * 0.85) + 0.014 * t;
  const stemRise = 0.75 * Math.log(1 + t * 1.1) + 0.038 * t;

  // Guy-wire "rope tricks"
  const ropeTrickFactor =
    smoothstep(0.00008, 0.0005, t) * (1.0 - smoothstep(0.018, 0.036, t));
  const ropeTrickLength = earlyFireballR * 1.38 + 14.0 * smoothstep(0.0002, 0.006, t);

  // Shockwave visual visibility after breakaway
  const shockBreakaway = smoothstep(0.016 * thermalTimeScale, 0.085 * thermalTimeScale, t);
  const shockFadeDist = 2600 * clamp(blastScale, 0.25, 14.0);
  const shockAlpha =
    shockBreakaway *
    (1.0 / Math.pow(1 + shockRadius / shockFadeDist, 1.12)) *
    (1 - smoothstep(28 * clamp(blastScale, 0.5, 4.5), 58 * clamp(blastScale, 0.5, 4.5), t));

  // Wilson condensation cloud
  const wilsonAlpha =
    smoothstep(0.11 * Math.min(2.2, thermalTimeScale), 0.34 * Math.min(2.2, thermalTimeScale), t) *
    (1.0 - smoothstep(1.15 * Math.min(3.0, thermalTimeScale), 3.1 * Math.min(3.0, thermalTimeScale), t)) *
    (mushroomFactor > 0.01 ? 0.82 : 0.36);
  const wilsonRadius = lerp(
    245 * fireballScale,
    1180 * Math.max(0.28, cloudScale),
    smoothstep(0.08, 3.0 * Math.min(2.5, thermalTimeScale), t)
  );

  // Condensation skirt collars hugging the stem (mushroom yields only)
  const collarFactor =
    mushroomFactor * smoothstep(3.2, 12.0, t) * (1.0 - smoothstep(110.0, 260.0, t));

  // Ground base surge & dust skirt (wide flaring turbulent skirt for sub-0.25 kt blasts too)
  const baseSurgeRadius = lerp(
    shockRadius * 0.92,
    Math.max(earlyFireballR * 2.8, plume.capR * (mushroomFactor > 0.01 ? 0.82 : 1.75)) * (1 - Math.exp(-t / 28.0)) +
      240 * fireballScale,
    smoothstep(0.6, 5.5, t)
  );
  const baseSurgeHeight = lerp(
    36 * clamp(fireballScale, 0.25, 3.5),
    mushroomFactor > 0.01
      ? Math.max(58, plume.capR * 0.16) * clamp(cloudScale, 0.3, 2.2)
      : Math.max(38, plume.capR * 0.52),
    1 - Math.exp(-t / 18.0)
  );
  const baseSurgeAlpha =
    mushroomFactor > 0.01
      ? smoothstep(0.012, 0.25, t) * (1 - smoothstep(180, 480, t) * 0.65)
      : smoothstep(0.012, 0.22, t) * (1 - smoothstep(36, 125, t));

  // Crater excavation & Trinitite cooling
  const craterProgress = smoothstep(0.0008, 0.08 * Math.min(2.5, thermalTimeScale), t);
  const trinititeHeat =
    smoothstep(0.0008, 0.015, t) * Math.exp(-Math.max(0, t - 0.5) / (38.0 * clamp(thermalTimeScale, 0.5, 2.8)));
  const thermalDose = smoothstep(0.001, 0.65 * Math.min(2.5, thermalTimeScale), t);

  const flashRGB = temperatureToRGB(tEff < 0.005 ? Math.max(16000, temperatureK) : temperatureK);

  // Phase classification
  let phaseLabel = mushroomFactor > 0.01 ? 'STABILIZED ANVIL · DRIFT' : 'DISPERSING SMOKE PLUME';
  let phaseCode = mushroomFactor > 0.01 ? 'STABLE' : 'PLUME';
  if (tEff < 0.0008) {
    phaseLabel = 'RADIATIVE FIREBALL';
    phaseCode = 'PLASMA';
  } else if (tEff < 0.011) {
    phaseLabel = 'HYDRODYNAMIC · 1ST PULSE';
    phaseCode = 'SEDOV';
  } else if (tEff < 0.032) {
    phaseLabel = 'THERMAL MIN · BREAKAWAY';
    phaseCode = 'MINIMA';
  } else if (tEff < 0.35) {
    phaseLabel = 'SECOND THERMAL MAXIMUM';
    phaseCode = '2ND MAX';
  } else if (t < 2.6 * Math.min(2.2, thermalTimeScale)) {
    phaseLabel = 'MACH STEM · SHOCK FRONT';
    phaseCode = 'SHOCK';
  } else if (mushroomFactor <= 0.01) {
    if (t < 28.0) {
      phaseLabel = 'BUOYANT SMOKE COLUMN';
      phaseCode = 'COLUMN';
    } else if (t < 95.0) {
      phaseLabel = 'TURBULENT SMOKE PLUME';
      phaseCode = 'PLUME';
    }
  } else if (t < 26.0) {
    phaseLabel = 'BUOYANT TOROIDAL ASCENT';
    phaseCode = 'ASCENT';
  } else if (t < 95.0) {
    phaseLabel = 'MUSHROOM STEM · COLLARS';
    phaseCode = 'CLOUD';
  } else if (t < 260.0) {
    phaseLabel = 'TROPOPAUSE ANVIL SPREAD';
    phaseCode = 'ANVIL';
  }

  return {
    t,
    yieldKt: w,
    detonated: true,
    phaseLabel,
    phaseCode,
    fireballRadius,
    earlyFireballRadius: earlyFireballR,
    fireballCenterY,
    fireballTopY,
    capRadius,
    capHeight,
    capCenterY,
    stemRadiusBase,
    stemRadiusWaist,
    stemTopY,
    stemFactor,
    torusMorph,
    anvilFactor,
    mushroomFactor,
    pileusFactor,
    vortexAngle,
    stemRise,
    temperatureK,
    luminosity,
    flashIntensity,
    coreHeat,
    blisterMottle,
    violetGlow,
    flashRGB,
    ropeTrickFactor,
    ropeTrickLength,
    shockRadius,
    shockVelocity,
    shockMach,
    shockBreakaway,
    shockAlpha,
    wilsonAlpha,
    wilsonRadius,
    collarFactor,
    baseSurgeRadius,
    baseSurgeHeight,
    baseSurgeAlpha,
    craterProgress,
    craterRadius,
    scorchRadius,
    trinititeHeat,
    thermalDose,
  };
}

// Piecewise-logarithmic scrubber mapping [-10, 600] <-> [0, 1]
const SEG_ZERO = 0.12; // -10s .. 0s (linear)
const SEG_FASTAX = 0.40; // 0 .. 0.1s (log from 0.0001s)
const SEG_SHOCK = 0.66; // 0.1s .. 10s (log)
// 0.66 .. 1.0: 10s .. 600s (log)

const T_EPS = 0.0001; // 0.1 ms

export function timeToSlider(t: number): number {
  const c = clamp(t, TIME_MIN, TIME_MAX);
  if (c <= 0) {
    return ((c - TIME_MIN) / (0 - TIME_MIN)) * SEG_ZERO;
  }
  if (c <= T_EPS) {
    return SEG_ZERO;
  }
  if (c <= 0.1) {
    const f = Math.log(c / T_EPS) / Math.log(0.1 / T_EPS);
    return SEG_ZERO + f * (SEG_FASTAX - SEG_ZERO);
  }
  if (c <= 10.0) {
    const f = Math.log(c / 0.1) / Math.log(10.0 / 0.1);
    return SEG_FASTAX + f * (SEG_SHOCK - SEG_FASTAX);
  }
  const f = Math.log(c / 10.0) / Math.log(TIME_MAX / 10.0);
  return SEG_SHOCK + f * (1.0 - SEG_SHOCK);
}

export function sliderToTime(uRaw: number): number {
  const u = clamp(uRaw, 0, 1);
  if (u <= SEG_ZERO) {
    return TIME_MIN + (u / SEG_ZERO) * (0 - TIME_MIN);
  }
  if (u <= SEG_FASTAX) {
    const f = (u - SEG_ZERO) / (SEG_FASTAX - SEG_ZERO);
    return T_EPS * Math.pow(0.1 / T_EPS, f);
  }
  if (u <= SEG_SHOCK) {
    const f = (u - SEG_FASTAX) / (SEG_SHOCK - SEG_FASTAX);
    return 0.1 * Math.pow(10.0 / 0.1, f);
  }
  const f = (u - SEG_SHOCK) / (1.0 - SEG_SHOCK);
  return 10.0 * Math.pow(TIME_MAX / 10.0, f);
}

export const TIMELINE_TICKS: Array<{ label: string; time: number; pos: number; major?: boolean }> = [
  { label: '-10s', time: -10, pos: timeToSlider(-10) },
  { label: '0', time: 0, pos: timeToSlider(0), major: true },
  { label: '1ms', time: 0.001, pos: timeToSlider(0.001) },
  { label: '16ms', time: 0.016, pos: timeToSlider(0.016), major: true },
  { label: '0.1s', time: 0.1, pos: timeToSlider(0.1) },
  { label: '1s', time: 1.0, pos: timeToSlider(1.0), major: true },
  { label: '10s', time: 10.0, pos: timeToSlider(10.0) },
  { label: '30s', time: 30.0, pos: timeToSlider(30.0) },
  { label: '2m', time: 120.0, pos: timeToSlider(120.0), major: true },
  { label: '5m', time: 300.0, pos: timeToSlider(300.0) },
  { label: '10m', time: 600.0, pos: timeToSlider(600.0), major: true },
];

export type TimeScaleMode = 'auto' | '0.002' | '0.02' | '0.2' | '1' | '5' | '20' | '50';

export const TIME_SCALE_OPTIONS: Array<{ id: TimeScaleMode; label: string }> = [
  { id: 'auto', label: 'AUTO' },
  { id: '0.002', label: '0.002×' },
  { id: '0.02', label: '0.02×' },
  { id: '0.2', label: '0.2×' },
  { id: '1', label: '1× REAL' },
  { id: '5', label: '5×' },
  { id: '20', label: '20×' },
  { id: '50', label: '50×' },
];

/**
 * Smooth adaptive time-dilation factor for AUTO mode so the viewer witnesses
 * the iconic sub-millisecond Fastax fireball, 16 ms Brixner blisters, breakaway,
 * real-time structural blast transit, and full 10-minute anvil stabilization.
 */
export function getAutoTimeScale(t: number): number {
  if (t < 0) return 1.0;
  if (t < 0.004) return lerp(0.0014, 0.0038, t / 0.004);
  if (t < 0.028) return lerp(0.0038, 0.012, (t - 0.004) / 0.024);
  if (t < 0.18) return lerp(0.012, 0.085, (t - 0.028) / 0.152);
  if (t < 1.2) return lerp(0.085, 0.55, (t - 0.18) / 1.02);
  if (t < 3.5) return lerp(0.55, 1.0, (t - 1.2) / 2.3);
  if (t < 30.0) return 1.0; // Authentic real-time through S-10000 shockwave arrival
  if (t < 95.0) return lerp(1.0, 4.5, smoothstep(30.0, 95.0, t));
  return lerp(4.5, 16.0, smoothstep(95.0, 260.0, t));
}

export function formatTPlus(t: number): string {
  if (t < -0.0005) {
    const abs = Math.abs(t);
    return `T − ${abs.toFixed(2).padStart(5, '0')} s`;
  }
  if (t <= 0.00001) {
    return 'T + 0.00 ms';
  }
  if (t < 0.01) {
    return `T + ${(t * 1000).toFixed(2)} ms`;
  }
  if (t < 1.0) {
    return `T + ${(t * 1000).toFixed(1)} ms`;
  }
  if (t < 60.0) {
    return `T + ${t.toFixed(2)} s`;
  }
  const mins = Math.floor(t / 60);
  const secs = t - mins * 60;
  return `T + ${String(mins).padStart(2, '0')}:${secs.toFixed(1).padStart(4, '0')}`;
}

export function formatMWTClock(t: number): string {
  // Detonation: 05:29:45.000 MWT (Mountain War Time)
  const totalSec = 5 * 3600 + 29 * 60 + 45.0 + t;
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  const whole = Math.floor(secs);
  const ms = Math.floor((secs - whole) * 1000);
  return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${String(ms).padStart(3, '0')} MWT`;
}

export function formatDistance(m: number): string {
  if (m >= 1000) return `${(m / 1000).toFixed(m >= 10000 ? 1 : 2)} km`;
  return `${Math.round(m)} m`;
}

function makeSite(id: string, name: string, shortLabel: string, x: number, z: number, heightOffsetM: number): SiteCoord {
  const distanceM = Math.hypot(x, z);
  return {
    id,
    name,
    shortLabel,
    x,
    z,
    distanceM,
    arrivalS: getShockArrivalTime(distanceM),
    peakPsi: distanceM < 15 ? 0 : getPeakOverpressurePsi(distanceM),
    heightOffsetM,
  };
}

export const SITES = {
  gz: makeSite('gz', 'Ground Zero · Shot Tower', 'GZ TOWER', 0, 0, 38),
  fastax: makeSite('fastax', 'W-100 Fastax Pit', 'FASTAX PIT', -68, 74, 5),
  jumbo: makeSite('jumbo', 'Jumbo Steel Vessel (214t)', 'JUMBO', -518, -518, 22),
  sheds: makeSite('sheds', 'Blast-Effect Test Sheds', 'TEST SHEDS', 848, 850, 12),
  ranch: makeSite('ranch', 'McDonald Ranch House', 'MCDONALD RANCH', 1420, 2888, 16),
  town: makeSite('town', 'Engle Junction Township', 'ENGLE JUNCTION', 1770, -1770, 15),
  weststop: makeSite('weststop', 'West Highway Truck Stop', 'WEST STOP', -4200, 0, 14),
  highway4k: makeSite('highway4k', 'US-85 / CO Highway (4 km)', 'HWY 4KM', -4000, 0, 12),
  northsiding: makeSite('northsiding', 'North Rail Siding', 'NORTH SIDING', 0, -4400, 14),
  s10000: makeSite('s10000', 'South-10000 Control Bunker', 'S-10000', 0, 9144, 22),
  w10000: makeSite('w10000', 'West-10000 Camera Bunker', 'W-10000', -9144, 0, 18),
  n10000: makeSite('n10000', 'North-10000 Shelter', 'N-10000', 0, -9144, 18),
  southstation: makeSite('southstation', 'South Range Radar Post', 'SOUTH RADAR', 0, 14500, 18),
  co_starkville: makeSite('co_starkville', 'Starkville, CO', 'STARKVILLE CO', -4180, -13360, 18),
  co_salida: makeSite('co_salida', 'Salida Creek, CO', 'SALIDA CO', -4190, 27680, 18),
  co_silverton: makeSite('co_silverton', 'Silverton Basin, CO', 'SILVERTON CO', -4210, -53835, 18),
  co_trinidad: makeSite('co_trinidad', 'Trinidad Flats, CO', 'TRINIDAD CO', -4220, -85900, 18),
  oscura: makeSite('oscura', 'Oscura Mountains', 'OSCURA MTNS', 13200, -1800, 1180),
} as const;

export const CITY_SITES = {
  plaza: makeSite('city_plaza', 'Grand Civic Plaza', 'CIVIC PLAZA', 0, 0, 38),
  downtown: makeSite('city_downtown', 'Downtown Financial Core', 'DOWNTOWN', 300, -300, 148),
  cityHall: makeSite('city_hall', 'City Hall & Capitol Mall', 'CITY HALL', -300, -300, 46),
  park: makeSite('city_park', 'Emerald Central Park', 'CENTRAL PARK', 420, 420, 18),
  midtown: makeSite('city_midtown', 'Midtown Commercial Blvd', 'MIDTOWN', 1080, -660, 36),
  stadium: makeSite('city_stadium', 'Metro Municipal Stadium', 'STADIUM', -840, 1080, 42),
  hospital: makeSite('city_hospital', 'Metro General Hospital', 'HOSPITAL', -780, -900, 32),
  university: makeSite('city_university', 'State University Quad', 'UNIVERSITY', -1020, -1140, 28),
  bridge: makeSite('city_bridge', 'Metro River Bridge', 'METRO BRIDGE', -1560, 0, 26),
  industrial: makeSite('city_industrial', 'East Rail & Power District', 'INDUSTRIAL', 1560, 1440, 52),
  airport: makeSite('city_airport', 'Metro Regional Airport', 'AIRPORT', 3180, -2400, 52),
  suburbsE: makeSite('city_suburbs_e', 'Eastview Estates Suburbs', 'EAST SUBURBS', 4680, 180, 18),
  suburbsW: makeSite('city_suburbs_w', 'Westpark Suburbs', 'WEST SUBURBS', -4620, 420, 18),
  suburbsN: makeSite('city_suburbs_n', 'North Oaks Suburbs', 'NORTH OAKS', 180, -4680, 18),
  suburbsS: makeSite('city_suburbs_s', 'Southgate Suburbs', 'SOUTHGATE', -180, 4680, 18),
} as const;

export type VantageId =
  | 'auto'
  | 'tower'
  | 'jumbo'
  | 'sheds'
  | 'town'
  | 'ranch'
  | 'valley_bridge'
  | 'city_plaza'
  | 'city_downtown'
  | 'city_park'
  | 'city_stadium'
  | 'city_midtown'
  | 'city_industrial'
  | 'city_bridge'
  | 'city_airport'
  | 'city_suburbs_e'
  | 'city_suburbs_w'
  | 'city_suburbs_n'
  | 'city_suburbs_s'
  | 'city_skyline'
  | 'city_chopper'
  | 's10000'
  | 'aerial'
  | 'highway4k'
  | 'co_starkville'
  | 'co_salida'
  | 'co_silverton'
  | 'co_trinidad';

export interface VantagePoint {
  id: VantageId;
  key: string;
  label: string;
  sublabel: string;
  fov: number;
  position: [number, number, number];
  target: [number, number, number];
  isAutoTrack?: boolean;
  siteId?: keyof typeof SITES;
  maps?: MapId[];
}

export const VANTAGE_POINTS: VantagePoint[] = [
  {
    id: 'auto',
    key: '1',
    label: 'Auto-Track',
    sublabel: 'Dynamic',
    fov: 42,
    position: [-92, 16, 108],
    target: [0, 18, 0],
    isAutoTrack: true,
  },
  {
    id: 'tower',
    key: '2',
    label: 'Shot Tower',
    sublabel: '135 m',
    fov: 44,
    position: [-72, 11, 114],
    target: [0, 16, 0],
    siteId: 'gz',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'city_plaza',
    key: '2',
    label: 'Civic Plaza',
    sublabel: '140 m',
    fov: 48,
    position: [-84, 12, 116],
    target: [0, 22, 0],
    maps: ['city'],
  },
  {
    id: 'jumbo',
    key: '3',
    label: 'Jumbo',
    sublabel: '732 m',
    fov: 38,
    position: [-548, 12, -552],
    target: [-390, 28, -390],
    siteId: 'jumbo',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'city_downtown',
    key: '3',
    label: 'Downtown',
    sublabel: '420 m',
    fov: 50,
    position: [365, 28, -420],
    target: [0, 42, 0],
    maps: ['city'],
  },
  {
    id: 'sheds',
    key: '4',
    label: 'Test Sheds',
    sublabel: '1.2 km',
    fov: 40,
    position: [884, 11, 892],
    target: [700, 32, 700],
    siteId: 'sheds',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'city_park',
    key: '4',
    label: 'Central Park',
    sublabel: '590 m',
    fov: 48,
    position: [520, 18, 520],
    target: [80, 48, 40],
    maps: ['city'],
  },
  {
    id: 'town',
    key: '5',
    label: 'Town Square',
    sublabel: '2.5 km',
    fov: 44,
    position: [1826, 12, -1827],
    target: [1756, 20, -1756],
    siteId: 'town',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'city_midtown',
    key: '5',
    label: 'Midtown Blvd',
    sublabel: '1.3 km',
    fov: 48,
    position: [1200, 22, -720],
    target: [120, 58, -80],
    maps: ['city'],
  },
  {
    id: 'city_stadium',
    key: 'G',
    label: 'Metro Stadium',
    sublabel: '1.4 km',
    fov: 48,
    position: [-748, 38, 985],
    target: [-200, 52, 240],
    maps: ['city'],
  },
  {
    id: 'ranch',
    key: '6',
    label: 'McDonald Ranch',
    sublabel: '3.2 km',
    fov: 38,
    position: [1458, 12, 2936],
    target: [1200, 68, 2400],
    siteId: 'ranch',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'valley_bridge',
    key: 'G',
    label: 'River Bridge',
    sublabel: '260 m',
    fov: 46,
    position: [-210, 11, 34],
    target: [-295, 16, 4],
    maps: ['river_valley'],
  },
  {
    id: 'city_bridge',
    key: '6',
    label: 'Metro Bridge',
    sublabel: '1.6 km',
    fov: 48,
    position: [-1635, 16, 44],
    target: [-350, 55, 0],
    maps: ['city'],
  },
  {
    id: 'city_industrial',
    key: 'I',
    label: 'Refinery',
    sublabel: '2.1 km',
    fov: 48,
    position: [1640, 38, 1520],
    target: [750, 65, 720],
    maps: ['city'],
  },
  {
    id: 'city_airport',
    key: 'T',
    label: 'Metro Airport',
    sublabel: '4.0 km',
    fov: 46,
    position: [3050, 46, -2420],
    target: [1400, 65, -1100],
    maps: ['city'],
  },
  {
    id: 'city_suburbs_e',
    key: 'E',
    label: 'East Suburbs',
    sublabel: '4.7 km',
    fov: 48,
    position: [4740, 18, 120],
    target: [1800, 75, 20],
    maps: ['city'],
  },
  {
    id: 'city_suburbs_w',
    key: 'W',
    label: 'West Suburbs',
    sublabel: '4.6 km',
    fov: 48,
    position: [-4680, 18, 480],
    target: [-1400, 75, 80],
    maps: ['city'],
  },
  {
    id: 'city_suburbs_n',
    key: 'N',
    label: 'North Oaks',
    sublabel: '4.7 km',
    fov: 48,
    position: [140, 18, -4760],
    target: [0, 80, -1400],
    maps: ['city'],
  },
  {
    id: 'city_suburbs_s',
    key: 'U',
    label: 'Southgate',
    sublabel: '4.7 km',
    fov: 48,
    position: [-140, 18, 4760],
    target: [0, 80, 1400],
    maps: ['city'],
  },
  {
    id: 'city_skyline',
    key: 'K',
    label: 'Skyline View',
    sublabel: '6.8 km',
    fov: 40,
    position: [-4850, 410, 4850],
    target: [0, 90, 0],
    maps: ['city'],
  },
  {
    id: 'city_chopper',
    key: 'H',
    label: 'News Chopper',
    sublabel: '3.2 km',
    fov: 44,
    position: [-2250, 410, 2250],
    target: [0, 95, 0],
    maps: ['city'],
  },
  {
    id: 'highway4k',
    key: '7',
    label: 'Hwy 4km',
    sublabel: '4.0 km',
    fov: 50,
    position: [-4024, 9.5, -135],
    target: [-3955, 16, 15],
    siteId: 'highway4k',
  },
  {
    id: 's10000',
    key: '8',
    label: 'South-10000',
    sublabel: '9.1 km',
    fov: 30,
    position: [28, 12, 9186],
    target: [0, 240, 8200],
    siteId: 's10000',
  },
  {
    id: 'aerial',
    key: '9',
    label: 'B-29 Aerial',
    sublabel: '5.6 km alt',
    fov: 46,
    position: [-9750, 5600, 9750],
    target: [0, 450, 0],
  },
  {
    id: 'co_starkville',
    key: 'S',
    label: 'Starkville',
    sublabel: '14 km CO',
    fov: 46,
    position: [-4255, 13, -13420],
    target: [-4110, 14, -13240],
    siteId: 'co_starkville',
  },
  {
    id: 'co_salida',
    key: 'A',
    label: 'Salida',
    sublabel: '28 km CO',
    fov: 46,
    position: [-4265, 13, 27745],
    target: [-4120, 14, 27555],
    siteId: 'co_salida',
  },
  {
    id: 'co_silverton',
    key: 'V',
    label: 'Silverton',
    sublabel: '54 km CO',
    fov: 46,
    position: [-4285, 13, -53895],
    target: [-4135, 14, -53710],
    siteId: 'co_silverton',
  },
  {
    id: 'co_trinidad',
    key: '0',
    label: 'Trinidad',
    sublabel: '86 km CO',
    fov: 46,
    position: [-4295, 13, -85960],
    target: [-4145, 14, -85775],
    siteId: 'co_trinidad',
  },
];

export function getVantagePointsForMap(mapId: MapId): VantagePoint[] {
  return VANTAGE_POINTS.filter((vp) => !vp.maps || vp.maps.includes(mapId));
}

export type RecCameraId =
  | 'fastax'
  | 'jumbo'
  | 'sheds'
  | 'town'
  | 'saloon_balcony_cam'
  | 'ranch_porch_cam'
  | 'avenue_canyon'
  | 'skydeck_cam'
  | 'stadium_cam'
  | 'refinery_cam'
  | 'airport_tower_cam'
  | 'bridge_cam'
  | 'highway4k'
  | 'suburb_e_cam'
  | 'suburb_w_cam'
  | 'suburb_s_cam'
  | 'skyline_n_cam'
  | 'news_chopper'
  | 's10000'
  | 'b29'
  | 'starkville_cam'
  | 'salida_cam';

export interface RecordingCameraMapOverride {
  label?: string;
  fpsLabel?: string;
  monochrome?: boolean;
  fov?: number;
  armorPsi?: number;
  pos?: [number, number, number];
  lookAt?: [number, number, number];
}

export interface RecordingCameraDef {
  id: RecCameraId;
  code: string;
  label: string;
  fpsLabel: string;
  resW: number;
  resH: number;
  monochrome: boolean;
  fov: number;
  armorPsi: number; // Overpressure threshold before camera feed is lost
  pos: [number, number, number]; // x, heightAboveGround (or absolute altitude if isAerial), z
  lookAt: [number, number, number];
  isAerial?: boolean;
  trackMode?: 'fixed' | 'fireball_rise' | 'aerial_orbit' | 'chopper_orbit';
  maps?: MapId[];
  overrides?: Partial<Record<MapId, RecordingCameraMapOverride>>;
}

export const RECORDING_CAMERAS: RecordingCameraDef[] = [
  {
    id: 'fastax',
    code: 'CAM-01',
    label: 'W-100 FASTAX',
    fpsLabel: '10,000 FPS · B&W',
    resW: 320,
    resH: 180,
    monochrome: true,
    fov: 38,
    armorPsi: 220, // Armored quartz slit bunker
    pos: [-52, 2.2, 62.4],
    lookAt: [0, 28, 0],
    trackMode: 'fixed',
    overrides: {
      city: {
        label: 'PLAZA FASTAX PIT',
        pos: [-54, 2.2, 64],
      },
    },
  },
  {
    id: 'jumbo',
    code: 'CAM-02',
    label: 'JUMBO BUNKER',
    fpsLabel: '24 FPS · B&W',
    resW: 320,
    resH: 180,
    monochrome: true,
    fov: 44,
    armorPsi: 140,
    pos: [SITES.jumbo.x + 16.3, 2.2, SITES.jumbo.z - 10.6],
    lookAt: [SITES.jumbo.x, 8.5, SITES.jumbo.z],
    trackMode: 'fixed',
    overrides: {
      city: {
        label: 'CIVIC PLAZA EAST',
        armorPsi: 110,
        pos: [108, 3.4, -108],
        lookAt: [0, 32, 0],
      },
    },
  },
  {
    id: 'sheds',
    code: 'CAM-03',
    label: 'SHEDS TOWER',
    fpsLabel: '48 FPS · TELE',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 42,
    armorPsi: 24,
    pos: [SITES.sheds.x + 20.5, 10.6, SITES.sheds.z - 14.5],
    lookAt: [0, 65, 0],
    trackMode: 'fireball_rise',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'avenue_canyon',
    code: 'CAM-03',
    label: 'GRAND AVE CANYON',
    fpsLabel: '60 FPS · STREET',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 52,
    armorPsi: 34,
    pos: [8, 4.2, -520],
    lookAt: [0, 68, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'skydeck_cam',
    code: 'CAM-04',
    label: 'COMMERCE SKYDECK',
    fpsLabel: '60 FPS · 148M ROOF',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 50,
    armorPsi: 32,
    pos: [420, 148.0, -300],
    lookAt: [0, 82, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'town',
    code: 'CAM-04',
    label: 'ENGLE MAIN ST',
    fpsLabel: '30 FPS · COLOR',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 46,
    armorPsi: 18,
    pos: [SITES.town.x + 16, 4.2, SITES.town.z - 12],
    lookAt: [0, 120, 0],
    trackMode: 'fireball_rise',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'saloon_balcony_cam',
    code: 'CAM-05',
    label: 'HOTEL BALCONY',
    fpsLabel: '30 FPS · STREET',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 50,
    armorPsi: 14,
    pos: [SITES.town.x + 6.5, 6.8, SITES.town.z - 25.0],
    lookAt: [SITES.town.x - 12, 5.5, SITES.town.z + 10],
    trackMode: 'fireball_rise',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'ranch_porch_cam',
    code: 'CAM-06',
    label: 'MCDONALD RANCH',
    fpsLabel: '30 FPS · ARCHIVE',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 44,
    armorPsi: 14,
    pos: [SITES.ranch.x + 24, 4.5, SITES.ranch.z + 18],
    lookAt: [0, 180, 0],
    trackMode: 'fireball_rise',
    maps: ['desert', 'river_valley'],
  },
  {
    id: 'stadium_cam',
    code: 'CAM-05',
    label: 'STADIUM PRESS BOX',
    fpsLabel: '60 FPS · BROADCAST',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 48,
    armorPsi: 26,
    pos: [-748, 36.0, 985],
    lookAt: [0, 95, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'bridge_cam',
    code: 'CAM-06',
    label: 'EAST OUTPOST',
    fpsLabel: '24 FPS · COLOR',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 48,
    armorPsi: 20,
    pos: [1588, 5.2, -305],
    lookAt: [0, 140, 0],
    trackMode: 'fireball_rise',
    overrides: {
      river_valley: {
        label: 'WEST RIVER BRIDGE',
        fpsLabel: '30 FPS · TRUSS',
        pos: [-222, 5.8, 12],
        lookAt: [0, 85, 0],
      },
      city: {
        label: 'METRO ARCH BRIDGE',
        fpsLabel: '30 FPS · CANAL',
        pos: [-1512, 8.2, 24],
        lookAt: [0, 115, 0],
      },
    },
  },
  {
    id: 'refinery_cam',
    code: 'CAM-07',
    label: 'REFINERY CATWALK',
    fpsLabel: '30 FPS · INDUSTRIAL',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 46,
    armorPsi: 22,
    pos: [1480, 26.0, 1420],
    lookAt: [0, 130, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'airport_tower_cam',
    code: 'CAM-08',
    label: 'AIRPORT ATC TOWER',
    fpsLabel: '60 FPS · RUNWAY',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 42,
    armorPsi: 24,
    pos: [3050, 50.0, -2420],
    lookAt: [0, 160, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'highway4k',
    code: 'CAM-09',
    label: 'HWY-85 4KM WIRE',
    fpsLabel: '24 FPS · ROAD',
    resW: 360,
    resH: 202,
    monochrome: false,
    fov: 54,
    armorPsi: 16,
    pos: [-4016, 4.0, -75],
    lookAt: [-3955, 22, -18],
    trackMode: 'fixed',
  },
  {
    id: 'suburb_e_cam',
    code: 'CAM-10',
    label: 'EASTVIEW SUBURBS',
    fpsLabel: '30 FPS · STREET',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 46,
    armorPsi: 16,
    pos: [4620, 6.5, 120],
    lookAt: [0, 180, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'suburb_w_cam',
    code: 'CAM-11',
    label: 'WESTPARK SUBURBS',
    fpsLabel: '30 FPS · BLOCK',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 46,
    armorPsi: 16,
    pos: [-4580, 6.5, 480],
    lookAt: [0, 180, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'suburb_s_cam',
    code: 'CAM-12',
    label: 'SOUTHGATE ESTATES',
    fpsLabel: '30 FPS · AVENUE',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 44,
    armorPsi: 16,
    pos: [-120, 8.5, 4620],
    lookAt: [0, 190, 0],
    trackMode: 'fireball_rise',
    maps: ['city'],
  },
  {
    id: 'skyline_n_cam',
    code: 'CAM-13',
    label: 'N-10000 BUNKER',
    fpsLabel: '48 FPS · TELE',
    resW: 480,
    resH: 270,
    monochrome: true,
    fov: 28,
    armorPsi: 85,
    pos: [18, 4.6, -9118],
    lookAt: [0, 380, 0],
    trackMode: 'fireball_rise',
    overrides: {
      city: {
        label: 'NORTH OAKS SKYLINE',
        fpsLabel: '60 FPS · PANORAMA',
        fov: 32,
        armorPsi: 22,
        monochrome: false,
        pos: [120, 26.0, -4780],
        lookAt: [0, 200, 0],
      },
    },
  },
  {
    id: 'news_chopper',
    code: 'CAM-14',
    label: 'NEWS CHOPPER 7',
    fpsLabel: '60 FPS · LIVE HELI',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 42,
    armorPsi: 14,
    pos: [-2250, 390, 2250],
    lookAt: [0, 160, 0],
    trackMode: 'chopper_orbit',
    maps: ['city'],
  },
  {
    id: 's10000',
    code: 'CAM-15',
    label: 'S-10000 OPTIC',
    fpsLabel: '64 FPS · MITCHELL',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 26,
    armorPsi: 95,
    pos: [SITES.s10000.x + 2.4, 2.2, SITES.s10000.z - 12.2],
    lookAt: [0, 420, 0],
    trackMode: 'fireball_rise',
  },
  {
    id: 'b29',
    code: 'CAM-16',
    label: 'B-29 BELLY CAM',
    fpsLabel: '24 FPS · AERIAL',
    resW: 360,
    resH: 202,
    monochrome: true,
    fov: 46,
    armorPsi: 35,
    pos: [-9750, 5600, 9750],
    lookAt: [0, 450, 0],
    isAerial: true,
    trackMode: 'aerial_orbit',
  },
  {
    id: 'starkville_cam',
    code: 'CAM-17',
    label: 'STARKVILLE 14KM',
    fpsLabel: '24 FPS · FRONT RANGE',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 34,
    armorPsi: 14,
    pos: [SITES.co_starkville.x + 24, 5.8, SITES.co_starkville.z + 42],
    lookAt: [0, 520, 0],
    trackMode: 'fireball_rise',
  },
  {
    id: 'salida_cam',
    code: 'CAM-18',
    label: 'SALIDA 28KM',
    fpsLabel: '24 FPS · WIDE HORIZON',
    resW: 480,
    resH: 270,
    monochrome: false,
    fov: 28,
    armorPsi: 14,
    pos: [SITES.co_salida.x + 26, 6.2, SITES.co_salida.z - 42],
    lookAt: [0, 620, 0],
    trackMode: 'fireball_rise',
  },
];

export function getRecordingCamerasForMap(mapId: MapId): RecordingCameraDef[] {
  return RECORDING_CAMERAS.filter((c) => !c.maps || c.maps.includes(mapId));
}

export function resolveRecordingCamera(
  def: RecordingCameraDef,
  mapId: MapId
): {
  label: string;
  fpsLabel: string;
  monochrome: boolean;
  fov: number;
  armorPsi: number;
  pos: [number, number, number];
  lookAt: [number, number, number];
} {
  const ov = def.overrides?.[mapId];
  return {
    label: ov?.label ?? def.label,
    fpsLabel: ov?.fpsLabel ?? def.fpsLabel,
    monochrome: ov?.monochrome ?? def.monochrome,
    fov: ov?.fov ?? def.fov,
    armorPsi: ov?.armorPsi ?? def.armorPsi,
    pos: ov?.pos ?? def.pos,
    lookAt: ov?.lookAt ?? def.lookAt,
  };
}
