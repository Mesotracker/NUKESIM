import * as THREE from 'three';
import {
  BlastState,
  MapId,
  SITES,
  YIELD_KT,
  clamp,
  getPeakOverpressurePsi,
  getShockArrivalTime,
  getThermalFluenceCalCm2,
  mulberry32,
  smoothstep,
} from './physics';
import {
  getContinuousTerrainHeight,
  getHighwayMask,
  getRiverMask,
  getRoadMask,
  getTerrainHeight,
  WATER_Y,
} from './terrain';

export type FireRegionId =
  | 'town'
  | 'sheds'
  | 'ranch'
  | 'weststop'
  | 'sawmill'
  | 'city_downtown'
  | 'city_midtown'
  | 'city_industrial'
  | 'city_stadium'
  | 'city_airport'
  | 'city_suburbs_e'
  | 'city_suburbs_w'
  | 'city_suburbs_n'
  | 'city_suburbs_s'
  | 'city_park'
  | 'co_starkville'
  | 'co_salida'
  | 'co_silverton'
  | 'co_trinidad'
  | 'forest_ne'
  | 'forest_sw'
  | 'forest_nw'
  | 'forest_se'
  | 'forest_mid';

export interface RegionBurnSummary {
  fireHeat: number; // 0..1 live flame radiance
  firestormHeat: number; // 0..1 mass-fire conflagration state
  burnChar: number; // 0..1 cumulative soot/char darkening
  smolderGlow: number; // 0..1 long-burning red coal bed
}

export interface FireTelemetry {
  activeFireCount: number;
  firestormCount: number;
  firestormNames: string[];
  forestBurnIntensity: number;
  wildfireReachM: number;
}

export interface ForestFireState {
  directIgniteRadiusM: number;
  wildfireRadiusM: number;
  burnIntensity: number;
  firestormIntensity: number;
  smolderIntensity: number;
  thermalTimeScale: number;
}

interface FireZone {
  id: number;
  region: FireRegionId;
  kind: 'village' | 'fuel' | 'forest';
  x: number;
  y: number;
  z: number;
  radius: number;
  heightScale: number;
  fuelDurationS: number; // Total burn duration (300..780s for long burning fires)
  thermalThreshCal: number; // Radiant fluence (cal/cm²) required for direct flash ignition
  blastIgnitePsi: number; // Overpressure (psi) that triggers secondary fires (ruined timber/fuel/wires)
  spreadDelayS: number; // Extra delay for fire spread / smolder-to-flame eruption
  canSpreadFromNeighbor: boolean;
  distM: number;
  // Computed per-yield & per-frame state:
  arrivalS: number;
  peakPsi: number;
  thermalQ: number;
  ignited: boolean;
  igniteTime: number;
  wasThermalIgnited: boolean;
  flameIntensity: number; // 0..1.5 live flame output
  smokeIntensity: number; // 0..1.4 buoyant smoke plume output
  smolderIntensity: number; // 0..1 glowing charcoal bed
  burnProgress: number; // 0..1 fuel consumed
  localStormFactor: number; // 0..1 inward firestorm pull
  stormDx: number; // unit-ish vector toward storm core
  stormDz: number;
}

interface FirestormRegion {
  id: FireRegionId;
  label: string;
  x: number;
  y: number;
  z: number;
  stormRadius: number;
  plumeHeightM: number;
  isForest: boolean;
  zoneIndices: number[];
  // Live state:
  fireHeat: number;
  firestormHeat: number;
  burnChar: number;
  smolderGlow: number;
  smokePlumeLevel: number;
}

export interface FireSystem {
  group: THREE.Group;
  setYield: (yieldKt: number) => void;
  update: (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color
  ) => void;
  getRegionBurnState: (region: FireRegionId) => RegionBurnSummary;
  getForestFireState: () => ForestFireState;
  getTelemetry: () => FireTelemetry;
  dispose: () => void;
}

const FLAME_VERT = /* glsl */ `
  attribute vec4 aSeed; // x, y, z, w
  attribute vec3 aInstPos; // world x, y, z
  attribute vec4 aInstParams; // x: radius, y: flameScale, z: stormPull, w: phase/smolder
  attribute vec2 aInstStorm; // x: stormDx, y: stormDz (pointing toward firestorm center)
  attribute vec2 aInstHeat; // x: flameIntensity, y: smolderIntensity

  uniform float uWallTime;
  uniform float uBlastPushX;
  uniform float uBlastPushZ;
  varying vec3 vColor;
  varying vec3 vEmissive;
  varying float vDist;
  varying float vLife;

  void main() {
    float flame = aInstHeat.x;
    float smolder = aInstHeat.y;
    if (flame <= 0.015 && smolder <= 0.02) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float r = aInstParams.x;
    float hMax = aInstParams.y;
    float stormPull = aInstParams.z;
    float fireSeed = aInstParams.w;

    float az = aSeed.x * 6.2831853 + uWallTime * (0.4 + 0.5 * aSeed.w) * (0.4 + stormPull * 1.6);
    float rad = r * sqrt(clamp(aSeed.z, 0.04, 1.0));
    float cycle = fract(aSeed.y + uWallTime * (0.72 + 0.65 * aSeed.w + flame * 0.45) + fireSeed);

    // Rising voxel flame tongue envelope
    float env = smoothstep(0.0, 0.14, cycle) * (1.0 - smoothstep(0.45, 1.0, cycle));
    float flameH = hMax * (0.30 + 0.85 * flame) * cycle * (0.65 + 0.55 * aSeed.w);

    // Inward firestorm lean + turbulent flame whip
    float swirlAngle = stormPull * 0.72 * cycle;
    vec2 stormDir = aInstStorm;
    vec2 tangDir = vec2(-stormDir.y, stormDir.x);
    float lean = stormPull * (0.32 + 0.45 * cycle) * min(hMax * 0.45, 14.0);
    vec2 fireInflow = (stormDir * cos(swirlAngle) + tangDir * sin(swirlAngle)) * lean;
    float flickerX = sin(uWallTime * 7.5 + aSeed.x * 23.0 + cycle * 6.0) * (0.55 + flame * 0.75);
    float flickerZ = cos(uWallTime * 6.8 + aSeed.z * 19.0 + cycle * 5.0) * (0.55 + flame * 0.75);

    // Only show tall rising tongues when flames are active; keep tight red bed when smoldering
    float isBed = step(0.82, aSeed.w);
    float yPos = mix(flameH, 0.45 + aSeed.y * 0.9, isBed * (1.0 - flame * 0.65));
    float size = mix(
      clamp(r * 0.14, 0.85, 4.6) * env * clamp(flame * 1.15, 0.0, 1.4),
      clamp(r * 0.12, 0.9, 3.8) * clamp(max(flame * 0.8, smolder), 0.0, 1.1),
      isBed
    );

    if (size <= 0.04) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec3 center = aInstPos + vec3(
      cos(az) * rad * (1.0 - cycle * 0.28 * (0.2 + stormPull * 0.6)) + fireInflow.x + flickerX,
      yPos,
      sin(az) * rad * (1.0 - cycle * 0.28 * (0.2 + stormPull * 0.6)) + fireInflow.y + flickerZ
    );

    float dCam = length(cameraPosition - center);
    if (dCam > 92000.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    // Slight distance boost so distant village/forest conflagrations remain clearly visible at 14-86 km
    float distScale = 1.0 + smoothstep(1400.0, 28000.0, dCam) * 2.2;
    vec3 wp = center + position * size * distScale;

    float heat = clamp((1.0 - cycle * 0.82) * (0.42 + flame * 0.78) + aSeed.w * 0.18, 0.05, 1.25);
    heat = mix(heat, 0.18 + 0.18 * sin(uWallTime * 3.5 + aSeed.x * 15.0), isBed * (1.0 - clamp(flame, 0.0, 1.0)));

    vec3 cCoal = vec3(0.45, 0.06, 0.01);
    vec3 cRed = vec3(1.0, 0.24, 0.03);
    vec3 cOrange = vec3(1.0, 0.56, 0.10);
    vec3 cYellow = vec3(1.0, 0.88, 0.42);
    vec3 cCore = vec3(1.25, 1.12, 0.78);

    vec3 fireCol = mix(cCoal, cRed, smoothstep(0.05, 0.34, heat));
    fireCol = mix(fireCol, cOrange, smoothstep(0.30, 0.62, heat));
    fireCol = mix(fireCol, cYellow, smoothstep(0.58, 0.90, heat));
    fireCol = mix(fireCol, cCore, smoothstep(0.88, 1.20, heat));

    vColor = fireCol * 0.35;
    vEmissive = fireCol * mix(1.35, 2.85, clamp(flame * 0.8 + stormPull * 0.4, 0.0, 1.0));
    vLife = clamp(max(flame, smolder), 0.0, 1.0);

    vec4 mv = viewMatrix * vec4(wp, 1.0);
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const FLAME_FRAG = /* glsl */ `
  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;
  varying vec3 vColor;
  varying vec3 vEmissive;
  varying float vDist;
  varying float vLife;

  void main() {
    vec3 col = vColor + vEmissive;
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 92000.0, 1.45)), 0.0, 0.62);
    vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, 0.5);
    col = mix(col, fogCol, fogAmt * (1.0 - min(0.82, vLife * 0.65)));
    gl_FragColor = vec4(col, 1.0);
  }
`;

const SMOKE_VERT = /* glsl */ `
  attribute vec4 aSeed;
  attribute vec4 aColumnOrigin; // x, y, z, radius
  attribute vec4 aColumnState; // x: smokeLevel (0..1.4), y: stormLevel (0..1), z: plumeHeightM, w: underHeat

  uniform float uWallTime;
  uniform float uDawnProgress;
  varying vec3 vColor;
  varying vec3 vEmissive;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  void main() {
    float level = aColumnState.x;
    if (level <= 0.015) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float storm = aColumnState.y;
    float maxH = aColumnState.z;
    float underHeat = aColumnState.w;
    float rBase = aColumnOrigin.w;

    float phase = fract(aSeed.y + uWallTime * (0.045 + 0.055 * aSeed.w + storm * 0.045));
    float loopFade = smoothstep(0.0, 0.08, phase) * (1.0 - smoothstep(0.78, 1.0, phase));
    float az = aSeed.x * 6.2831853 + phase * (1.2 + storm * 2.8) * (aSeed.z > 0.5 ? 1.0 : -1.0);

    // Pyrocumulus mushrooming & convective updraft neck + anvil drift
    float h = phase * maxH * (0.38 + 0.72 * level);
    float pinch = mix(1.0 + phase * 1.45, mix(0.68, 2.25, pow(phase, 1.35)), storm);
    float rad = rBase * (0.32 + 0.68 * sqrt(aSeed.z)) * pinch;
    float driftX = pow(phase, 1.25) * maxH * 0.34;
    float driftZ = sin(phase * 4.5 + aSeed.x * 6.0) * rBase * 0.25;

    vec3 center = vec3(
      aColumnOrigin.x + cos(az) * rad + driftX,
      aColumnOrigin.y + h + 2.5,
      aColumnOrigin.z + sin(az) * rad + driftZ
    );

    float dCam = length(cameraPosition - center);
    if (dCam > 115000.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float cubeSize = clamp(rBase * mix(0.18, 0.42, phase) * (0.55 + 0.65 * aSeed.w), 2.4, 92.0) * loopFade * clamp(level, 0.25, 1.2);
    if (cubeSize <= 0.15) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec3 wp = center + position * cubeSize;
    vWorldPos = wp;
    vNormal = normal;

    // Dense soot at base transitioning into slate-gray convective pyrocumulus smoke
    vec3 sootDark = vec3(0.10, 0.095, 0.092);
    vec3 ashMid = vec3(0.24, 0.23, 0.22);
    vec3 pyroTop = mix(vec3(0.36, 0.35, 0.35), vec3(0.56, 0.52, 0.50), uDawnProgress);
    vec3 smokeCol = mix(sootDark, ashMid, smoothstep(0.08, 0.48, phase));
    smokeCol = mix(smokeCol, pyroTop, smoothstep(0.45, 0.92, phase));
    vColor = smokeCol * (0.72 + 0.45 * aSeed.z);

    // Warm orange firelight illuminating the underside of the rising smoke column
    float bellyGlow = (1.0 - smoothstep(0.0, 0.36, phase)) * underHeat * (0.45 + 0.55 * (1.0 - aSeed.z));
    vEmissive = vec3(1.0, 0.36, 0.06) * bellyGlow * 1.45;

    vec4 mv = viewMatrix * vec4(wp, 1.0);
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const SMOKE_FRAG = /* glsl */ `
  uniform float uDawnProgress;
  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;
  uniform vec3 uFogZenith;

  varying vec3 vColor;
  varying vec3 vEmissive;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  void main() {
    vec3 N = normalize(vNormal);
    vec3 skyAmb = mix(vec3(0.18, 0.24, 0.38), vec3(0.28, 0.36, 0.50), uDawnProgress);
    vec3 light = mix(vec3(0.12, 0.10, 0.09), skyAmb, N.y * 0.5 + 0.5) * 1.2;
    vec3 dawnDir = normalize(vec3(0.92, 0.32, -0.24));
    float alt = smoothstep(200.0, 2400.0, vWorldPos.y);
    light += vec3(1.0, 0.68, 0.44) * max(0.0, dot(N, dawnDir)) * mix(0.32, 0.92, alt * (0.4 + 0.6 * uDawnProgress));

    vec3 col = vColor * light + vEmissive;
    vec3 toCam = vWorldPos - cameraPosition;
    float camLen = length(toCam);
    vec3 viewDir = camLen > 0.001 ? toCam / camLen : vec3(0.0, 0.0, -1.0);
    float east = smoothstep(-0.35, 0.85, viewDir.x);
    float elev = smoothstep(0.0, 0.42, max(0.0, viewDir.y));
    vec3 fogCol = mix(mix(uFogHorizonWest, uFogHorizonEast, east), uFogZenith, elev);
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 88000.0, 1.45)), 0.0, 0.78);
    gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
  }
`;

const BRAND_VERT = /* glsl */ `
  attribute vec4 aSeed;
  attribute vec4 aBrandOrigin; // x, y, z, radius
  attribute vec4 aBrandState; // x: activeHeat, y: stormLevel, z: riseH, w: unused

  uniform float uWallTime;
  uniform float uPixelRatio;
  varying float vAlpha;
  varying float vHeat;

  void main() {
    float heat = aBrandState.x;
    if (heat <= 0.02) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    float storm = aBrandState.y;
    float maxH = aBrandState.z;
    float rBase = aBrandOrigin.w;

    float phase = fract(aSeed.y + uWallTime * (0.14 + 0.16 * aSeed.w + storm * 0.14));
    float az = aSeed.x * 6.2831853 + phase * (3.2 + storm * 7.5) * (aSeed.z > 0.5 ? 1.0 : -1.0);

    // Firestorm draws surface firebrands INWARD at low phase before spiralling high aloft!
    float radialCurve = mix(1.0 + phase * 0.5, mix(1.45, 0.36 + phase * 0.55, smoothstep(0.0, 0.55, phase)), storm);
    float rad = rBase * (0.25 + 0.85 * aSeed.z) * radialCurve;
    float driftX = pow(phase, 1.3) * maxH * 0.28;

    vec3 wp = vec3(
      aBrandOrigin.x + cos(az) * rad + driftX,
      aBrandOrigin.y + phase * maxH * (0.35 + 0.75 * heat) + 1.5,
      aBrandOrigin.z + sin(az) * rad
    );

    float dCam = length(cameraPosition - wp);
    if (dCam > 90000.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      return;
    }

    vAlpha = smoothstep(0.0, 0.12, phase) * (1.0 - smoothstep(0.68, 1.0, phase)) * clamp(heat * 0.95 + storm * 0.35, 0.0, 1.0);
    vHeat = clamp(1.0 - phase * 0.65 + aSeed.w * 0.25, 0.15, 1.2);

    vec4 mv = viewMatrix * vec4(wp, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp((1050.0 / max(15.0, -mv.z)) * (0.65 + 0.95 * aSeed.w) * uPixelRatio, 1.5, 6.8);
  }
`;

const BRAND_FRAG = /* glsl */ `
  varying float vAlpha;
  varying float vHeat;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c);
    if (d > 0.5 || vAlpha <= 0.01) discard;
    float g = exp(-d * d * 11.0) * vAlpha;
    vec3 col = mix(vec3(1.0, 0.30, 0.04), vec3(1.0, 0.88, 0.48), clamp(vHeat - 0.35, 0.0, 1.0));
    gl_FragColor = vec4(col * g * 1.55, g);
  }
`;

export function createFireSystem(
  mapId: MapId = 'desert',
  initialYieldKt = YIELD_KT
): FireSystem {
  const isValley = mapId === 'river_valley';
  const isCity = mapId === 'city';
  const group = new THREE.Group();
  group.name = 'FireAndFirestormSystem';

  let activeYieldKt = initialYieldKt;
  const rand = mulberry32(isCity ? 99451945 : isValley ? 88451945 : 77451945);
  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [];

  const zones: FireZone[] = [];
  const pushZone = (
    region: FireRegionId,
    kind: FireZone['kind'],
    x: number,
    z: number,
    radius: number,
    heightScale: number,
    fuelDurationS: number,
    thermalThreshCal: number,
    blastIgnitePsi: number,
    spreadDelayS: number,
    canSpreadFromNeighbor: boolean
  ) => {
    const y = getTerrainHeight(x, z, mapId);
    const distM = Math.hypot(x, z);
    zones.push({
      id: zones.length,
      region,
      kind,
      x,
      y,
      z,
      radius,
      heightScale,
      fuelDurationS,
      thermalThreshCal,
      blastIgnitePsi,
      spreadDelayS,
      canSpreadFromNeighbor,
      distM,
      arrivalS: getShockArrivalTime(distM, activeYieldKt),
      peakPsi: getPeakOverpressurePsi(distM, activeYieldKt),
      thermalQ: getThermalFluenceCalCm2(distM, activeYieldKt),
      ignited: false,
      igniteTime: 99999,
      wasThermalIgnited: false,
      flameIntensity: 0,
      smokeIntensity: 0,
      smolderIntensity: 0,
      burnProgress: 0,
      localStormFactor: 0,
      stormDx: 0,
      stormDz: 0,
    });
  };

  if (!isCity) {
    // =========================================================================
    // 1. ENGLE JUNCTION VILLAGE FIRE ZONES (local +X aimed at Ground Zero)
    // =========================================================================
    const townRot = -Math.PI * 0.75;
    const cosT = Math.cos(townRot);
    const sinT = Math.sin(townRot);
    const addEngleBuilding = (
      lx: number,
      lz: number,
      radius: number,
      hScale: number,
      fuelS: number,
      cal: number,
      psi: number,
      kind: 'village' | 'fuel' = 'village'
    ) => {
      const wx = SITES.town.x + lx * cosT + lz * sinT;
      const wz = SITES.town.z - lx * sinT + lz * cosT;
      pushZone('town', kind, wx, wz, radius, hScale, fuelS, cal, psi, 24 + rand() * 35, true);
    };
    addEngleBuilding(-48, 19, 8.5, 9.5, 520, 6.2, 2.2); // General store
    addEngleBuilding(-22, 20, 8.0, 12.5, 620, 7.0, 2.6); // Hotel & Saloon
    addEngleBuilding(2, 19, 7.0, 8.5, 500, 8.5, 3.2); // Bank
    addEngleBuilding(26, 18.5, 6.8, 7.5, 480, 6.5, 2.4); // Diner
    addEngleBuilding(50, 14, 7.2, 11.0, 680, 5.2, 1.4, 'fuel'); // Gas Station fuel pumps!
    addEngleBuilding(-46, -20, 8.0, 8.8, 520, 6.4, 2.3); // Schoolhouse
    addEngleBuilding(-22, -19, 6.2, 7.5, 430, 5.6, 2.0); // Bungalow 1
    addEngleBuilding(-2, -19.5, 6.0, 7.5, 430, 5.6, 2.0); // Bungalow 2
    addEngleBuilding(32, -22, 8.8, 11.5, 580, 5.8, 2.1); // Methodist Church
    addEngleBuilding(58, -22, 7.5, 10.5, 640, 6.0, 2.4); // Grain Elevator
    addEngleBuilding(-20, 38, 8.2, 10.0, 560, 7.2, 2.8); // Town Hall
    addEngleBuilding(22, 38, 7.5, 8.5, 540, 5.8, 2.1); // Hardware & Feed Store
    addEngleBuilding(44, 38, 7.0, 8.5, 520, 6.8, 2.6); // Brick Pharmacy
    addEngleBuilding(68, 34, 7.8, 11.0, 560, 6.0, 2.2); // Boarding House
    addEngleBuilding(74, 38, 8.2, 11.5, 680, 4.8, 1.8, 'fuel'); // Livery Hay Barn
    addEngleBuilding(-46, 38, 6.0, 7.5, 420, 5.5, 2.0); // Cottage NW
    addEngleBuilding(16, -22, 6.5, 8.5, 520, 5.2, 1.9); // Blacksmith Forge
    addEngleBuilding(-42, -38, 8.5, 12.0, 740, 4.5, 1.6, 'fuel'); // Lumberyard Timber Piles!
    addEngleBuilding(58, -54.5, 7.5, 11.5, 720, 5.8, 1.7, 'fuel'); // Rail Tank & Boxcars

    // =========================================================================
    // 2. TEST SHEDS, MCDONALD RANCH, WEST STOP & SAWMILL
    // =========================================================================
    pushZone('sheds', 'village', SITES.sheds.x - 10, SITES.sheds.z - 8, 7.5, 9.5, 480, 6.0, 2.0, 12, true);
    pushZone('sheds', 'fuel', SITES.sheds.x + 12, SITES.sheds.z + 10, 6.8, 11.0, 640, 4.5, 1.4, 8, true); // Lumber stack & truck
    pushZone('sheds', 'village', SITES.sheds.x - 18, SITES.sheds.z + 14, 7.8, 10.5, 520, 6.4, 2.2, 14, true);

    pushZone('ranch', 'village', SITES.ranch.x, SITES.ranch.z, 8.5, 9.2, 540, 5.8, 2.1, 20, true);
    pushZone('ranch', 'fuel', SITES.ranch.x + 22, SITES.ranch.z - 16, 7.5, 10.5, 620, 4.8, 1.8, 28, true); // Barn & hay corral
    pushZone('ranch', 'forest', SITES.ranch.x - 28, SITES.ranch.z + 24, 14.0, 8.5, 360, 4.2, 3.2, 36, true);

    pushZone('weststop', 'fuel', SITES.weststop.x, SITES.weststop.z, 8.5, 10.5, 660, 5.0, 1.5, 18, true);
    pushZone('weststop', 'village', SITES.weststop.x - 24, SITES.weststop.z + 14, 7.2, 8.2, 480, 6.0, 2.2, 28, true);

    if (isValley) {
      pushZone('sawmill', 'fuel', -325, 155, 9.5, 11.5, 680, 4.4, 1.8, 10, true);
      pushZone('sawmill', 'forest', -345, 178, 14.0, 10.0, 420, 4.0, 3.0, 16, true);
    }
  } else {
    // =========================================================================
    // 1B. METROPOLIS CITY CORES, INDUSTRIAL DISTRICT & SUBURBS
    // =========================================================================
    // Downtown landmarks & high-rise blocks
    const downtownBlocks: Array<[number, number, number, number, 'village' | 'fuel']> = [
      [300, -300, 18, 28, 'village'],
      [420, -300, 16, 26, 'village'],
      [180, -300, 16, 22, 'village'],
      [300, -180, 16, 24, 'village'],
      [180, -180, 14, 20, 'village'],
      [-180, -180, 15, 22, 'village'],
      [-300, -300, 20, 18, 'village'], // City Hall
      [60, -420, 22, 16, 'fuel'], // Grand Rail Terminal
      [-300, 180, 16, 22, 'village'],
      [-180, 300, 16, 20, 'village'],
      [180, 300, 14, 18, 'village'],
      [540, -180, 16, 20, 'village'],
      [660, -300, 15, 18, 'village'],
      [-540, 180, 15, 18, 'village'],
      [60, 540, 15, 16, 'village'],
    ];
    for (const [bx, bz, rad, hs, kind] of downtownBlocks) {
      pushZone('city_downtown', kind, bx, bz, rad, hs, 720, 5.8, 2.0, 14 + rand() * 24, true);
    }

    // Central Park & outer neighborhood park woodland fires
    const parkSpots: Array<[number, number, number]> = [
      [310, 320, 34],
      [520, 320, 34],
      [320, 520, 34],
      [520, 520, 34],
      [1860, 1860, 38],
      [-1860, 1860, 38],
      [1860, -1860, 38],
      [-1860, -1860, 38],
      [3180, 1860, 42],
      [-3180, 1860, 42],
      [1860, -3180, 42],
      [-1860, -3180, 42],
      [3660, -1260, 42],
    ];
    for (const [px, pz, pr] of parkSpots) {
      pushZone('city_park', 'forest', px, pz, pr, 15, 420, 3.9, 2.8, 12 + rand() * 22, true);
    }

    // Midtown commercial avenues, Hospital & State University
    const midtownSpots: Array<[number, number, number, 'village' | 'fuel']> = [
      [1080, -660, 16, 'village'],
      [1080, -420, 15, 'village'],
      [1080, -180, 15, 'village'],
      [960, 180, 14, 'village'],
      [960, 660, 14, 'village'],
      [1200, -1140, 15, 'village'],
      [-900, -540, 15, 'village'],
      [-1020, 300, 15, 'village'],
      [-780, -900, 18, 'village'], // Metro General Hospital
      [-1020, -1140, 19, 'village'], // State University Quad
      [300, -1140, 15, 'village'],
      [-180, 1020, 15, 'village'],
      [660, 1020, 14, 'village'],
      [1620, -660, 16, 'village'],
      [-1620, 660, 16, 'village'],
      [-1740, -780, 15, 'village'],
      [660, -1740, 15, 'village'],
      [-420, 1860, 15, 'village'],
    ];
    for (const [mx, mz, mr, mk] of midtownSpots) {
      pushZone('city_midtown', mk, mx, mz, mr, 16, 620, 5.5, 1.9, 18 + rand() * 26, true);
    }

    // Metro Municipal Stadium (-840, 1080)
    const stadiumSpots: Array<[number, number, number, number, 'village' | 'fuel']> = [
      [-840, 1080, 22, 18, 'village'],
      [-756, 996, 16, 20, 'village'], // Press box & floodlight tower
      [-910, 1140, 16, 16, 'fuel'], // Concessions & generator plant
    ];
    for (const [sx, sz, sr, sh, sk] of stadiumSpots) {
      pushZone('city_stadium', sk, sx, sz, sr, sh, 640, 5.1, 1.75, 14 + rand() * 22, true);
    }

    // Metro Regional Airport (3090, -2400)
    const airportSpots: Array<[number, number, number, number, 'village' | 'fuel']> = [
      [3090, -2400, 22, 18, 'village'], // Main Terminal Concourse
      [3020, -2600, 20, 20, 'fuel'], // Maintenance Hangars & Avgas
      [3185, -2460, 18, 22, 'fuel'], // Parked Jetliners & Fuel Farm
      [3050, -2420, 15, 22, 'village'], // ATC Control Tower
      [3020, -2190, 18, 18, 'fuel'], // South Hangar & Fuel Tanks
    ];
    for (const [ax, az, ar, ah, ak] of airportSpots) {
      pushZone('city_airport', ak, ax, az, ar, ah, 760, 4.3, 1.45, 14 + rand() * 24, true);
    }

    // East Rail & Power Industrial / Refinery District (expanded)
    const industrialSpots: Array<[number, number, number, number, 'village' | 'fuel']> = [
      [1380, 1380, 22, 24, 'fuel'], // Power plant turbine hall & stacks
      [1440, 1180, 18, 20, 'fuel'], // Crude oil storage tanks
      [1180, 1440, 18, 18, 'fuel'], // Chemical & refinery tanks
      [1560, 1320, 18, 17, 'village'], // Foundry & warehouse
      [1320, 1560, 16, 16, 'village'], // Freight depot
      [1680, 1080, 16, 18, 'fuel'], // Rail tanker siding
      [1620, 1500, 20, 22, 'fuel'], // Hyperboloid cooling towers & transformer yard
      [1860, 1680, 18, 18, 'fuel'], // Outer tank farm
    ];
    for (const [ix, iz, ir, ih, ik] of industrialSpots) {
      pushZone('city_industrial', ik, ix, iz, ir, ih, 780, 4.4, 1.35, 12 + rand() * 20, true);
    }

    // Four Enlarged Suburban Quadrants (2,100 m .. 6,750 m across E/W/N/S)
    const suburbSpecs: Array<{
      region: FireRegionId;
      points: Array<[number, number, 'village' | 'fuel' | 'forest']>;
    }> = [
      {
        region: 'city_suburbs_e',
        points: [
          [2460, 180, 'village'], [2580, -60, 'village'], [2820, 540, 'village'], [3180, -180, 'village'],
          [3420, 420, 'village'], [3660, -660, 'village'], [4140, 180, 'village'], [4680, 300, 'village'],
          [4980, -420, 'village'], [5340, 900, 'fuel'], [5760, -180, 'forest'], [6180, 540, 'village'],
          [6480, -1020, 'village'], [3900, 1500, 'village'], [4740, -1380, 'fuel'], [5580, 2100, 'village'],
        ],
      },
      {
        region: 'city_suburbs_w',
        points: [
          [-2340, 180, 'village'], [-2580, 300, 'village'], [-2700, -180, 'village'], [-3060, 300, 'village'],
          [-3300, -540, 'village'], [-3540, 660, 'village'], [-4260, 180, 'village'], [-4620, 420, 'village'],
          [-4980, -300, 'village'], [-5340, 900, 'fuel'], [-5760, 180, 'forest'], [-6180, -660, 'village'],
          [-6480, 1140, 'village'], [-4380, -1260, 'village'], [-5100, 1740, 'fuel'], [-5820, -2100, 'village'],
        ],
      },
      {
        region: 'city_suburbs_n',
        points: [
          [180, -2460, 'village'], [-300, -2580, 'village'], [660, -2820, 'village'], [-420, -3180, 'village'],
          [420, -3420, 'village'], [-780, -3660, 'village'], [180, -4260, 'village'], [180, -4680, 'village'],
          [-540, -5040, 'village'], [900, -5340, 'fuel'], [-180, -5760, 'forest'], [660, -6180, 'village'],
          [-1020, -6480, 'village'], [1380, -4140, 'village'], [-1620, -4980, 'fuel'], [2100, -5580, 'village'],
        ],
      },
      {
        region: 'city_suburbs_s',
        points: [
          [-180, 2460, 'village'], [300, 2580, 'village'], [-660, 2820, 'village'], [420, 3180, 'village'],
          [-420, 3420, 'village'], [780, 3660, 'village'], [-180, 4260, 'village'], [-180, 4620, 'village'],
          [540, 5040, 'village'], [-900, 5340, 'fuel'], [180, 5760, 'forest'], [-660, 6180, 'village'],
          [1020, 6480, 'village'], [-1380, 4140, 'village'], [1620, 4980, 'fuel'], [-2100, 5580, 'village'],
        ],
      },
    ];
    for (const sub of suburbSpecs) {
      for (const [sx, sz, sk] of sub.points) {
        pushZone(
          sub.region,
          sk,
          sx + (rand() - 0.5) * 40,
          sz + (rand() - 0.5) * 40,
          sk === 'forest' ? 28 : 14,
          sk === 'fuel' ? 14 : 11,
          sk === 'forest' ? 380 : 540,
          sk === 'forest' ? 4.2 : 5.4,
          sk === 'fuel' ? 1.5 : 1.9,
          20 + rand() * 32,
          true
        );
      }
    }
  }

  // =========================================================================
  // 3. FOUR COLORADO TOWNS (14 km – 86 km)
  // =========================================================================
  const coSites: Array<{ region: FireRegionId; site: typeof SITES.co_starkville }> = [
    { region: 'co_starkville', site: SITES.co_starkville },
    { region: 'co_salida', site: SITES.co_salida },
    { region: 'co_silverton', site: SITES.co_silverton },
    { region: 'co_trinidad', site: SITES.co_trinidad },
  ];
  for (const { region, site } of coSites) {
    const buildings: Array<[number, number, number, number, number, number, 'village' | 'fuel']> = [
      [-42, 18, 9.0, 10.0, 560, 6.8, 'village'],
      [-12, 19, 9.0, 12.5, 640, 7.2, 'village'],
      [22, 20, 9.5, 11.0, 580, 7.5, 'village'],
      [56, 12, 7.5, 11.5, 700, 5.2, 'fuel'], // Service station & fuel
      [-40, -20, 8.5, 9.5, 540, 6.8, 'village'],
      [-14, -19, 6.8, 8.0, 460, 5.6, 'village'],
      [8, -19.5, 6.8, 8.0, 460, 5.6, 'village'],
      [30, -19.5, 7.0, 8.5, 480, 5.6, 'village'],
      [56, -24, 8.0, 11.5, 680, 5.8, 'fuel'], // Mine tipple & ore mill
      [-40, 39, 7.0, 8.5, 480, 6.2, 'village'],
      [-10, 40, 7.5, 8.5, 480, 6.4, 'village'],
      [52, 40, 7.5, 9.5, 540, 7.0, 'village'],
      [32, -41, 8.5, 11.0, 680, 4.8, 'fuel'], // Livery Barn & Feed Mill
      [-22, -63.5, 8.0, 10.5, 660, 5.5, 'fuel'], // Rail depot & boxcars
    ];
    for (const [bx, bz, rad, hs, dur, cal, kind] of buildings) {
      pushZone(region, kind, site.x + bx, site.z + bz, rad, hs, dur, cal, kind === 'fuel' ? 1.5 : 2.3, 22 + rand() * 35, true);
    }
  }

  // =========================================================================
  // 4. FOREST & WOODLAND WILDFIRE ZONES (DENSLY POPULATED IN VALLEY + CO GROVES)
  // =========================================================================
  const clearings: Array<[number, number, number]> = [
    [0, 0, 115],
    [SITES.jumbo.x, SITES.jumbo.z, 55],
    [SITES.sheds.x, SITES.sheds.z, 62],
    [SITES.ranch.x, SITES.ranch.z, 66],
    [SITES.town.x, SITES.town.z, 138],
    [SITES.weststop.x, SITES.weststop.z, 68],
    [SITES.s10000.x, SITES.s10000.z, 84],
    [SITES.co_starkville.x, SITES.co_starkville.z, 145],
    [SITES.co_salida.x, SITES.co_salida.z, 145],
    [SITES.co_silverton.x, SITES.co_silverton.z, 145],
    [SITES.co_trinidad.x, SITES.co_trinidad.z, 145],
  ];

  const forestSpecs: Array<{
    cx: number;
    cz: number;
    rMin: number;
    rMax: number;
    count: number;
    zoneRad: number;
    fixedRegion?: FireRegionId;
  }> = isCity
    ? [
        { cx: 0, cz: 0, rMin: 7950, rMax: 15500, count: 44, zoneRad: 125 },
        { cx: SITES.co_starkville.x, cz: SITES.co_starkville.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_starkville' },
        { cx: SITES.co_salida.x, cz: SITES.co_salida.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_salida' },
        { cx: SITES.co_silverton.x, cz: SITES.co_silverton.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_silverton' },
        { cx: SITES.co_trinidad.x, cz: SITES.co_trinidad.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_trinidad' },
      ]
    : isValley
    ? [
        { cx: 0, cz: 0, rMin: 180, rMax: 1550, count: 44, zoneRad: 48 },
        { cx: 0, cz: 0, rMin: 1600, rMax: 4600, count: 52, zoneRad: 76 },
        { cx: 0, cz: 0, rMin: 4700, rMax: 11000, count: 38, zoneRad: 115 },
        { cx: SITES.town.x, cz: SITES.town.z, rMin: 140, rMax: 680, count: 14, zoneRad: 44, fixedRegion: 'town' },
        { cx: SITES.co_starkville.x, cz: SITES.co_starkville.z, rMin: 150, rMax: 920, count: 10, zoneRad: 54, fixedRegion: 'co_starkville' },
        { cx: SITES.co_salida.x, cz: SITES.co_salida.z, rMin: 150, rMax: 920, count: 10, zoneRad: 54, fixedRegion: 'co_salida' },
        { cx: SITES.co_silverton.x, cz: SITES.co_silverton.z, rMin: 150, rMax: 920, count: 10, zoneRad: 54, fixedRegion: 'co_silverton' },
        { cx: SITES.co_trinidad.x, cz: SITES.co_trinidad.z, rMin: 150, rMax: 920, count: 10, zoneRad: 54, fixedRegion: 'co_trinidad' },
      ]
    : [
        { cx: SITES.town.x, cz: SITES.town.z, rMin: 145, rMax: 520, count: 8, zoneRad: 40, fixedRegion: 'town' },
        { cx: SITES.co_starkville.x, cz: SITES.co_starkville.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_starkville' },
        { cx: SITES.co_salida.x, cz: SITES.co_salida.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_salida' },
        { cx: SITES.co_silverton.x, cz: SITES.co_silverton.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_silverton' },
        { cx: SITES.co_trinidad.x, cz: SITES.co_trinidad.z, rMin: 150, rMax: 900, count: 10, zoneRad: 52, fixedRegion: 'co_trinidad' },
        { cx: 0, cz: 0, rMin: 320, rMax: 4400, count: 24, zoneRad: 64 },
      ];

  for (const spec of forestSpecs) {
    let added = 0;
    let tries = 0;
    while (added < spec.count && tries < spec.count * 8) {
      tries++;
      const ang = rand() * Math.PI * 2;
      const rad = spec.rMin + Math.sqrt(rand()) * (spec.rMax - spec.rMin);
      const x = spec.cx + Math.cos(ang) * rad;
      const z = spec.cz + Math.sin(ang) * rad;
      if (isCity && Math.abs(x) < 7800 && Math.abs(z) < 7800) continue;
      if (getRoadMask(x, z) > 0.2 || getHighwayMask(x, z) > 0.2) continue;
      if (isValley && getRiverMask(x, z, mapId) > 0.06) continue;
      let blocked = false;
      for (const [cx, cz, cr] of clearings) {
        if (Math.hypot(x - cx, z - cz) < cr) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      const h = getContinuousTerrainHeight(x, z, mapId);
      if (h < WATER_Y + 0.5 || h > 420) continue;

      const rGZ = Math.hypot(x, z);
      let reg: FireRegionId = spec.fixedRegion ?? 'forest_mid';
      if (!spec.fixedRegion) {
        if (rGZ < 3400) {
          if (x >= 0 && z < 0) reg = 'forest_ne';
          else if (x < 0 && z >= 0) reg = 'forest_sw';
          else if (x < 0 && z < 0) reg = 'forest_nw';
          else reg = 'forest_se';
        } else {
          reg = 'forest_mid';
        }
      }

      const calThresh = isValley ? 3.8 + rand() * 3.4 : 4.6 + rand() * 3.8;
      const dur = (isValley ? 340 : 240) + rand() * 280;
      const spreadDelay = 16 + clamp((rGZ - 200) / 140, 0, 260) + rand() * 48;
      pushZone(reg, 'forest', x, z, spec.zoneRad, isValley ? 18 : 11, dur, calThresh, 3.2 + rand() * 1.4, spreadDelay, true);
      added++;
    }
  }

  // =========================================================================
  // 5. REGISTER FIRESTORM MACRO-REGIONS
  // =========================================================================
  const stormRegions: FirestormRegion[] = [
    { id: 'town', label: 'ENGLE JUNCTION', x: SITES.town.x, y: getTerrainHeight(SITES.town.x, SITES.town.z, mapId), z: SITES.town.z, stormRadius: 185, plumeHeightM: 540, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'sheds', label: 'TEST SHEDS', x: SITES.sheds.x, y: getTerrainHeight(SITES.sheds.x, SITES.sheds.z, mapId), z: SITES.sheds.z, stormRadius: 85, plumeHeightM: 280, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'ranch', label: 'MCDONALD RANCH', x: SITES.ranch.x, y: getTerrainHeight(SITES.ranch.x, SITES.ranch.z, mapId), z: SITES.ranch.z, stormRadius: 90, plumeHeightM: 320, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'weststop', label: 'WEST STOP', x: SITES.weststop.x, y: getTerrainHeight(SITES.weststop.x, SITES.weststop.z, mapId), z: SITES.weststop.z, stormRadius: 75, plumeHeightM: 240, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'sawmill', label: 'SAWMILL', x: -325, y: getTerrainHeight(-325, 155, mapId), z: 155, stormRadius: 65, plumeHeightM: 220, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_downtown', label: 'DOWNTOWN CORE', x: 180, y: getTerrainHeight(180, -180, mapId), z: -180, stormRadius: 620, plumeHeightM: 1160, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_park', label: 'CENTRAL PARK', x: 420, y: getTerrainHeight(420, 420, mapId), z: 420, stormRadius: 280, plumeHeightM: 560, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_midtown', label: 'MIDTOWN CORRIDOR', x: 780, y: getTerrainHeight(780, -420, mapId), z: -420, stormRadius: 960, plumeHeightM: 980, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_stadium', label: 'METRO STADIUM', x: -840, y: getTerrainHeight(-840, 1080, mapId), z: 1080, stormRadius: 210, plumeHeightM: 560, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_airport', label: 'METRO AIRPORT', x: 3120, y: getTerrainHeight(3120, -2400, mapId), z: -2400, stormRadius: 480, plumeHeightM: 920, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_industrial', label: 'INDUSTRIAL DISTRICT', x: 1480, y: getTerrainHeight(1480, 1420, mapId), z: 1420, stormRadius: 520, plumeHeightM: 1040, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_suburbs_e', label: 'EAST SUBURBS', x: 4320, y: getTerrainHeight(4320, 180, mapId), z: 180, stormRadius: 1720, plumeHeightM: 860, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_suburbs_w', label: 'WEST SUBURBS', x: -4320, y: getTerrainHeight(-4320, 240, mapId), z: 240, stormRadius: 1720, plumeHeightM: 860, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_suburbs_n', label: 'NORTH OAKS', x: 120, y: getTerrainHeight(120, -4320, mapId), z: -4320, stormRadius: 1720, plumeHeightM: 860, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'city_suburbs_s', label: 'SOUTHGATE SUBURBS', x: -120, y: getTerrainHeight(-120, 4320, mapId), z: 4320, stormRadius: 1720, plumeHeightM: 860, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'co_starkville', label: 'STARKVILLE CO', x: SITES.co_starkville.x, y: getTerrainHeight(SITES.co_starkville.x, SITES.co_starkville.z, mapId), z: SITES.co_starkville.z, stormRadius: 210, plumeHeightM: 720, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'co_salida', label: 'SALIDA CO', x: SITES.co_salida.x, y: getTerrainHeight(SITES.co_salida.x, SITES.co_salida.z, mapId), z: SITES.co_salida.z, stormRadius: 210, plumeHeightM: 760, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'co_silverton', label: 'SILVERTON CO', x: SITES.co_silverton.x, y: getTerrainHeight(SITES.co_silverton.x, SITES.co_silverton.z, mapId), z: SITES.co_silverton.z, stormRadius: 210, plumeHeightM: 780, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'co_trinidad', label: 'TRINIDAD CO', x: SITES.co_trinidad.x, y: getTerrainHeight(SITES.co_trinidad.x, SITES.co_trinidad.z, mapId), z: SITES.co_trinidad.z, stormRadius: 210, plumeHeightM: 780, isForest: false, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'forest_ne', label: 'NE TIMBER FIRESTORM', x: 850, y: getTerrainHeight(850, -850, mapId), z: -850, stormRadius: 720, plumeHeightM: 920, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'forest_sw', label: 'SW TIMBER FIRESTORM', x: -850, y: getTerrainHeight(-850, 850, mapId), z: 850, stormRadius: 720, plumeHeightM: 920, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'forest_nw', label: 'NW TIMBER FIRESTORM', x: -850, y: getTerrainHeight(-850, -850, mapId), z: -850, stormRadius: 720, plumeHeightM: 920, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'forest_se', label: 'SE TIMBER FIRESTORM', x: 850, y: getTerrainHeight(850, 850, mapId), z: 850, stormRadius: 720, plumeHeightM: 920, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
    { id: 'forest_mid', label: 'BASIN WILDFIRE BELT', x: 0, y: getTerrainHeight(0, 0, mapId), z: 0, stormRadius: 3400, plumeHeightM: 1250, isForest: true, zoneIndices: [], fireHeat: 0, firestormHeat: 0, burnChar: 0, smolderGlow: 0, smokePlumeLevel: 0 },
  ];

  const regionMap = new Map<FireRegionId, FirestormRegion>();
  for (const reg of stormRegions) regionMap.set(reg.id, reg);
  for (let i = 0; i < zones.length; i++) {
    const z = zones[i];
    const reg = regionMap.get(z.region);
    if (reg) {
      reg.zoneIndices.push(i);
      const dx = reg.x - z.x;
      const dz = reg.z - z.z;
      const len = Math.max(1, Math.hypot(dx, dz));
      z.stormDx = dx / len;
      z.stormDz = dz / len;
    }
  }

  // =========================================================================
  // 6. GPU INSTANCED FIRE VOXEL SYSTEM (FLAMES + EMBER BEDS)
  // =========================================================================
  const particlesPerZoneVillage = 24;
  const particlesPerZoneForest = 34;
  let totalFlameVoxels = 0;
  for (const z of zones) {
    totalFlameVoxels += z.kind === 'forest' ? particlesPerZoneForest : particlesPerZoneVillage;
  }

  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  disposableGeos.push(boxGeo);

  const flameInstGeo = new THREE.InstancedBufferGeometry();
  flameInstGeo.index = boxGeo.index;
  flameInstGeo.attributes.position = boxGeo.attributes.position;
  flameInstGeo.attributes.normal = boxGeo.attributes.normal;
  disposableGeos.push(flameInstGeo);

  const fSeedArr = new Float32Array(totalFlameVoxels * 4);
  const fPosArr = new Float32Array(totalFlameVoxels * 3);
  const fParamArr = new Float32Array(totalFlameVoxels * 4);
  const fStormArr = new Float32Array(totalFlameVoxels * 2);
  const fHeatArr = new Float32Array(totalFlameVoxels * 2);
  const zoneFlameSlice: Array<{ start: number; count: number }> = [];

  let fIdx = 0;
  for (let zi = 0; zi < zones.length; zi++) {
    const z = zones[zi];
    const count = z.kind === 'forest' ? particlesPerZoneForest : particlesPerZoneVillage;
    const start = fIdx;
    const phase = rand();
    for (let k = 0; k < count; k++) {
      fSeedArr[fIdx * 4] = rand();
      fSeedArr[fIdx * 4 + 1] = rand();
      fSeedArr[fIdx * 4 + 2] = rand();
      fSeedArr[fIdx * 4 + 3] = rand();
      fPosArr[fIdx * 3] = z.x;
      fPosArr[fIdx * 3 + 1] = z.y;
      fPosArr[fIdx * 3 + 2] = z.z;
      fParamArr[fIdx * 4] = z.radius;
      fParamArr[fIdx * 4 + 1] = z.heightScale;
      fParamArr[fIdx * 4 + 2] = 0;
      fParamArr[fIdx * 4 + 3] = phase;
      fStormArr[fIdx * 2] = z.stormDx;
      fStormArr[fIdx * 2 + 1] = z.stormDz;
      fHeatArr[fIdx * 2] = 0;
      fHeatArr[fIdx * 2 + 1] = 0;
      fIdx++;
    }
    zoneFlameSlice.push({ start, count });
  }

  const fParamAttr = new THREE.InstancedBufferAttribute(fParamArr, 4);
  const fHeatAttr = new THREE.InstancedBufferAttribute(fHeatArr, 2);
  fParamAttr.setUsage(THREE.DynamicDrawUsage);
  fHeatAttr.setUsage(THREE.DynamicDrawUsage);

  flameInstGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(fSeedArr, 4));
  flameInstGeo.setAttribute('aInstPos', new THREE.InstancedBufferAttribute(fPosArr, 3));
  flameInstGeo.setAttribute('aInstParams', fParamAttr);
  flameInstGeo.setAttribute('aInstStorm', new THREE.InstancedBufferAttribute(fStormArr, 2));
  flameInstGeo.setAttribute('aInstHeat', fHeatAttr);
  flameInstGeo.instanceCount = totalFlameVoxels;
  flameInstGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 200, 0), 140000);

  const flameUniforms = {
    uWallTime: { value: 0 },
    uBlastPushX: { value: 0 },
    uBlastPushZ: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
  };
  const flameMat = new THREE.ShaderMaterial({
    uniforms: flameUniforms,
    vertexShader: FLAME_VERT,
    fragmentShader: FLAME_FRAG,
    transparent: false,
    depthWrite: true,
  });
  disposableMats.push(flameMat);

  const flameMesh = new THREE.Mesh(flameInstGeo, flameMat);
  flameMesh.frustumCulled = false;
  flameMesh.visible = false;
  group.add(flameMesh);

  // =========================================================================
  // 7. CONVECTIVE SMOKE & FIRESTORM PYROCUMULUS PLUMES
  // =========================================================================
  // Smoke columns attach to every Storm Region + every major Village/Forest Zone
  interface SmokeColumn {
    kind: 'storm' | 'zone';
    index: number;
    x: number;
    y: number;
    z: number;
    radius: number;
    plumeHeightM: number;
    start: number;
    count: number;
  }
  const smokeCols: SmokeColumn[] = [];
  let totalSmokeVoxels = 0;

  for (let ri = 0; ri < stormRegions.length; ri++) {
    const reg = stormRegions[ri];
    if (reg.zoneIndices.length === 0) continue;
    const cnt = reg.isForest ? 240 : 190;
    smokeCols.push({
      kind: 'storm',
      index: ri,
      x: reg.x,
      y: reg.y,
      z: reg.z,
      radius: reg.stormRadius * 0.42,
      plumeHeightM: reg.plumeHeightM,
      start: totalSmokeVoxels,
      count: cnt,
    });
    totalSmokeVoxels += cnt;
  }
  for (let zi = 0; zi < zones.length; zi++) {
    const z = zones[zi];
    const cnt = z.kind === 'forest' ? 14 : 12;
    smokeCols.push({
      kind: 'zone',
      index: zi,
      x: z.x,
      y: z.y,
      z: z.z,
      radius: Math.max(8, z.radius * 0.9),
      plumeHeightM: z.kind === 'forest' ? 185 : 135,
      start: totalSmokeVoxels,
      count: cnt,
    });
    totalSmokeVoxels += cnt;
  }

  const smokeInstGeo = new THREE.InstancedBufferGeometry();
  smokeInstGeo.index = boxGeo.index;
  smokeInstGeo.attributes.position = boxGeo.attributes.position;
  smokeInstGeo.attributes.normal = boxGeo.attributes.normal;
  disposableGeos.push(smokeInstGeo);

  const sSeedArr = new Float32Array(totalSmokeVoxels * 4);
  const sOriginArr = new Float32Array(totalSmokeVoxels * 4);
  const sStateArr = new Float32Array(totalSmokeVoxels * 4);

  let sIdx = 0;
  for (const col of smokeCols) {
    for (let k = 0; k < col.count; k++) {
      sSeedArr[sIdx * 4] = rand();
      sSeedArr[sIdx * 4 + 1] = rand();
      sSeedArr[sIdx * 4 + 2] = rand();
      sSeedArr[sIdx * 4 + 3] = rand();
      sOriginArr[sIdx * 4] = col.x;
      sOriginArr[sIdx * 4 + 1] = col.y;
      sOriginArr[sIdx * 4 + 2] = col.z;
      sOriginArr[sIdx * 4 + 3] = col.radius;
      sStateArr[sIdx * 4] = 0;
      sStateArr[sIdx * 4 + 1] = 0;
      sStateArr[sIdx * 4 + 2] = col.plumeHeightM;
      sStateArr[sIdx * 4 + 3] = 0;
      sIdx++;
    }
  }

  const sStateAttr = new THREE.InstancedBufferAttribute(sStateArr, 4);
  sStateAttr.setUsage(THREE.DynamicDrawUsage);

  smokeInstGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(sSeedArr, 4));
  smokeInstGeo.setAttribute('aColumnOrigin', new THREE.InstancedBufferAttribute(sOriginArr, 4));
  smokeInstGeo.setAttribute('aColumnState', sStateAttr);
  smokeInstGeo.instanceCount = totalSmokeVoxels;
  smokeInstGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 800, 0), 140000);

  const smokeUniforms = {
    uWallTime: { value: 0 },
    uDawnProgress: { value: 0 },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
    uFogZenith: { value: new THREE.Color(0x0c1324) },
  };
  const smokeMat = new THREE.ShaderMaterial({
    uniforms: smokeUniforms,
    vertexShader: SMOKE_VERT,
    fragmentShader: SMOKE_FRAG,
    transparent: false,
    depthWrite: true,
  });
  disposableMats.push(smokeMat);

  const smokeMesh = new THREE.Mesh(smokeInstGeo, smokeMat);
  smokeMesh.frustumCulled = false;
  smokeMesh.visible = false;
  group.add(smokeMesh);

  // =========================================================================
  // 8. SWIRLING FIRESTORM EMBERS / FIREBRANDS (ADDITIVE GPU POINTS)
  // =========================================================================
  const brandCols: Array<{ kind: 'storm' | 'zone'; index: number; start: number; count: number }> = [];
  let totalBrands = 0;
  for (let ri = 0; ri < stormRegions.length; ri++) {
    const reg = stormRegions[ri];
    if (reg.zoneIndices.length === 0) continue;
    const cnt = reg.isForest ? 160 : 120;
    brandCols.push({ kind: 'storm', index: ri, start: totalBrands, count: cnt });
    totalBrands += cnt;
  }
  for (let zi = 0; zi < zones.length; zi++) {
    const cnt = 6;
    brandCols.push({ kind: 'zone', index: zi, start: totalBrands, count: cnt });
    totalBrands += cnt;
  }

  const brandGeo = new THREE.BufferGeometry();
  const bPosArr = new Float32Array(totalBrands * 3);
  const bSeedArr = new Float32Array(totalBrands * 4);
  const bOriginArr = new Float32Array(totalBrands * 4);
  const bStateArr = new Float32Array(totalBrands * 4);

  let bIdx = 0;
  for (const bc of brandCols) {
    const ox = bc.kind === 'storm' ? stormRegions[bc.index].x : zones[bc.index].x;
    const oy = bc.kind === 'storm' ? stormRegions[bc.index].y : zones[bc.index].y;
    const oz = bc.kind === 'storm' ? stormRegions[bc.index].z : zones[bc.index].z;
    const orad = bc.kind === 'storm' ? stormRegions[bc.index].stormRadius * 0.55 : zones[bc.index].radius;
    const oh = bc.kind === 'storm' ? stormRegions[bc.index].plumeHeightM * 0.72 : 95;
    for (let k = 0; k < bc.count; k++) {
      bSeedArr[bIdx * 4] = rand();
      bSeedArr[bIdx * 4 + 1] = rand();
      bSeedArr[bIdx * 4 + 2] = rand();
      bSeedArr[bIdx * 4 + 3] = rand();
      bOriginArr[bIdx * 4] = ox;
      bOriginArr[bIdx * 4 + 1] = oy;
      bOriginArr[bIdx * 4 + 2] = oz;
      bOriginArr[bIdx * 4 + 3] = orad;
      bStateArr[bIdx * 4] = 0;
      bStateArr[bIdx * 4 + 1] = 0;
      bStateArr[bIdx * 4 + 2] = oh;
      bStateArr[bIdx * 4 + 3] = 0;
      bIdx++;
    }
  }
  const bStateAttr = new THREE.BufferAttribute(bStateArr, 4);
  bStateAttr.setUsage(THREE.DynamicDrawUsage);

  brandGeo.setAttribute('position', new THREE.BufferAttribute(bPosArr, 3));
  brandGeo.setAttribute('aSeed', new THREE.BufferAttribute(bSeedArr, 4));
  brandGeo.setAttribute('aBrandOrigin', new THREE.BufferAttribute(bOriginArr, 4));
  brandGeo.setAttribute('aBrandState', bStateAttr);
  brandGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 400, 0), 140000);
  disposableGeos.push(brandGeo);

  const brandUniforms = {
    uWallTime: { value: 0 },
    uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 1.5) : 1 },
  };
  const brandMat = new THREE.ShaderMaterial({
    uniforms: brandUniforms,
    vertexShader: BRAND_VERT,
    fragmentShader: BRAND_FRAG,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  disposableMats.push(brandMat);

  const brandPoints = new THREE.Points(brandGeo, brandMat);
  brandPoints.frustumCulled = false;
  brandPoints.visible = false;
  brandPoints.renderOrder = 5;
  group.add(brandPoints);

  // =========================================================================
  // 9. YIELD RECALCULATION & FIRE PHYSICS EVALUATION
  // =========================================================================
  const setYield = (yieldKt: number) => {
    activeYieldKt = yieldKt;
    for (let i = 0; i < zones.length; i++) {
      const z = zones[i];
      z.arrivalS = getShockArrivalTime(z.distM, activeYieldKt);
      z.peakPsi = getPeakOverpressurePsi(z.distM, activeYieldKt);
      z.thermalQ = getThermalFluenceCalCm2(z.distM, activeYieldKt);
    }
  };

  let activeFireCount = 0;
  let firestormCount = 0;
  const firestormNames: string[] = [];
  const forestFireState: ForestFireState = {
    directIgniteRadiusM: 0,
    wildfireRadiusM: 0,
    burnIntensity: 0,
    firestormIntensity: 0,
    smolderIntensity: 0,
    thermalTimeScale: 1,
  };

  const update = (
    blast: BlastState,
    wallTime: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color
  ) => {
    if (Math.abs(blast.yieldKt - activeYieldKt) > 1e-4) {
      setYield(blast.yieldKt);
    }

    const t = blast.t;
    flameUniforms.uWallTime.value = wallTime;
    flameUniforms.uFogHorizonWest.value.copy(fogWest);
    flameUniforms.uFogHorizonEast.value.copy(fogEast);

    smokeUniforms.uWallTime.value = wallTime;
    smokeUniforms.uDawnProgress.value = dawnProgress;
    smokeUniforms.uFogHorizonWest.value.copy(fogWest);
    smokeUniforms.uFogHorizonEast.value.copy(fogEast);
    smokeUniforms.uFogZenith.value.copy(fogZenith);

    brandUniforms.uWallTime.value = wallTime;

    if (!blast.detonated || t <= 0.04) {
      flameMesh.visible = false;
      smokeMesh.visible = false;
      brandPoints.visible = false;
      activeFireCount = 0;
      firestormCount = 0;
      firestormNames.length = 0;
      forestFireState.directIgniteRadiusM = 0;
      forestFireState.wildfireRadiusM = 0;
      forestFireState.burnIntensity = 0;
      forestFireState.firestormIntensity = 0;
      forestFireState.smolderIntensity = 0;
      for (const reg of stormRegions) {
        reg.fireHeat = 0;
        reg.firestormHeat = 0;
        reg.burnChar = 0;
        reg.smolderGlow = 0;
        reg.smokePlumeLevel = 0;
      }
      return;
    }

    const w = blast.yieldKt;
    const thermalTimeScale = clamp(Math.pow(Math.max(0.001, w) / YIELD_KT, 0.42), 0.14, 7.5);
    const ablateR = w > 25 ? Math.max(blast.craterRadius * 1.05, blast.earlyFireballRadius * 1.03) : blast.craterRadius * 0.95;

    // Forest thermal ignition radius (Q >= 4.2 cal/cm²) & wildfire spread reach
    const calRef = getThermalFluenceCalCm2(1000, w);
    const directR = clamp(Math.sqrt(Math.max(0.01, calRef / 4.2)) * 1000 * 0.86, 65, 42000);
    const spreadProgress = smoothstep(14.0, 420.0, t);
    const spreadReach = directR > 80 ? directR * (1.0 + (isValley ? 0.52 : 0.24) * spreadProgress) : 0;

    forestFireState.directIgniteRadiusM = directR;
    forestFireState.wildfireRadiusM = spreadReach;
    forestFireState.thermalTimeScale = thermalTimeScale;

    // First pass: evaluate individual fire zone ignition, blast snuff, re-ignition, & fuel depletion
    activeFireCount = 0;
    let forestBurnSum = 0;
    let forestBurnN = 0;

    for (let i = 0; i < zones.length; i++) {
      const z = zones[i];
      const engulfed = ablateR > z.distM;
      if (engulfed) {
        z.ignited = false;
        z.flameIntensity = 0;
        z.smokeIntensity = 0;
        z.smolderIntensity = 0;
        z.burnProgress = 1;
        continue;
      }

      const thermalHit = z.thermalQ >= z.thermalThreshCal;
      const blastSecondaryHit = z.peakPsi >= z.blastIgnitePsi;
      const wildfireSpreadHit =
        z.kind === 'forest' &&
        z.canSpreadFromNeighbor &&
        z.distM < spreadReach &&
        (z.thermalQ >= 1.5 || z.peakPsi >= 1.35);

      if (!thermalHit && !blastSecondaryHit && !wildfireSpreadHit) {
        z.ignited = false;
        z.flameIntensity = 0;
        z.smokeIntensity = 0;
        z.smolderIntensity = 0;
        z.burnProgress = 0;
        continue;
      }

      // Compute physical ignition time (seconds)
      const thermRatio = z.thermalQ / Math.max(0.1, z.thermalThreshCal);
      const tTherm = thermalHit
        ? (0.28 + 0.85 / clamp(thermRatio, 1.0, 6.0)) * clamp(thermalTimeScale, 0.25, 4.5)
        : 99999;
      const tBlast = blastSecondaryHit
        ? z.arrivalS + 2.2 + (z.kind === 'fuel' ? 0.8 : 3.2)
        : 99999;
      const tSpread = wildfireSpreadHit
        ? Math.max(z.arrivalS + 5.0, z.spreadDelayS)
        : 99999;

      const igniteTime = Math.min(tTherm, tBlast, tSpread);
      z.igniteTime = igniteTime;
      z.wasThermalIgnited = tTherm <= tBlast && tTherm <= tSpread;

      if (t < igniteTime) {
        z.ignited = false;
        z.flameIntensity = 0;
        z.smokeIntensity = 0;
        z.smolderIntensity = 0;
        z.burnProgress = 0;
        continue;
      }

      z.ignited = true;
      const burnAge = t - igniteTime;
      const fuelFrac = clamp(burnAge / z.fuelDurationS, 0, 1);
      z.burnProgress = fuelFrac;

      // Real blast-wave extinguishment / temporary knockdown followed by secondary deep combustion
      let blastKnockdown = 1.0;
      if (z.peakPsi >= 2.2 && t >= z.arrivalS && t < z.arrivalS + 6.5) {
        const dtS = t - z.arrivalS;
        const snuffDepth = clamp((z.peakPsi - 2.0) / 8.0, 0.25, 0.78);
        const knock = 1.0 - snuffDepth * Math.exp(-dtS * 0.55);
        blastKnockdown = knock;
      }

      // Flashover ramp -> roaring long burn -> long smoldering ember stage
      const rampIn = smoothstep(0.0, z.kind === 'forest' ? 6.0 : 4.2, burnAge);
      const secondarySurge =
        blastSecondaryHit && t >= z.arrivalS + 2.5
          ? smoothstep(z.arrivalS + 2.5, z.arrivalS + 14.0, t) * (z.kind === 'fuel' ? 0.55 : 0.35)
          : 0;
      const burnCurve = 1.0 - smoothstep(0.42, 0.98, fuelFrac) * 0.84;
      const heatAmp = z.kind === 'fuel' ? 1.25 : z.kind === 'village' ? 1.05 : 0.96;

      z.flameIntensity = clamp((rampIn * burnCurve + secondarySurge * burnCurve) * blastKnockdown * heatAmp, 0, 1.45);
      z.smolderIntensity = clamp(smoothstep(14.0, 75.0, burnAge) * (1.0 - smoothstep(0.88, 1.0, fuelFrac) * 0.35) * 0.95, 0, 1.0);
      z.smokeIntensity = clamp(
        smoothstep(1.2, 16.0, burnAge) * (0.45 + 0.75 * z.flameIntensity + 0.45 * z.smolderIntensity) * (1.0 - smoothstep(0.92, 1.0, fuelFrac) * 0.4),
        0,
        1.4
      );

      if (z.flameIntensity > 0.05 || z.smolderIntensity > 0.08) {
        activeFireCount++;
      }
      if (z.kind === 'forest') {
        forestBurnSum += Math.max(z.flameIntensity, z.smolderIntensity * 0.5);
        forestBurnN++;
      }
    }

    // Second pass: Firestorm coalescence & inward hurricane-force convective winds per region
    firestormCount = 0;
    firestormNames.length = 0;
    let maxForestStorm = 0;
    let maxForestSmolder = 0;

    for (let ri = 0; ri < stormRegions.length; ri++) {
      const reg = stormRegions[ri];
      const n = reg.zoneIndices.length;
      if (n === 0) continue;

      let activeSum = 0;
      let heatSum = 0;
      let charSum = 0;
      let smolderSum = 0;
      let minIgniteT = 99999;

      for (let k = 0; k < n; k++) {
        const z = zones[reg.zoneIndices[k]];
        if (z.ignited) {
          activeSum += clamp(z.flameIntensity, 0, 1);
          minIgniteT = Math.min(minIgniteT, z.igniteTime);
        }
        heatSum += z.flameIntensity;
        charSum += smoothstep(0.02, 0.45, z.burnProgress);
        smolderSum += z.smolderIntensity;
      }

      const avgActive = activeSum / n;
      const fireAge = minIgniteT < 9000 ? Math.max(0, t - minIgniteT) : 0;

      // Mass fire threshold: >= 32% of region structures/timber actively burning triggers firestorm after ~16s coalescence
      const threshold = reg.isForest ? 0.24 : 0.30;
      const massFactor = smoothstep(threshold, threshold + 0.38, avgActive);
      const buildup = smoothstep(14.0, 52.0, fireAge);
      const stormLevel = clamp(massFactor * buildup, 0, 1);

      reg.fireHeat = clamp(heatSum / n, 0, 1.35);
      reg.firestormHeat = stormLevel;
      reg.burnChar = clamp(charSum / n, 0, 1);
      reg.smolderGlow = clamp(smolderSum / n, 0, 1);
      reg.smokePlumeLevel = clamp(reg.fireHeat * 0.85 + stormLevel * 0.65 + reg.smolderGlow * 0.35, 0, 1.45);

      if (stormLevel > 0.22) {
        firestormCount++;
        firestormNames.push(reg.label);
      }
      if (reg.isForest) {
        maxForestStorm = Math.max(maxForestStorm, stormLevel);
        maxForestSmolder = Math.max(maxForestSmolder, reg.smolderGlow);
      }

      // Apply inward firestorm boost & convective lean back onto each child FireZone
      for (let k = 0; k < n; k++) {
        const z = zones[reg.zoneIndices[k]];
        z.localStormFactor = z.ignited ? stormLevel : 0;
        if (stormLevel > 0.1 && z.ignited) {
          // Firestorm oxygen inflow intensifies flames & extends deep burn!
          z.flameIntensity = clamp(z.flameIntensity * (1.0 + stormLevel * 0.42), 0, 1.48);
          z.smokeIntensity = clamp(z.smokeIntensity * (1.0 + stormLevel * 0.45), 0, 1.45);
        }
      }
    }

    forestFireState.burnIntensity = forestBurnN > 0 ? clamp(forestBurnSum / Math.max(1, forestBurnN * 0.55), 0, 1.3) : 0;
    forestFireState.firestormIntensity = maxForestStorm;
    forestFireState.smolderIntensity = maxForestSmolder;

    // Push live per-zone flame attributes to GPU InstancedMesh
    let anyFlames = false;
    for (let zi = 0; zi < zones.length; zi++) {
      const z = zones[zi];
      const sl = zoneFlameSlice[zi];
      const hasAny = z.flameIntensity > 0.015 || z.smolderIntensity > 0.02;
      if (hasAny) anyFlames = true;
      for (let k = 0; k < sl.count; k++) {
        const idx = sl.start + k;
        fParamArr[idx * 4 + 2] = z.localStormFactor;
        fHeatArr[idx * 2] = z.flameIntensity;
        fHeatArr[idx * 2 + 1] = z.smolderIntensity;
      }
    }
    flameMesh.visible = anyFlames;
    if (anyFlames) {
      fParamAttr.needsUpdate = true;
      fHeatAttr.needsUpdate = true;
    }

    // Push live smoke column states (regional firestorm pyrocumulus + individual plumes)
    let anySmoke = false;
    for (const col of smokeCols) {
      let sLvl = 0;
      let stormL = 0;
      let underH = 0;
      if (col.kind === 'storm') {
        const reg = stormRegions[col.index];
        sLvl = reg.smokePlumeLevel;
        stormL = reg.firestormHeat;
        underH = clamp(reg.fireHeat * 0.9 + reg.firestormHeat * 0.4, 0, 1.2);
      } else {
        const z = zones[col.index];
        sLvl = z.smokeIntensity;
        stormL = z.localStormFactor * 0.55;
        underH = clamp(z.flameIntensity * 0.85, 0, 1.2);
      }
      if (sLvl > 0.015) anySmoke = true;
      for (let k = 0; k < col.count; k++) {
        const idx = col.start + k;
        sStateArr[idx * 4] = sLvl;
        sStateArr[idx * 4 + 1] = stormL;
        sStateArr[idx * 4 + 3] = underH;
      }
    }
    smokeMesh.visible = anySmoke;
    if (anySmoke) sStateAttr.needsUpdate = true;

    // Push live rising firebrand states
    let anyBrands = false;
    for (const bc of brandCols) {
      let heat = 0;
      let stormL = 0;
      if (bc.kind === 'storm') {
        const reg = stormRegions[bc.index];
        heat = clamp(reg.fireHeat * 0.95 + reg.firestormHeat * 0.55, 0, 1.3);
        stormL = reg.firestormHeat;
      } else {
        const z = zones[bc.index];
        heat = clamp(z.flameIntensity * 0.9 + z.smolderIntensity * 0.25, 0, 1.2);
        stormL = z.localStormFactor;
      }
      if (heat > 0.02) anyBrands = true;
      for (let k = 0; k < bc.count; k++) {
        const idx = bc.start + k;
        bStateArr[idx * 4] = heat;
        bStateArr[idx * 4 + 1] = stormL;
      }
    }
    brandPoints.visible = anyBrands;
    if (anyBrands) bStateAttr.needsUpdate = true;
  };

  const zeroSummary: RegionBurnSummary = {
    fireHeat: 0,
    firestormHeat: 0,
    burnChar: 0,
    smolderGlow: 0,
  };

  const getRegionBurnState = (region: FireRegionId): RegionBurnSummary => {
    const reg = regionMap.get(region);
    if (!reg) return zeroSummary;
    return {
      fireHeat: reg.fireHeat,
      firestormHeat: reg.firestormHeat,
      burnChar: reg.burnChar,
      smolderGlow: reg.smolderGlow,
    };
  };

  const getForestFireState = (): ForestFireState => forestFireState;

  const getTelemetry = (): FireTelemetry => ({
    activeFireCount,
    firestormCount,
    firestormNames: firestormNames.slice(0, 3),
    forestBurnIntensity: forestFireState.burnIntensity,
    wildfireReachM: forestFireState.wildfireRadiusM,
  });

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
  };

  return {
    group,
    setYield,
    update,
    getRegionBurnState,
    getForestFireState,
    getTelemetry,
    dispose,
  };
}
