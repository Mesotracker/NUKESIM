import * as THREE from 'three';
import {
  BlastState,
  MapId,
  SITES,
  YIELD_KT,
  clamp,
  evaluateBlastState,
  getPeakOverpressurePsi,
  getShockArrivalTime,
  lerp,
  smoothstep,
} from './physics';
import { getTerrainHeight } from './terrain';
import { VoxelBuilder } from './voxelBuilder';

type AreaId = 'town' | 'ranch' | 's10000' | 'relay' | 'jumbo' | 'sheds' | 'east' | 'sawmill';
type HatType = 'fedora' | 'wide' | 'cap' | 'helmet' | 'none';
type Waypoint = [number, number];

interface PersonDefinition {
  id: string;
  name: string;
  site: string;
  area: AreaId;
  coat: number;
  hat: HatType;
  path: Waypoint[];
  speed: number;
  phase: number;
}

// Walkways are kept in the gaps between the 1945 town's actual building footprints.
const DEFINITIONS: PersonDefinition[] = [
  { id: 'storekeeper', name: 'Storekeeper', site: 'Engle Junction', area: 'town', coat: 0x7e6347, hat: 'wide', path: [[-57, 7.8], [-39, 7.8]], speed: 0.91, phase: 0.12 },
  { id: 'hotel-clerk', name: 'Hotel clerk', site: 'Engle Junction', area: 'town', coat: 0x48525b, hat: 'fedora', path: [[-29, 7.5], [-14, 7.5]], speed: 1.03, phase: 0.63 },
  { id: 'bank-teller', name: 'Bank teller', site: 'Engle Junction', area: 'town', coat: 0x6b5749, hat: 'fedora', path: [[-5, 7.5], [9, 7.5]], speed: 0.85, phase: 0.27 },
  { id: 'diner-cook', name: 'Diner cook', site: 'Engle Junction', area: 'town', coat: 0x9a9078, hat: 'none', path: [[17, 7.4], [35, 7.4]], speed: 1.0, phase: 0.43 },
  { id: 'mechanic', name: 'Garage mechanic', site: 'Engle Junction', area: 'town', coat: 0x52604d, hat: 'cap', path: [[42, 7.0], [63, 7.0]], speed: 0.97, phase: 0.31 },
  { id: 'schoolteacher', name: 'Schoolteacher', site: 'Engle Junction', area: 'town', coat: 0x746357, hat: 'wide', path: [[-54, -8.8], [-37, -8.8]], speed: 0.88, phase: 0.55 },
  { id: 'traveler', name: 'Traveler', site: 'Engle Junction', area: 'town', coat: 0x4f5964, hat: 'fedora', path: [[-34, -4.2], [-10, -4.2]], speed: 1.15, phase: 0.16 },
  { id: 'resident-a', name: 'Main Street resident', site: 'Engle Junction', area: 'town', coat: 0x856e56, hat: 'none', path: [[-16, -8.0], [2, -8.0]], speed: 0.93, phase: 0.44 },
  { id: 'resident-b', name: 'Town pedestrian', site: 'Engle Junction', area: 'town', coat: 0x586274, hat: 'cap', path: [[4, -4.8], [28, -4.8]], speed: 1.21, phase: 0.73 },
  { id: 'church-caretaker', name: 'Church caretaker', site: 'Engle Junction', area: 'town', coat: 0x66574c, hat: 'wide', path: [[24, -7.8], [41, -7.8]], speed: 0.81, phase: 0.6 },
  { id: 'rail-porter', name: 'Rail porter', site: 'Engle Junction', area: 'town', coat: 0x5f6253, hat: 'cap', path: [[-29, -38], [-3, -38]], speed: 1.17, phase: 0.22 },
  { id: 'depot-agent', name: 'Depot agent', site: 'Engle Junction', area: 'town', coat: 0x746449, hat: 'fedora', path: [[-18, -38.5], [3, -38.5]], speed: 0.94, phase: 0.75 },
  { id: 'water-carrier', name: 'Water carrier', site: 'Engle Junction', area: 'town', coat: 0x86765e, hat: 'wide', path: [[-72, -34], [-59, -34]], speed: 0.77, phase: 0.45 },
  { id: 'grain-worker', name: 'Grain worker', site: 'Engle Junction', area: 'town', coat: 0x826b50, hat: 'cap', path: [[53, -9], [68, -9]], speed: 0.98, phase: 0.14 },
  { id: 'town-messenger', name: 'Town messenger', site: 'Engle Junction', area: 'town', coat: 0x434d58, hat: 'cap', path: [[-34, 1.2], [43, 1.2]], speed: 1.43, phase: 0.37 },
  { id: 'town-walker', name: 'Early riser', site: 'Engle Junction', area: 'town', coat: 0x967965, hat: 'wide', path: [[-61, -4.8], [54, -4.8]], speed: 1.14, phase: 0.61 },
  { id: 'town-courier', name: 'Town courier', site: 'Engle Junction', area: 'town', coat: 0x67685c, hat: 'fedora', path: [[-72, 2.5], [-22, 2.5]], speed: 1.26, phase: 0.34 },
  { id: 'mayor', name: 'Town mayor', site: 'Engle Junction', area: 'town', coat: 0x3b444e, hat: 'fedora', path: [[-26, 29.2], [-10, 29.2]], speed: 0.84, phase: 0.19 },
  { id: 'town-clerk', name: 'Town clerk', site: 'Engle Junction', area: 'town', coat: 0x645c50, hat: 'fedora', path: [[-8, 29.6], [10, 29.6]], speed: 0.96, phase: 0.51 },
  { id: 'hardware-clerk', name: 'Hardware clerk', site: 'Engle Junction', area: 'town', coat: 0x6a553f, hat: 'cap', path: [[14, 29.2], [32, 29.2]], speed: 0.92, phase: 0.78 },
  { id: 'boarding-host', name: 'Boarding house host', site: 'Engle Junction', area: 'town', coat: 0x836b64, hat: 'none', path: [[42, 26.2], [58, 26.2]], speed: 0.88, phase: 0.25 },
  { id: 'cottage-resident-n', name: 'North cottage resident', site: 'Engle Junction', area: 'town', coat: 0x766454, hat: 'wide', path: [[-54, 29.5], [-38, 29.5]], speed: 0.82, phase: 0.48 },
  { id: 'alley-walker', name: 'Side-street neighbor', site: 'Engle Junction', area: 'town', coat: 0x5c6858, hat: 'cap', path: [[-60, 26.5], [-60, 39.0]], speed: 0.94, phase: 0.67 },
  { id: 'postmaster', name: 'Postmaster', site: 'Engle Junction', area: 'town', coat: 0x455262, hat: 'cap', path: [[44, -30.5], [60, -30.5]], speed: 0.91, phase: 0.39 },
  { id: 'lumber-foreman', name: 'Lumberyard foreman', site: 'Engle Junction', area: 'town', coat: 0x7b563c, hat: 'wide', path: [[-56, -30.5], [-40, -30.5]], speed: 0.97, phase: 0.11 },
  { id: 'timber-loader', name: 'Timber loader', site: 'Engle Junction', area: 'town', coat: 0x5b644d, hat: 'cap', path: [[-35, -35], [-35, -45]], speed: 1.06, phase: 0.72 },
  { id: 'cottage-resident-s', name: 'South cottage neighbor', site: 'Engle Junction', area: 'town', coat: 0x7d7160, hat: 'none', path: [[18, -35.5], [34, -35.5]], speed: 0.86, phase: 0.53 },
  { id: 'blacksmith', name: 'Town blacksmith', site: 'Engle Junction', area: 'town', coat: 0x46484b, hat: 'cap', path: [[4, -35.5], [16, -35.5]], speed: 0.90, phase: 0.29 },
  { id: 'rail-brakeman', name: 'Railroad brakeman', site: 'Engle Junction', area: 'town', coat: 0x525d69, hat: 'cap', path: [[-30, -54], [24, -54]], speed: 1.12, phase: 0.84 },

  { id: 'ranch-caretaker', name: 'Ranch caretaker', site: 'McDonald Ranch', area: 'ranch', coat: 0x7f684c, hat: 'wide', path: [[-8, 11], [-2, 11]], speed: 0.79, phase: 0.28 },
  { id: 'ranch-scientist', name: 'Ranch scientist', site: 'McDonald Ranch', area: 'ranch', coat: 0x6d6b5f, hat: 'fedora', path: [[-4, 15], [7, 15]], speed: 0.96, phase: 0.55 },
  { id: 'ranch-soldier', name: 'Ranch sentry', site: 'McDonald Ranch', area: 'ranch', coat: 0x495743, hat: 'helmet', path: [[12, 7.5], [24, 7.5]], speed: 1.04, phase: 0.24 },
  { id: 'ranch-mechanic', name: 'Motor-pool driver', site: 'McDonald Ranch', area: 'ranch', coat: 0x51594a, hat: 'cap', path: [[16, -9], [28, -9]], speed: 1.12, phase: 0.72 },
  { id: 'ranch-hand', name: 'Ranch hand', site: 'McDonald Ranch', area: 'ranch', coat: 0x876a4a, hat: 'wide', path: [[-18, 12], [-18, -6]], speed: 0.92, phase: 0.41 },
  { id: 'ranch-cook', name: 'Field cook', site: 'McDonald Ranch', area: 'ranch', coat: 0x8f8574, hat: 'none', path: [[-10, -14], [4, -14]], speed: 0.85, phase: 0.68 },

  { id: 's10-radio', name: 'Radio technician', site: 'South-10000 Camp', area: 's10000', coat: 0x4e5c49, hat: 'cap', path: [[-18, 13], [-29, 13]], speed: 0.95, phase: 0.41 },
  { id: 's10-guard', name: 'Camp guard', site: 'South-10000 Camp', area: 's10000', coat: 0x46533d, hat: 'helmet', path: [[16, 10], [28, 10]], speed: 0.84, phase: 0.18 },
  { id: 's10-mess', name: 'Mess hall worker', site: 'South-10000 Camp', area: 's10000', coat: 0x938874, hat: 'none', path: [[-14, 29], [-14, 48]], speed: 1.0, phase: 0.64 },
  { id: 's10-officer', name: 'Duty officer', site: 'South-10000 Camp', area: 's10000', coat: 0x566148, hat: 'cap', path: [[15, 28], [15, 49]], speed: 0.91, phase: 0.33 },
  { id: 's10-runner', name: 'Signal runner', site: 'South-10000 Camp', area: 's10000', coat: 0x5d5b50, hat: 'none', path: [[-8, 13], [8, 13]], speed: 1.35, phase: 0.58 },
  { id: 's10-medic', name: 'Medical orderly', site: 'South-10000 Camp', area: 's10000', coat: 0x8f8a7c, hat: 'cap', path: [[-36, 18], [-22, 18]], speed: 0.97, phase: 0.14 },
  { id: 's10-photographer', name: 'Camera technician', site: 'South-10000 Camp', area: 's10000', coat: 0x565d63, hat: 'fedora', path: [[6, -12], [22, -12]], speed: 0.88, phase: 0.49 },
  { id: 's10-meteorologist', name: 'Weather observer', site: 'South-10000 Camp', area: 's10000', coat: 0x626558, hat: 'fedora', path: [[-22, -14], [-8, -14]], speed: 0.93, phase: 0.77 },
  { id: 's10-driver', name: 'Convoy driver', site: 'South-10000 Camp', area: 's10000', coat: 0x4d5742, hat: 'cap', path: [[22, 24], [36, 24]], speed: 1.05, phase: 0.21 },

  { id: 'relay-operator', name: 'Relay operator', site: 'Relay Camp', area: 'relay', coat: 0x4c5848, hat: 'cap', path: [[-8, 9], [5, 9]], speed: 0.88, phase: 0.18 },
  { id: 'relay-sentry', name: 'Relay camp sentry', site: 'Relay Camp', area: 'relay', coat: 0x525d45, hat: 'helmet', path: [[-10, 16], [8, 16]], speed: 0.86, phase: 0.61 },
  { id: 'relay-driver', name: 'Relay camp driver', site: 'Relay Camp', area: 'relay', coat: 0x786958, hat: 'cap', path: [[-24, 5], [-24, 18]], speed: 1.01, phase: 0.37 },
  { id: 'relay-medic', name: 'Relay corpsman', site: 'Relay Camp', area: 'relay', coat: 0x888171, hat: 'helmet', path: [[-14, -10], [6, -10]], speed: 0.94, phase: 0.82 },
  { id: 'relay-tech', name: 'Line technician', site: 'Relay Camp', area: 'relay', coat: 0x5b6352, hat: 'cap', path: [[14, 4], [14, 18]], speed: 0.90, phase: 0.46 },

  { id: 'jumbo-engineer', name: 'Jumbo engineer', site: 'Jumbo Compound', area: 'jumbo', coat: 0x59626b, hat: 'helmet', path: [[-6, -7], [5, -7]], speed: 0.87, phase: 0.24 },
  { id: 'jumbo-rigger', name: 'Gantry rigger', site: 'Jumbo Compound', area: 'jumbo', coat: 0x78664e, hat: 'cap', path: [[-3, 10], [5, 10]], speed: 0.95, phase: 0.64 },
  { id: 'jumbo-inspector', name: 'Ordnance inspector', site: 'Jumbo Compound', area: 'jumbo', coat: 0x626658, hat: 'fedora', path: [[-14, 2], [-14, 14]], speed: 0.91, phase: 0.43 },

  { id: 'sheds-cameraman', name: 'Camera operator', site: 'Test Sheds', area: 'sheds', coat: 0x4e565f, hat: 'cap', path: [[6, -19], [17, -19]], speed: 0.89, phase: 0.31 },
  { id: 'sheds-technician', name: 'Field technician', site: 'Test Sheds', area: 'sheds', coat: 0x6b665b, hat: 'fedora', path: [[27, 2], [35, 2]], speed: 1.02, phase: 0.58 },
  { id: 'sheds-engineer', name: 'Blast engineer', site: 'Test Sheds', area: 'sheds', coat: 0x555c4e, hat: 'helmet', path: [[-20, -10], [-6, -10]], speed: 0.94, phase: 0.16 },
  { id: 'sheds-surveyor', name: 'Gauge surveyor', site: 'Test Sheds', area: 'sheds', coat: 0x756651, hat: 'wide', path: [[14, 8], [26, 8]], speed: 0.88, phase: 0.79 },

  { id: 'east-sentry', name: 'East outpost sentry', site: 'East-1600 Outpost', area: 'east', coat: 0x566147, hat: 'helmet', path: [[-8, 7], [8, 7]], speed: 0.9, phase: 0.22 },
  { id: 'east-observer', name: 'East range observer', site: 'East-1600 Outpost', area: 'east', coat: 0x655f51, hat: 'fedora', path: [[-12, -8], [6, -8]], speed: 0.95, phase: 0.62 },

  { id: 'sawmill-ranger', name: 'Forest ranger', site: 'Riverside Post', area: 'sawmill', coat: 0x4c6244, hat: 'wide', path: [[-12, 10], [6, 10]], speed: 0.91, phase: 0.15 },
  { id: 'sawmill-foreman', name: 'Sawmill foreman', site: 'Riverside Post', area: 'sawmill', coat: 0x7a4e36, hat: 'cap', path: [[-14, -8], [4, -8]], speed: 0.89, phase: 0.47 },
  { id: 'sawmill-millwright', name: 'Millwright', site: 'Riverside Post', area: 'sawmill', coat: 0x5d574d, hat: 'cap', path: [[10, -12], [10, 6]], speed: 0.96, phase: 0.74 },
  { id: 'sawmill-watchman', name: 'Bridge watchman', site: 'Riverside Post', area: 'sawmill', coat: 0x4c5864, hat: 'helmet', path: [[-18, -4], [-18, 12]], speed: 0.86, phase: 0.31 },
];

export const PEOPLE_CATALOG = DEFINITIONS.map(({ id, name, site }) => ({ id, name, site }));

const AREA_CENTERS: Record<AreaId, { x: number; z: number; yaw: number; radius: number; pad: number }> = {
  town: { x: SITES.town.x, z: SITES.town.z, yaw: -Math.PI * 0.75, radius: 118, pad: 0.14 },
  ranch: { x: SITES.ranch.x, z: SITES.ranch.z, yaw: 0, radius: 84, pad: 0.14 },
  s10000: { x: SITES.s10000.x, z: SITES.s10000.z, yaw: 0, radius: 136, pad: 0.14 },
  relay: { x: -120, z: 4600, yaw: 0, radius: 82, pad: 0 },
  jumbo: { x: SITES.jumbo.x, z: SITES.jumbo.z, yaw: 0, radius: 62, pad: 0.14 },
  sheds: { x: SITES.sheds.x, z: SITES.sheds.z, yaw: 0, radius: 70, pad: 0.14 },
  east: { x: 1580, z: -320, yaw: 0, radius: 54, pad: 0 },
  sawmill: { x: -325, z: 155, yaw: 0, radius: 50, pad: 0.14 },
};

// Approximate collision footprints of Engle Junction buildings. The character can
// explore Main Street and walk around structures, but cannot walk through their walls.
const TOWN_BUILDINGS: Array<[number, number, number, number]> = [
  [-48, 19, 17, 10.5], [-22, 20, 15, 11], [2, 19, 13, 9.5],
  [26, 18.5, 12, 8.5], [50, 18, 8.5, 7],
  [-46, -20, 15, 9], [-22, -19, 11, 8], [-2, -19.5, 10, 8],
  [32, -22, 13, 18], [58, -22, 11, 9],
  [-70, 16, 10, 8], [-70, -16, 10, 8], [72, 14, 9.5, 7.5], [74, -14, 9.5, 7.5],
  [-8, -32, 9, 7], [-6, -46, 16, 8],
  // Expanded north/south avenues
  [-20, 38, 16, 10], [22, 38, 14, 9.5], [68, 34, 14, 10],
  [52, -38, 10, 8], [-50, -38, 11, 8],
  [-46, 38, 10, 7.5], [2, 38, 10, 7.5], [26, -42, 10.5, 8], [-74, 34, 10, 8],
];

function toWorld(area: AreaId, p: Waypoint): THREE.Vector2 {
  const c = AREA_CENTERS[area];
  const cs = Math.cos(c.yaw);
  const sn = Math.sin(c.yaw);
  return new THREE.Vector2(c.x + p[0] * cs + p[1] * sn, c.z - p[0] * sn + p[1] * cs);
}

function canWalk(area: AreaId, x: number, z: number): boolean {
  const c = AREA_CENTERS[area];
  const dx = x - c.x;
  const dz = z - c.z;
  if (Math.hypot(dx, dz) > c.radius) return false;
  if (area !== 'town') return true;

  const cs = Math.cos(c.yaw);
  const sn = Math.sin(c.yaw);
  const lx = dx * cs - dz * sn;
  const lz = dx * sn + dz * cs;
  for (const [bx, bz, w, d] of TOWN_BUILDINGS) {
    if (Math.abs(lx - bx) < w * 0.5 + 0.65 && Math.abs(lz - bz) < d * 0.5 + 0.65) {
      return false;
    }
  }
  return true;
}

const PEOPLE_VERT = /* glsl */ `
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

const PEOPLE_FRAG = /* glsl */ `
  uniform float uDawnProgress;
  uniform vec3 uFireballPos;
  uniform vec3 uFireballColor;
  uniform float uFlashIntensity;
  uniform vec3 uFogWest;
  uniform vec3 uFogEast;
  varying vec3 vColor;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;

  void main() {
    vec3 N = normalize(vNormal);
    vec3 sky = mix(vec3(0.16, 0.22, 0.34), vec3(0.25, 0.31, 0.42), uDawnProgress);
    vec3 light = mix(vec3(0.12, 0.09, 0.08), sky, N.y * 0.5 + 0.5) * 1.65;
    light += vec3(0.94, 0.57, 0.36) * max(0.0, dot(N, normalize(vec3(0.92, 0.28, -0.28)))) * mix(0.32, 0.64, uDawnProgress);

    // Low-key lamp bounce makes pedestrians readable in the pre-dawn township.
    float dTown = length(vWorldPos.xz - vec2(1770.0, -1770.0));
    light += vec3(0.72, 0.45, 0.26) * (1.0 - smoothstep(50.0, 135.0, dTown)) * 0.33;
    float dCamp = length(vWorldPos.xz - vec2(0.0, 9144.0));
    light += vec3(0.72, 0.47, 0.27) * (1.0 - smoothstep(48.0, 130.0, dCamp)) * 0.32;

    if (uFlashIntensity > 0.001) {
      vec3 toBlast = uFireballPos - vWorldPos;
      float distanceBlast = length(toBlast);
      vec3 L = toBlast / max(0.001, distanceBlast);
      float ndl = clamp(dot(N, L) * 0.9 + 0.18, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, distanceBlast) / 4800.0, 1.45));
      light += uFireballColor * uFlashIntensity * ndl * atten * 3.2;
    }

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    vec3 fog = mix(uFogWest, uFogEast, smoothstep(-0.35, 0.85, viewDir.x));
    float fogAmount = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 22500.0, 1.48)), 0.0, 0.92);
    gl_FragColor = vec4(mix(vColor * light, fog, fogAmount), 1.0);
  }
`;

interface Agent {
  def: PersonDefinition;
  root: THREE.Group;
  body: THREE.Group;
  arms: [THREE.Group, THREE.Group];
  legs: [THREE.Group, THREE.Group];
  path: THREE.Vector2[];
  length: number;
  travel: number;
  offsetX: number;
  offsetZ: number;
  yaw: number;
  stride: number;
  manual: boolean;
  manualWalking: boolean;
  eyeHeight: number;
}

export interface PeopleSystem {
  group: THREE.Group;
  update: (
    blast: BlastState,
    wallTime: number,
    dt: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color
  ) => void;
  possess: (id: string) => boolean;
  release: (id: string) => void;
  moveControlled: (id: string, dx: number, dz: number, yaw: number, walking: boolean) => void;
  getEye: (id: string, out: THREE.Vector3) => THREE.Vector3 | null;
  getYaw: (id: string) => number;
  pick: (raycaster: THREE.Raycaster) => string | null;
  dispose: () => void;
}

export function createPeopleSystem(mapId: MapId = 'desert', initialYieldKt = YIELD_KT): PeopleSystem {
  const group = new THREE.Group();
  group.name = 'WalkingResidents';

  const uniforms = {
    uDawnProgress: { value: 0 },
    uFireballPos: { value: new THREE.Vector3(0, 120, 0) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uFogWest: { value: new THREE.Color(0x1f283a) },
    uFogEast: { value: new THREE.Color(0x6e4738) },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: PEOPLE_VERT,
    fragmentShader: PEOPLE_FRAG,
  });

  const agents: Agent[] = [];
  const byId = new Map<string, Agent>();
  const disposableGeos: THREE.BufferGeometry[] = [];

  const samplePath = (a: Agent, out: THREE.Vector2): number => {
    let rem = ((a.travel % a.length) + a.length) % a.length;
    for (let i = 0; i < a.path.length; i++) {
      const p = a.path[i];
      const next = a.path[(i + 1) % a.path.length];
      const segment = p.distanceTo(next);
      if (rem <= segment || i === a.path.length - 1) {
        const t = segment > 0.00001 ? rem / segment : 0;
        out.set(lerp(p.x, next.x, t) + a.offsetX, lerp(p.y, next.y, t) + a.offsetZ);
        return Math.atan2(-(next.x - p.x), -(next.y - p.y));
      }
      rem -= segment;
    }
    return 0;
  };

  // A two-way path is doubled so each resident walks back instead of teleporting
  // from the far endpoint to the start.
  for (let i = 0; i < DEFINITIONS.length; i++) {
    const def = DEFINITIONS[i];
    const path = def.path.map((p) => toWorld(def.area, p));
    if (path.length === 2) path.push(path[0].clone());
    let length = 0;
    for (let j = 0; j < path.length; j++) length += path[j].distanceTo(path[(j + 1) % path.length]);

    const root = new THREE.Group();
    root.name = `Person:${def.id}`;
    const body = new THREE.Group();
    root.add(body);

    const torsoVB = new VoxelBuilder(450716 + i * 11);
    const skin = i % 5 === 0 ? 0x976b52 : i % 4 === 0 ? 0xdeb18c : 0xc29775;
    const pants = i % 3 === 0 ? 0x3d4343 : i % 3 === 1 ? 0x4b4a40 : 0x3b4036;
    const darkCoat = new THREE.Color(def.coat).multiplyScalar(0.77).getHex();

    torsoVB.addCentered(0, 0.78, 0, 0.50, 0.30, 0.32, pants, 0.025);
    torsoVB.addCentered(0, 0.98, 0, 0.55, 0.54, 0.32, def.coat, 0.03);
    torsoVB.addCentered(0, 1.04, -0.175, 0.075, 0.43, 0.025, darkCoat, 0.015);
    torsoVB.addCentered(0, 1.48, 0, 0.23, 0.14, 0.24, skin, 0.02);
    torsoVB.addCentered(0, 1.59, 0, 0.29, 0.24, 0.26, skin, 0.02);
    // Small facial features face local -Z, the walking direction.
    torsoVB.addCentered(-0.085, 1.70, -0.145, 0.038, 0.04, 0.03, 0x252627, 0.01);
    torsoVB.addCentered(0.085, 1.70, -0.145, 0.038, 0.04, 0.03, 0x252627, 0.01);
    torsoVB.addCentered(0, 1.63, -0.155, 0.055, 0.07, 0.055, skin, 0.015);

    if (def.hat === 'wide' || def.hat === 'fedora') {
      const brim = def.hat === 'wide' ? 0.58 : 0.43;
      const hatCol = def.hat === 'wide' ? 0x8d7758 : 0x48443d;
      torsoVB.addCentered(0, 1.81, 0, brim, 0.08, brim, hatCol, 0.02);
      torsoVB.addCentered(0, 1.87, 0, 0.30, 0.15, 0.30, hatCol, 0.02);
      torsoVB.addCentered(0, 1.86, 0, 0.32, 0.035, 0.32, 0x34302b, 0.01);
    } else if (def.hat === 'cap') {
      torsoVB.addCentered(0, 1.80, 0, 0.32, 0.12, 0.31, 0x495044, 0.02);
      torsoVB.addCentered(0, 1.78, -0.23, 0.30, 0.045, 0.24, 0x40493f, 0.02);
    } else if (def.hat === 'helmet') {
      torsoVB.addCentered(0, 1.80, 0, 0.36, 0.16, 0.36, 0x525e4c, 0.02);
      torsoVB.addCentered(0, 1.79, 0, 0.44, 0.04, 0.43, 0x414b3b, 0.02);
    } else {
      torsoVB.addCentered(0, 1.80, 0.035, 0.29, 0.075, 0.28, 0x342d29, 0.02);
    }
    const torsoGeo = torsoVB.build();
    disposableGeos.push(torsoGeo);
    body.add(new THREE.Mesh(torsoGeo, material));

    const arms: [THREE.Group, THREE.Group] = [new THREE.Group(), new THREE.Group()];
    const legs: [THREE.Group, THREE.Group] = [new THREE.Group(), new THREE.Group()];

    for (let side = 0; side < 2; side++) {
      const sign = side === 0 ? -1 : 1;
      const armVB = new VoxelBuilder(450900 + i * 7 + side);
      armVB.addCentered(0, -0.48, 0, 0.21, 0.49, 0.24, def.coat, 0.03);
      armVB.addCentered(0, -0.68, -0.02, 0.18, 0.22, 0.19, skin, 0.02);
      const armGeo = armVB.build();
      disposableGeos.push(armGeo);
      arms[side].position.set(sign * 0.36, 1.41, 0);
      arms[side].add(new THREE.Mesh(armGeo, material));
      body.add(arms[side]);

      const legVB = new VoxelBuilder(451100 + i * 7 + side);
      legVB.addCentered(0, -0.61, 0, 0.20, 0.62, 0.23, pants, 0.03);
      legVB.addCentered(0, -0.80, -0.065, 0.25, 0.23, 0.34, 0x292b29, 0.02);
      const legGeo = legVB.build();
      disposableGeos.push(legGeo);
      legs[side].position.set(sign * 0.14, 0.79, 0);
      legs[side].add(new THREE.Mesh(legGeo, material));
      body.add(legs[side]);
    }

    group.add(root);
    const agent: Agent = {
      def,
      root,
      body,
      arms,
      legs,
      path,
      length: Math.max(0.01, length),
      travel: def.phase * length,
      offsetX: 0,
      offsetZ: 0,
      yaw: 0,
      stride: 0,
      manual: false,
      manualWalking: false,
      eyeHeight: 1.68,
    };
    agents.push(agent);
    byId.set(def.id, agent);
  }

  const routePoint = new THREE.Vector2();
  const tempPoint = new THREE.Vector3();

  const update = (
    blast: BlastState,
    wallTime: number,
    dt: number,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color
  ) => {
    uniforms.uDawnProgress.value = dawnProgress;
    uniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY * 0.9), 0);
    uniforms.uFireballColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    uniforms.uFlashIntensity.value = blast.flashIntensity;
    uniforms.uFogWest.value.copy(fogWest);
    uniforms.uFogEast.value.copy(fogEast);

    const ablateR = blast.detonated ? Math.max(blast.craterRadius, blast.earlyFireballRadius * 0.95) : 0;

    for (const a of agents) {
      const distGZ = Math.hypot(a.root.position.x, a.root.position.z);
      const shockArrival = getShockArrivalTime(distGZ, blast.yieldKt);
      const psi = getPeakOverpressurePsi(distGZ, blast.yieldKt);
      const shockDt = blast.t - shockArrival;
      const braceScale = clamp(psi / 1.8, 0.28, 1.0);
      const bracing =
        smoothstep(0, 0.20, shockDt) *
        (1 - smoothstep(1.25, 3.2 + braceScale * 1.4, shockDt)) *
        braceScale;
      const walkFactor = 1 - bracing * 0.94;

      if (!a.manual) {
        a.travel += dt * a.def.speed * walkFactor;
        const heading = samplePath(a, routePoint);
        a.root.position.set(
          routePoint.x,
          getTerrainHeight(routePoint.x, routePoint.y, mapId) + AREA_CENTERS[a.def.area].pad,
          routePoint.y
        );
        const diff = Math.atan2(Math.sin(heading - a.yaw), Math.cos(heading - a.yaw));
        a.yaw += diff * Math.min(1, dt * 5.5);
        a.root.visible = !(blast.detonated && distGZ < ablateR);
      } else {
        a.root.position.y =
          getTerrainHeight(a.root.position.x, a.root.position.z, mapId) + AREA_CENTERS[a.def.area].pad;
        a.root.visible = false;
      }
      a.root.rotation.y = a.yaw;

      const isWalking = a.manual ? a.manualWalking : walkFactor > 0.3;
      if (isWalking) a.stride += dt * (a.manual ? 9.4 : 7.6 * a.def.speed);
      const swing = isWalking ? Math.sin(a.stride) * 0.55 * walkFactor : 0;
      const bob = isWalking ? Math.abs(Math.sin(a.stride)) * 0.028 : 0;
      a.body.position.y = bob - bracing * 0.25;
      a.body.rotation.x = bracing * 0.24;
      a.arms[0].rotation.x = -swing - bracing * 0.34;
      a.arms[1].rotation.x = swing - bracing * 0.34;
      a.legs[0].rotation.x = swing * 0.92;
      a.legs[1].rotation.x = -swing * 0.92;
      a.legs[0].scale.y = 1 - bracing * 0.26;
      a.legs[1].scale.y = 1 - bracing * 0.26;

      // A tiny slow idle weight shift even when simulation playback is paused.
      if (!isWalking) a.body.rotation.z = Math.sin(wallTime * 1.3 + a.def.phase * 9) * 0.015;
      else a.body.rotation.z = Math.sin(a.stride * 0.5) * 0.028;
    }
  };

  // Place residents at their assigned locations before the first engine frame or menu selection.
  update(evaluateBlastState(-3, initialYieldKt), 0, 0, 0, uniforms.uFogWest.value, uniforms.uFogEast.value);

  const possess = (id: string): boolean => {
    const a = byId.get(id);
    if (!a) return false;
    a.manual = true;
    a.manualWalking = false;
    a.root.visible = false; // hide own head so the eye-level camera never clips through it
    return true;
  };

  const release = (id: string): void => {
    const a = byId.get(id);
    if (!a) return;
    // Continue walking from the last controlled position instead of teleporting.
    samplePath(a, routePoint);
    a.offsetX += a.root.position.x - routePoint.x;
    a.offsetZ += a.root.position.z - routePoint.y;
    a.manual = false;
    a.manualWalking = false;
    a.root.visible = true;
  };

  const moveControlled = (id: string, dx: number, dz: number, yaw: number, walking: boolean): void => {
    const a = byId.get(id);
    if (!a || !a.manual) return;
    a.yaw = yaw;
    a.manualWalking = walking;
    const nx = a.root.position.x + dx;
    const nz = a.root.position.z + dz;
    // Axis-by-axis collision lets the player naturally slide along building walls.
    if (canWalk(a.def.area, nx, a.root.position.z)) a.root.position.x = nx;
    if (canWalk(a.def.area, a.root.position.x, nz)) a.root.position.z = nz;
  };

  const getEye = (id: string, out: THREE.Vector3): THREE.Vector3 | null => {
    const a = byId.get(id);
    if (!a) return null;
    return out.set(a.root.position.x, a.root.position.y + a.eyeHeight + a.body.position.y, a.root.position.z);
  };

  const getYaw = (id: string): number => byId.get(id)?.yaw ?? 0;

  const pick = (raycaster: THREE.Raycaster): string | null => {
    let best: string | null = null;
    let bestDistance = Infinity;
    for (const a of agents) {
      if (a.manual || !a.root.visible) continue;
      tempPoint.set(a.root.position.x, a.root.position.y + 1.05, a.root.position.z);
      const forwardDist = tempPoint.sub(raycaster.ray.origin).dot(raycaster.ray.direction);
      if (forwardDist < 0 || forwardDist > 250) continue;
      const radius = clamp(forwardDist * 0.013, 0.64, 1.6);
      tempPoint.add(raycaster.ray.origin);
      if (raycaster.ray.distanceSqToPoint(tempPoint) < radius * radius && forwardDist < bestDistance) {
        best = a.def.id;
        bestDistance = forwardDist;
      }
    }
    return best;
  };

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    material.dispose();
  };

  return { group, update, possess, release, moveControlled, getEye, getYaw, pick, dispose };
}