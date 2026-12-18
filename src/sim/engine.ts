import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { TrinityAudio } from './audio';
import { DetonationSystem, createDetonationSystem } from './detonation';
import { EnvironmentSystem, createEnvironmentSystem } from './environment';
import { FireSystem, FireTelemetry, createFireSystem } from './fire';
import {
  BURST_HEIGHT_M,
  MAP_OPTIONS,
  MapId,
  NukeYieldId,
  RecCameraId,
  RecordingCameraDef,
  SITES,
  TIME_MAX,
  TIME_MIN,
  TimeScaleMode,
  VantageId,
  clamp,
  evaluateBlastState,
  getAutoTimeScale,
  getPeakOverpressurePsi,
  getRecordingCamerasForMap,
  getShockArrivalTime,
  getVantagePointsForMap,
  getYieldConfig,
  lerp,
  resolveRecordingCamera,
  smoothstep,
} from './physics';
import {
  CasualtySummary,
  PersonRuntimeState,
  PersonStatus,
  PeopleSystem,
  createPeopleSystem,
  getPeopleForMap,
} from './people';
import { CityFireSummaries, CitySystem, createCitySystem } from './city';
import { ColoradoTownsSystem, createColoradoTownsSystem } from './coloradoTowns';
import { HighwaySystem, createHighwaySystem } from './highway';
import {
  B29FlightOverride,
  StructuresSystem,
  createStructuresSystem,
  getB29OrbitPose,
} from './structures';
import { TerrainSystem, createTerrainSystem, getTerrainHeight } from './terrain';
import { TownSystem, createTownSystem } from './town';

const TRINITY_FILM_SHADER = {
  uniforms: {
    tDiffuse: { value: null },
    uExposure: { value: 1.05 },
    uFlashWhite: { value: 0.0 },
    uFlashTint: { value: new THREE.Color(0xdcebff) },
    uGrainTime: { value: 0.0 },
    uGrainAmount: { value: 0.026 },
    uVignette: { value: 0.26 },
    uShockWave: { value: 0.0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uExposure;
    uniform float uFlashWhite;
    uniform vec3 uFlashTint;
    uniform float uGrainTime;
    uniform float uGrainAmount;
    uniform float uVignette;
    uniform float uShockWave;
    varying vec2 vUv;

    // Narkowicz ACES Filmic tone mapping
    vec3 acesFilm(vec3 x) {
      const float a = 2.51;
      const float b = 0.03;
      const float c = 2.43;
      const float d = 0.59;
      const float e = 0.14;
      return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
    }

    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    void main() {
      vec2 uv = vUv;

      // Brief crisp optical chromatic/radial refraction pulse when shockwave slams over the lens
      vec3 hdr;
      if (uShockWave > 0.001) {
        vec2 centered = uv - 0.5;
        float ca = uShockWave * 0.0045;
        hdr.r = texture2D(tDiffuse, uv + centered * ca).r;
        hdr.g = texture2D(tDiffuse, uv).g;
        hdr.b = texture2D(tDiffuse, uv - centered * ca).b;
      } else {
        hdr = texture2D(tDiffuse, uv).rgb;
      }

      // Exposure adaptation + restrained transient detonation flash impulse
      hdr *= uExposure;
      vec3 mapped = acesFilm(hdr);
      mapped = mix(mapped, uFlashTint, clamp(uFlashWhite, 0.0, 0.56));

      // Delicate optical edge vignette (subtle Fastax lens feel)
      vec2 v = uv - 0.5;
      float vig = 1.0 - dot(v, v) * uVignette * 2.1;
      mapped *= clamp(vig, 0.45, 1.0);

      // Linear -> sRGB output encoding (guard pow against <= 0.0)
      mapped = pow(max(vec3(0.00001), clamp(mapped, 0.0, 1.0)), vec3(1.0 / 2.2));

      // Subtle luminance-weighted archival 1945 film grain applied post-gamma so blacks never speckle
      float g = (hash12(gl_FragCoord.xy + vec2(uGrainTime * 17.3, uGrainTime * 31.7)) - 0.5);
      float lum = dot(mapped, vec3(0.299, 0.587, 0.114));
      mapped = clamp(mapped + g * uGrainAmount * 0.65 * (0.45 + 0.55 * (1.0 - lum)), 0.0, 1.0);
      gl_FragColor = vec4(mapped, 1.0);
    }
  `,
};

const REC_CRT_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const REC_CRT_FRAG = /* glsl */ `
  uniform sampler2D tDiffuse;
  uniform vec2 uRes;
  uniform float uWallTime;
  uniform float uExposure;
  uniform float uStaticLevel;
  uniform float uSyncRoll;
  uniform float uMonochrome;
  uniform float uSignalLost;
  uniform float uEmpBurst;
  varying vec2 vUv;

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
  }

  void main() {
    vec2 uv = vUv;
    float tick = floor(uWallTime * 28.0);

    // Horizontal analog sync jitter & vertical roll tear during shockwave / EMP
    float lineIdx = floor(uv.y * uRes.y);
    float lineNoise = hash12(vec2(lineIdx, tick));
    float tear = (lineNoise - 0.5) * uSyncRoll * 0.11;
    float rollUvY = fract(uv.y + uSyncRoll * sin(uWallTime * 19.0) * 0.06);
    vec2 qUv = (floor(vec2(fract(uv.x + tear), rollUvY) * uRes) + 0.5) / uRes;

    vec3 col = vec3(0.0);
    if (uSignalLost < 0.5) {
      vec3 hdr = texture2D(tDiffuse, qUv).rgb * uExposure;
      col = acesFilm(hdr);
      col = pow(max(vec3(0.00001), clamp(col, 0.0, 1.0)), vec3(1.0 / 2.2));
      if (uMonochrome > 0.5) {
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        // Archival 1945 silver-gelatin contrast & subtle warm selenium tint
        lum = smoothstep(0.03, 0.96, pow(max(0.0001, lum), 0.92));
        col = vec3(lum * 0.98, lum * 0.96, lum * 0.90);
      }
      // Subtle EMP horizontal white bar flash
      if (uEmpBurst > 0.02) {
        float bar = smoothstep(0.65, 1.0, hash12(vec2(lineIdx * 0.5, tick * 1.7)));
        col = mix(col, vec3(0.95, 0.98, 1.0), bar * uEmpBurst * 0.72);
      }
    }

    // Coarse pixelized TV/CRT snow static & horizontal interference bands
    vec2 snowCell = floor(uv * uRes * 0.85);
    float snow = hash12(snowCell + vec2(tick * 13.7, tick * 29.3));
    float band = smoothstep(0.82, 1.0, hash12(vec2(floor(uv.y * 42.0), tick * 3.1)));
    float snowMix = clamp(uStaticLevel * (0.42 + 0.45 * band), 0.0, 1.0);
    vec3 snowCol = vec3(snow * 0.85 + band * 0.2);

    if (uSignalLost > 0.5) {
      col = vec3(snow * 0.72 + band * 0.24) * vec3(0.88, 0.92, 0.96);
    } else {
      col = mix(col, snowCol, snowMix * (0.35 + 0.65 * snow));
    }

    // CRT scanlines & subtle corner vignette
    float scan = 0.86 + 0.14 * sin(uv.y * uRes.y * 3.14159 * 2.0);
    vec2 v = uv - 0.5;
    float vig = clamp(1.0 - dot(v, v) * 0.78, 0.48, 1.0);
    col *= scan * vig;

    gl_FragColor = vec4(col, 1.0);
  }
`;

export interface HoveredPerson {
  id: string;
  name: string;
  status: PersonStatus;
  x: number;
  y: number;
}

export type FlightCamMode = 'chase' | 'cockpit';

export interface HudSnapshot {
  t: number;
  playing: boolean;
  timeScaleMode: TimeScaleMode;
  effectiveTimeScale: number;
  vantageId: VantageId;
  autoTrackEngaged: boolean;
  phaseLabel: string;
  phaseCode: string;
  detonated: boolean;

  // Live physical telemetry
  fireballRadiusM: number;
  temperatureK: number;
  shockRadiusM: number;
  shockMach: number;
  cloudTopM: number;
  cameraDistM: number;
  cameraArrivalS: number;
  cameraPeakPsi: number;
  shockHitCamera: boolean;
  shockImpactFlash: number; // 0..1 pulse when wave crosses camera
  cameraInsideFireball: boolean;

  possessedId: string | null;
  possessedName: string | null;
  possessedSite: string | null;
  possessedStatus: PersonStatus | null;
  possessedCause: string | null;
  hoveredPerson: HoveredPerson | null;
  casualties: CasualtySummary;
  peopleStates: Record<string, PersonRuntimeState>;
  fire: FireTelemetry;

  // Flyable B-29 aircraft state
  flightActive: boolean;
  flightCamMode: FlightCamMode;
  planeAltitudeM: number;
  planeSpeedMs: number;
  planeHeadingDeg: number;
  planeThrottlePct: number;
  planeBankDeg: number;

  // Archival low-resolution recording cameras
  activeRecCamId: RecCameraId | null;
  recSignalLost: boolean;
  recStaticLevel: number;
  pipEnabled: boolean;
  pipCamId: RecCameraId;
  pipSignalLost: boolean;

  mapId: MapId;
  mapLabel: string;
  yieldId: NukeYieldId;
  yieldKt: number;
  yieldName: string;
  yieldDisplay: string;

  muted: boolean;
}

interface CameraPreset {
  pos: THREE.Vector3;
  target: THREE.Vector3;
  fov: number;
  isAuto?: boolean;
}

function detectSoftwareGl(): boolean {
  try {
    const probe = document.createElement('canvas');
    const gl = (probe.getContext('webgl2') || probe.getContext('webgl')) as
      | WebGL2RenderingContext
      | WebGLRenderingContext
      | null;
    if (!gl) return false;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) ?? '') : '';
    const vendor = ext ? String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) ?? '') : '';
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /swiftshader|llvmpipe|softpipe|mesa offscreen|microsoft basic render/i.test(
      `${vendor} ${renderer}`
    );
  } catch {
    return false;
  }
}

export class TrinityEngine {
  private readonly isSoftwareGl: boolean;
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private composer: EffectComposer;
  private bloomPass: UnrealBloomPass;
  private filmPass: ShaderPass;

  private terrain: TerrainSystem;
  private structures: StructuresSystem;
  private town: TownSystem;
  private city: CitySystem;
  private highway: HighwaySystem;
  private coloradoTowns: ColoradoTownsSystem;
  private people: PeopleSystem;
  private fire: FireSystem;
  private detonation: DetonationSystem;
  private environment: EnvironmentSystem;
  private audio: TrinityAudio;

  private presets: Record<VantageId, CameraPreset>;
  private activeMapId: MapId = 'desert';
  private activeYieldId: NukeYieldId = 'trinity';
  private activeVantage: VantageId = 'auto';
  private autoTrackEngaged = true;
  private userHasInteracted = false;
  private possessedId: string | null = null;
  private returnView: {
    pos: THREE.Vector3;
    target: THREE.Vector3;
    fov: number;
    vantageId: VantageId;
    autoTrackEngaged: boolean;
  } | null = null;
  private lookYaw = 0;
  private lookPitch = 0;
  private lookDragging = false;
  private pointerDownAt: { x: number; y: number } | null = null;
  private lastLookX = 0;
  private lastLookY = 0;
  private hoveredPersonId: string | null = null;
  private hoverX = 0;
  private hoverY = 0;
  private readonly heldKeys = new Set<string>();
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();

  // Flyable B-29 state
  private flightActive = false;
  private flightCamMode: FlightCamMode = 'chase';
  private planePos = new THREE.Vector3(-9750, 5600, 9750);
  private planeYaw = 0;
  private planePitch = -0.015;
  private planeRoll = -0.14;
  private planeSpeed = 165;
  private planeThrottle = 0.65;
  private planeRollRate = 0;
  private planePitchRate = 0;
  private planeTurbulenceTimer = -1;
  private planeTurbulenceStrength = 0;
  private flightOrbitYaw = 0;
  private flightOrbitPitch = 0;
  private readonly _chaseCamPos = new THREE.Vector3();
  private readonly _chaseCamTarget = new THREE.Vector3();

  // Smooth short-hop camera transition
  private transition: {
    startPos: THREE.Vector3;
    endPos: THREE.Vector3;
    startTarget: THREE.Vector3;
    endTarget: THREE.Vector3;
    startFov: number;
    endFov: number;
    elapsed: number;
    duration: number;
  } | null = null;

  // Simulation clock
  private simTime = -3.0;
  private playing = false;
  private timeScaleMode: TimeScaleMode = 'auto';
  private wallTime = 0;
  private fireAnimTime = 0;
  private lastFrameMs = 0;
  private rafId = 0;
  private lastHudPushMs = 0;
  private disposed = false;

  // Transient optical flash impulse & smoothed auto-exposure
  private flashWhiteImpulse = 0;
  private smoothedExposure = 1.08;
  private prevSimTime = -3.0;
  private shockShakeTimer = -1;
  private shockShakeStrength = 0;
  private shockHitFlag = false;

  // Reusable scratch vectors
  private _shakeOffset = new THREE.Vector3();
  private _proj = new THREE.Vector3();
  private _desiredAutoPos = new THREE.Vector3();
  private _desiredAutoTarget = new THREE.Vector3();
  private _eyePos = new THREE.Vector3();
  private _lookDir = new THREE.Vector3();
  private _recPos = new THREE.Vector3();
  private _recDir = new THREE.Vector3();
  private _recTarget = new THREE.Vector3();
  private _planeFwd = new THREE.Vector3();
  private _planeUp = new THREE.Vector3();
  private _planeRight = new THREE.Vector3();
  private _camLookDir = new THREE.Vector3();
  private _planeQuat = new THREE.Quaternion();
  private _planeEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private _planeCamPos = new THREE.Vector3();
  private _planeCamTarget = new THREE.Vector3();
  private _b29Override: B29FlightOverride = {
    pos: new THREE.Vector3(),
    yaw: 0,
    pitch: 0,
    roll: 0,
    hideModel: false,
  };
  private readonly _cityFires: CityFireSummaries = {};
  private _onHudUpdate: (snap: HudSnapshot) => void;
  private _onFirstInteract?: () => void;

  // Low-res archival recording camera & CRT static subsystem
  private activeRecCamId: RecCameraId | null = null;
  private pipEnabled = false;
  private pipCamId: RecCameraId = 'fastax';
  private pipRect = { x: 0, y: 0, w: 0, h: 0 };
  private recCamera: THREE.PerspectiveCamera;
  private recRT: THREE.WebGLRenderTarget;
  private recPostScene: THREE.Scene;
  private recPostCamera: THREE.OrthographicCamera;
  private recQuadGeo: THREE.PlaneGeometry;
  private recQuadMat: THREE.ShaderMaterial;

  private width = 1;
  private height = 1;
  private lastPipRenderMs = -1000;
  private resizeObserver: ResizeObserver;

  constructor(
    container: HTMLElement,
    onHudUpdate: (snap: HudSnapshot) => void,
    onFirstInteract?: () => void
  ) {
    this.container = container;
    this._onHudUpdate = onHudUpdate;
    this._onFirstInteract = onFirstInteract;
    this.width = Math.max(1, container.clientWidth);
    this.height = Math.max(1, container.clientHeight);

    this.isSoftwareGl = detectSoftwareGl();

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
      stencil: false,
    });
    const maxDpr = this.isSoftwareGl ? 1 : 1.5;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    this.renderer.setSize(this.width, this.height);
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.touchAction = 'none';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a1120);

    this.camera = new THREE.PerspectiveCamera(42, this.width / this.height, 0.5, 520000);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.rotateSpeed = 0.72;
    this.controls.zoomSpeed = 1.05;
    this.controls.panSpeed = 0.85;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 260000;
    this.controls.maxPolarAngle = Math.PI * 0.88;

    this.controls.addEventListener('start', () => {
      this.audio.unlock();
      if (this.activeVantage === 'auto' && this.autoTrackEngaged) {
        this.autoTrackEngaged = false;
      }
      this.transition = null;
      this.markInteracted();
    });

    // Build all 3D world subsystems
    const initialYieldKt = getYieldConfig(this.activeYieldId).yieldKt;
    this.environment = createEnvironmentSystem(this.activeMapId);
    this.scene.add(this.environment.group);

    this.terrain = createTerrainSystem(this.activeMapId);
    this.scene.add(this.terrain.group);

    this.structures = createStructuresSystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.structures.group);

    this.town = createTownSystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.town.group);

    this.city = createCitySystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.city.group);

    this.highway = createHighwaySystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.highway.group);

    this.coloradoTowns = createColoradoTownsSystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.coloradoTowns.group);

    this.people = createPeopleSystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.people.group);

    this.fire = createFireSystem(this.activeMapId, initialYieldKt);
    this.scene.add(this.fire.group);

    this.detonation = createDetonationSystem(
      this.structures.guyWireAnchors,
      this.activeMapId,
      initialYieldKt
    );
    this.scene.add(this.detonation.group);

    this.audio = new TrinityAudio();

    this.renderer.domElement.addEventListener('pointerdown', this.onCanvasPointerDown);
    this.renderer.domElement.addEventListener('pointermove', this.onCanvasPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onCanvasPointerLeave);
    this.renderer.domElement.addEventListener('wheel', this.onCanvasWheel, { passive: false });
    window.addEventListener('pointerup', this.onCanvasPointerUp);
    window.addEventListener('pointercancel', this.onCanvasPointerUp);
    window.addEventListener('keydown', this.onFirstPersonKeyDown);
    window.addEventListener('keyup', this.onFirstPersonKeyUp);
    window.addEventListener('blur', this.onWindowBlur);

    // HDR Post-processing pipeline (capped DPR + safe MSAA capability check + half-res bloom)
    const dpr = this.renderer.getPixelRatio();
    const canMsaa =
      !this.isSoftwareGl &&
      this.renderer.capabilities.isWebGL2 &&
      (this.renderer.extensions.has('EXT_color_buffer_float') ||
        this.renderer.extensions.has('EXT_color_buffer_half_float'));
    const rt = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(this.width * dpr)),
      Math.max(1, Math.floor(this.height * dpr)),
      {
        type: THREE.HalfFloatType,
        samples: canMsaa ? Math.min(2, this.renderer.capabilities.maxSamples || 0) : 0,
      }
    );
    this.composer = new EffectComposer(this.renderer, rt);
    this.composer.setPixelRatio(dpr);
    this.composer.setSize(this.width, this.height);
    this.composer.addPass(new RenderPass(this.scene, this.camera));

    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(
        Math.max(1, Math.floor(this.width * 0.5)),
        Math.max(1, Math.floor(this.height * 0.5))
      ),
      0.24, // refined bloom strength (less glare)
      0.38, // tighter crisp optical radius
      1.48  // higher HDR threshold so only plasma/beacons bloom
    );
    this.bloomPass.enabled = !this.isSoftwareGl;
    this.composer.addPass(this.bloomPass);

    this.filmPass = new ShaderPass(TRINITY_FILM_SHADER);
    this.composer.addPass(this.filmPass);

    // Low-resolution archival recording camera render target & CRT static shader quad
    this.recCamera = new THREE.PerspectiveCamera(40, 16 / 9, 0.5, 520000);
    this.recRT = new THREE.WebGLRenderTarget(320, 180, {
      type: THREE.HalfFloatType,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
    });
    this.recPostScene = new THREE.Scene();
    this.recPostCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.recQuadGeo = new THREE.PlaneGeometry(2, 2);
    this.recQuadMat = new THREE.ShaderMaterial({
      vertexShader: REC_CRT_VERT,
      fragmentShader: REC_CRT_FRAG,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        tDiffuse: { value: this.recRT.texture },
        uRes: { value: new THREE.Vector2(320, 180) },
        uWallTime: { value: 0 },
        uExposure: { value: 1.05 },
        uStaticLevel: { value: 0.16 },
        uSyncRoll: { value: 0 },
        uMonochrome: { value: 1.0 },
        uSignalLost: { value: 0.0 },
        uEmpBurst: { value: 0.0 },
      },
    });
    const recQuad = new THREE.Mesh(this.recQuadGeo, this.recQuadMat);
    recQuad.frustumCulled = false;
    this.recPostScene.add(recQuad);

    this.presets = this.buildPresets();

    // Apply opening hero shot immediately
    this.applyPreset('auto', true);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.lastFrameMs = performance.now();
    this.pushHud(true);
    this.loop(this.lastFrameMs);
  }

  private buildPresets(): Record<VantageId, CameraPreset> {
    const gzY = getTerrainHeight(0, 0, this.activeMapId);
    const jY = getTerrainHeight(SITES.jumbo.x, SITES.jumbo.z, this.activeMapId);
    const sY = getTerrainHeight(SITES.sheds.x, SITES.sheds.z, this.activeMapId);
    const rY = getTerrainHeight(SITES.ranch.x, SITES.ranch.z, this.activeMapId);
    const bY = getTerrainHeight(SITES.s10000.x, SITES.s10000.z, this.activeMapId);
    const wY = getTerrainHeight(SITES.town.x, SITES.town.z, this.activeMapId);
    const hY = getTerrainHeight(SITES.highway4k.x, SITES.highway4k.z, this.activeMapId);
    const stY = getTerrainHeight(SITES.co_starkville.x, SITES.co_starkville.z, this.activeMapId);
    const saY = getTerrainHeight(SITES.co_salida.x, SITES.co_salida.z, this.activeMapId);
    const siY = getTerrainHeight(SITES.co_silverton.x, SITES.co_silverton.z, this.activeMapId);
    const trY = getTerrainHeight(SITES.co_trinidad.x, SITES.co_trinidad.z, this.activeMapId);

    const brY = getTerrainHeight(-210, 34, this.activeMapId);
    const cPlY = gzY;
    const cDtY = getTerrainHeight(365, -420, this.activeMapId);
    const cPkY = getTerrainHeight(520, 520, this.activeMapId);
    const cStY = getTerrainHeight(-748, 985, this.activeMapId);
    const cMtY = getTerrainHeight(1200, -720, this.activeMapId);
    const cInY = getTerrainHeight(1640, 1520, this.activeMapId);
    const cBrY = getTerrainHeight(-1635, 44, this.activeMapId);
    const cApY = getTerrainHeight(3050, -2420, this.activeMapId);
    const cSeY = getTerrainHeight(4740, 120, this.activeMapId);
    const cSwY = getTerrainHeight(-4680, 480, this.activeMapId);
    const cSnY = getTerrainHeight(140, -4760, this.activeMapId);
    const cSsY = getTerrainHeight(-140, 4760, this.activeMapId);
    const cSkY = getTerrainHeight(-4850, 4850, this.activeMapId);
    const cChY = getTerrainHeight(-2250, 2250, this.activeMapId);

    return {
      auto: {
        pos: new THREE.Vector3(-82, gzY + 13.5, 98),
        target: new THREE.Vector3(0, gzY + 16.5, 0),
        fov: 42,
        isAuto: true,
      },
      tower: {
        pos: new THREE.Vector3(-68, gzY + 10.0, 108),
        target: new THREE.Vector3(0, gzY + 15.5, 0),
        fov: 44,
      },
      jumbo: {
        pos: new THREE.Vector3(SITES.jumbo.x - 30, jY + 8.5, SITES.jumbo.z - 14),
        target: new THREE.Vector3(SITES.jumbo.x + 10, jY + 11.8, SITES.jumbo.z + 16),
        fov: 42,
      },
      sheds: {
        pos: new THREE.Vector3(SITES.sheds.x + 34, sY + 9.0, SITES.sheds.z + 16),
        target: new THREE.Vector3(SITES.sheds.x - 8, sY + 12.2, SITES.sheds.z - 18),
        fov: 42,
      },
      town: {
        pos: new THREE.Vector3(SITES.town.x + 34, wY + 8.2, SITES.town.z - 34),
        target: new THREE.Vector3(SITES.town.x - 21, wY + 15.0, SITES.town.z + 21),
        fov: 44,
      },
      ranch: {
        pos: new THREE.Vector3(SITES.ranch.x + 30, rY + 9.5, SITES.ranch.z + 30),
        target: new THREE.Vector3(SITES.ranch.x - 4, rY + 13.8, SITES.ranch.z - 22),
        fov: 40,
      },
      valley_bridge: {
        pos: new THREE.Vector3(-210, brY + 11.0, 34),
        target: new THREE.Vector3(-295, brY + 16.0, 4),
        fov: 46,
      },
      city_plaza: {
        pos: new THREE.Vector3(-84, cPlY + 12.0, 116),
        target: new THREE.Vector3(0, cPlY + 22.0, 0),
        fov: 48,
      },
      city_downtown: {
        pos: new THREE.Vector3(365, cDtY + 28.0, -420),
        target: new THREE.Vector3(0, cPlY + 42.0, 0),
        fov: 50,
      },
      city_park: {
        pos: new THREE.Vector3(520, cPkY + 18.0, 520),
        target: new THREE.Vector3(80, cPlY + 48.0, 40),
        fov: 48,
      },
      city_stadium: {
        pos: new THREE.Vector3(-748, cStY + 38.0, 985),
        target: new THREE.Vector3(-200, cPlY + 52.0, 240),
        fov: 48,
      },
      city_midtown: {
        pos: new THREE.Vector3(1200, cMtY + 22.0, -720),
        target: new THREE.Vector3(120, cPlY + 58.0, -80),
        fov: 48,
      },
      city_industrial: {
        pos: new THREE.Vector3(1640, cInY + 38.0, 1520),
        target: new THREE.Vector3(750, cPlY + 65.0, 720),
        fov: 48,
      },
      city_bridge: {
        pos: new THREE.Vector3(-1635, cBrY + 16.0, 44),
        target: new THREE.Vector3(-350, cPlY + 55.0, 0),
        fov: 48,
      },
      city_airport: {
        pos: new THREE.Vector3(3050, cApY + 46.0, -2420),
        target: new THREE.Vector3(1400, cPlY + 65.0, -1100),
        fov: 46,
      },
      city_suburbs_e: {
        pos: new THREE.Vector3(4740, cSeY + 18.0, 120),
        target: new THREE.Vector3(1800, cPlY + 75.0, 20),
        fov: 48,
      },
      city_suburbs_w: {
        pos: new THREE.Vector3(-4680, cSwY + 18.0, 480),
        target: new THREE.Vector3(-1400, cPlY + 75.0, 80),
        fov: 48,
      },
      city_suburbs_n: {
        pos: new THREE.Vector3(140, cSnY + 18.0, -4760),
        target: new THREE.Vector3(0, cPlY + 80.0, -1400),
        fov: 48,
      },
      city_suburbs_s: {
        pos: new THREE.Vector3(-140, cSsY + 18.0, 4760),
        target: new THREE.Vector3(0, cPlY + 80.0, 1400),
        fov: 48,
      },
      city_skyline: {
        pos: new THREE.Vector3(-4850, cSkY + 410.0, 4850),
        target: new THREE.Vector3(0, cPlY + 90.0, 0),
        fov: 40,
      },
      city_chopper: {
        pos: new THREE.Vector3(-2250, cChY + 410.0, 2250),
        target: new THREE.Vector3(0, cPlY + 95.0, 0),
        fov: 44,
      },
      highway4k: {
        pos: new THREE.Vector3(-4024, hY + 9.5, -135),
        target: new THREE.Vector3(-3955, hY + 16, 15),
        fov: 50,
      },
      s10000: {
        pos: new THREE.Vector3(SITES.s10000.x + 7.2, bY + 6.4, SITES.s10000.z + 3.0),
        target: new THREE.Vector3(SITES.s10000.x + 3.6, bY + 10.2, SITES.s10000.z - 42.0),
        fov: 46,
      },
      aerial: {
        pos: new THREE.Vector3(-9750, 5600, 9750),
        target: new THREE.Vector3(0, 450, 0),
        fov: 46,
      },
      co_starkville: {
        pos: new THREE.Vector3(SITES.co_starkville.x - 75, stY + 13, SITES.co_starkville.z - 60),
        target: new THREE.Vector3(SITES.co_starkville.x + 70, stY + 14, SITES.co_starkville.z + 120),
        fov: 46,
      },
      co_salida: {
        pos: new THREE.Vector3(SITES.co_salida.x - 75, saY + 13, SITES.co_salida.z + 65),
        target: new THREE.Vector3(SITES.co_salida.x + 70, saY + 14, SITES.co_salida.z - 125),
        fov: 46,
      },
      co_silverton: {
        pos: new THREE.Vector3(SITES.co_silverton.x - 75, siY + 13, SITES.co_silverton.z - 60),
        target: new THREE.Vector3(SITES.co_silverton.x + 75, siY + 14, SITES.co_silverton.z + 125),
        fov: 46,
      },
      co_trinidad: {
        pos: new THREE.Vector3(SITES.co_trinidad.x - 75, trY + 13, SITES.co_trinidad.z - 60),
        target: new THREE.Vector3(SITES.co_trinidad.x + 75, trY + 14, SITES.co_trinidad.z + 125),
        fov: 46,
      },
    };
  }

  private markInteracted(): void {
    if (!this.userHasInteracted) {
      this.userHasInteracted = true;
      this._onFirstInteract?.();
    }
  }

  private handleResize(): void {
    if (this.disposed) return;
    this.width = Math.max(1, this.container.clientWidth);
    this.height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();
    const maxDpr = this.isSoftwareGl ? 1 : 1.5;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(this.width, this.height);
    this.composer.setPixelRatio(dpr);
    this.composer.setSize(this.width, this.height);
    this.bloomPass.resolution.set(
      Math.max(1, Math.floor(this.width * 0.5)),
      Math.max(1, Math.floor(this.height * 0.5))
    );
  }

  private pickPersonAt(clientX: number, clientY: number): string | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width;
    const y = (clientY - rect.top) / rect.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return null;
    this.pointerNdc.set(x * 2 - 1, 1 - y * 2);
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    return this.people.pick(this.raycaster);
  }

  private onCanvasPointerDown = (event: PointerEvent): void => {
    if (event.button !== 0 && event.pointerType === 'mouse') return;
    this.pointerDownAt = { x: event.clientX, y: event.clientY };
    if (this.possessedId || this.flightActive) {
      this.lookDragging = true;
      this.lastLookX = event.clientX;
      this.lastLookY = event.clientY;
      this.renderer.domElement.setPointerCapture(event.pointerId);
    }
  };

  private onCanvasPointerMove = (event: PointerEvent): void => {
    if (this.flightActive) {
      if (!this.lookDragging) return;
      const dx = event.clientX - this.lastLookX;
      const dy = event.clientY - this.lastLookY;
      // Mouse drag strictly orbits/looks camera without steering the aircraft
      this.flightOrbitYaw -= dx * 0.0042;
      this.flightOrbitPitch = clamp(this.flightOrbitPitch + dy * 0.0032, -1.25, 1.25);
      this.lastLookX = event.clientX;
      this.lastLookY = event.clientY;
      return;
    }
    if (this.possessedId) {
      if (!this.lookDragging) return;
      this.lookYaw -= (event.clientX - this.lastLookX) * 0.0031;
      this.lookPitch = clamp(this.lookPitch - (event.clientY - this.lastLookY) * 0.0027, -1.32, 1.32);
      this.lastLookX = event.clientX;
      this.lastLookY = event.clientY;
      return;
    }
    if (this.pointerDownAt) return;
    const id = this.pickPersonAt(event.clientX, event.clientY);
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.hoverX = ((event.clientX - rect.left) / rect.width) * 100;
    this.hoverY = ((event.clientY - rect.top) / rect.height) * 100;
    this.renderer.domElement.style.cursor = id ? 'pointer' : 'grab';
    if (id !== this.hoveredPersonId) {
      this.hoveredPersonId = id;
      this.pushHud(true);
    }
  };

  private onCanvasWheel = (event: WheelEvent): void => {
    if (!this.flightActive) return;
    event.preventDefault();
    this.planeThrottle = clamp(this.planeThrottle - event.deltaY * 0.00075, 0.1, 1.0);
  };

  private onCanvasPointerLeave = (): void => {
    if (this.possessedId || this.flightActive || !this.hoveredPersonId) return;
    this.hoveredPersonId = null;
    this.renderer.domElement.style.cursor = 'grab';
    this.pushHud(true);
  };

  private onCanvasPointerUp = (event: PointerEvent): void => {
    if (this.lookDragging) {
      this.lookDragging = false;
      if (this.renderer.domElement.hasPointerCapture(event.pointerId)) {
        this.renderer.domElement.releasePointerCapture(event.pointerId);
      }
      this.pointerDownAt = null;
      return;
    }
    const down = this.pointerDownAt;
    this.pointerDownAt = null;
    if (
      !down ||
      this.possessedId ||
      this.flightActive ||
      Math.hypot(event.clientX - down.x, event.clientY - down.y) > 6
    ) {
      return;
    }
    const id = this.pickPersonAt(event.clientX, event.clientY);
    if (id) this.possessPerson(id);
  };

  private onFirstPersonKeyDown = (event: KeyboardEvent): void => {
    if (!this.possessedId && !this.flightActive) return;
    if (event.code === 'Escape') {
      event.preventDefault();
      if (this.flightActive) this.exitFlight();
      else this.releasePerson();
      return;
    }
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return;
    if (this.flightActive && event.code === 'KeyV' && !event.repeat) {
      event.preventDefault();
      this.toggleFlightCameraMode();
      return;
    }
    if (
      [
        'KeyW',
        'KeyA',
        'KeyS',
        'KeyD',
        'KeyQ',
        'KeyE',
        'ShiftLeft',
        'ShiftRight',
        'ArrowUp',
        'ArrowDown',
        'ArrowLeft',
        'ArrowRight',
        'Equal',
        'Minus',
      ].includes(event.code)
    ) {
      event.preventDefault();
      this.heldKeys.add(event.code);
    }
  };

  private onFirstPersonKeyUp = (event: KeyboardEvent): void => {
    this.heldKeys.delete(event.code);
  };

  private onWindowBlur = (): void => {
    this.heldKeys.clear();
    this.lookDragging = false;
    this.pointerDownAt = null;
  };

  public setMovementInput(code: string, pressed: boolean): void {
    if (!this.possessedId && !this.flightActive) return;
    if (pressed) this.heldKeys.add(code);
    else this.heldKeys.delete(code);
  }

  public isPossessing(): boolean {
    return this.possessedId !== null;
  }

  public isFlying(): boolean {
    return this.flightActive;
  }

  public toggleFlight(): void {
    if (this.flightActive) this.exitFlight(true);
    else this.startFlight();
  }

  public toggleFlightCameraMode(): void {
    if (!this.flightActive) return;
    this.flightCamMode = this.flightCamMode === 'chase' ? 'cockpit' : 'chase';
    this.flightOrbitYaw = 0;
    this.flightOrbitPitch = 0;
    this.camera.fov = this.flightCamMode === 'cockpit' ? 68 : 56;
    this.camera.updateProjectionMatrix();
    this.updateFlightCamera(1.0);
    this.pushHud(true);
  }

  public startFlight(): void {
    if (this.flightActive) return;
    this.audio.unlock();
    this.markInteracted();
    if (this.possessedId) this.releasePerson(false);
    this.activeRecCamId = null;
    if (!this.returnView) {
      this.returnView = {
        pos: this.camera.position.clone().sub(this._shakeOffset),
        target: this.controls.target.clone().sub(this._shakeOffset),
        fov: this.camera.fov,
        vantageId: this.activeVantage,
        autoTrackEngaged: this.autoTrackEngaged,
      };
    }

    const yieldKt = getYieldConfig(this.activeYieldId).yieldKt;
    getB29OrbitPose(0, this.simTime, yieldKt, this.planePos, this._planeFwd);
    this.planeYaw = Math.atan2(this._planeFwd.x, this._planeFwd.z);
    this.planePitch = -0.015;
    this.planeRoll = -0.14;
    this.planeSpeed = 165;
    this.planeThrottle = 0.65;
    this.planeRollRate = 0;
    this.planePitchRate = 0;
    this.planeTurbulenceTimer = -1;
    this.planeTurbulenceStrength = 0;
    this.flightOrbitYaw = 0;
    this.flightOrbitPitch = 0;

    this.flightActive = true;
    this.flightCamMode = 'chase';
    this.hoveredPersonId = null;
    this.transition = null;
    this.heldKeys.clear();
    this.controls.enabled = false;
    this._shakeOffset.set(0, 0, 0);
    this.renderer.domElement.style.cursor = 'crosshair';
    this.camera.fov = 52;
    this.camera.updateProjectionMatrix();
    this._chaseCamPos.set(0, 0, 0);
    this.updateFlightCamera(1.0);

    const arrival = getShockArrivalTime(this.getCameraDistFromGZ(), yieldKt);
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);
    this.pushHud(true);
  }

  public exitFlight(restoreView = true): void {
    if (!this.flightActive) return;
    this.flightActive = false;
    this.lookDragging = false;
    this.heldKeys.clear();
    this.controls.enabled = true;
    this.renderer.domElement.style.cursor = 'grab';
    this._shakeOffset.set(0, 0, 0);

    if (restoreView && this.returnView) {
      this.camera.position.copy(this.returnView.pos);
      this.controls.target.copy(this.returnView.target);
      this.camera.fov = this.returnView.fov;
      this.activeVantage = this.returnView.vantageId;
      this.autoTrackEngaged = this.returnView.autoTrackEngaged;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    }
    this.returnView = null;
    const arrival = getShockArrivalTime(
      this.getCameraDistFromGZ(),
      getYieldConfig(this.activeYieldId).yieldKt
    );
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);
    this.pushHud(true);
  }

  private stepFlightPhysics(rawDt: number): void {
    const pitchInput =
      Number(this.heldKeys.has('KeyW') || this.heldKeys.has('ArrowUp')) -
      Number(this.heldKeys.has('KeyS') || this.heldKeys.has('ArrowDown'));
    const bankInput =
      Number(this.heldKeys.has('KeyD') || this.heldKeys.has('ArrowRight')) -
      Number(this.heldKeys.has('KeyA') || this.heldKeys.has('ArrowLeft'));
    const throttleInput =
      Number(this.heldKeys.has('KeyE') || this.heldKeys.has('Equal')) -
      Number(this.heldKeys.has('KeyQ') || this.heldKeys.has('Minus'));
    const boosting = this.heldKeys.has('ShiftLeft') || this.heldKeys.has('ShiftRight');

    if (throttleInput !== 0) {
      this.planeThrottle = clamp(this.planeThrottle + throttleInput * 0.48 * rawDt, 0.1, 1.0);
    }

    // Engine thrust vs quadratic aerodynamic drag & gravity climb/dive energy exchange
    const effectiveThrottle = boosting ? 1.75 : this.planeThrottle;
    const altDensity = Math.exp(-Math.max(0, this.planePos.y) / 16000);
    const kDrag = 0.00052 * (0.45 + 0.55 * altDensity);
    const maxThrustAccel = 28.5; // ~165 m/s cruise at 65% throttle, ~235 m/s at 100%, ~410+ m/s WEP
    const thrustAccel = effectiveThrottle * maxThrustAccel;
    const dragAccel = kDrag * this.planeSpeed * this.planeSpeed;
    const gravityAccel = -9.81 * Math.sin(this.planePitch);
    const netAccel = thrustAccel - dragAccel + gravityAccel;
    this.planeSpeed = clamp(this.planeSpeed + netAccel * rawDt, 52, 680);

    // Aerodynamic control authority scales gently with airspeed
    const controlAuth = clamp(this.planeSpeed / 145, 0.45, 1.35);

    // Smooth aileron roll inertia + gentle natural dihedral stability when neutral
    const targetRollRate = bankInput * 1.15 * controlAuth;
    this.planeRollRate = lerp(this.planeRollRate, targetRollRate, 1 - Math.exp(-rawDt * 6.5));
    this.planeRoll = clamp(this.planeRoll + this.planeRollRate * rawDt, -1.18, 1.18);
    if (bankInput === 0) {
      // Heavy bomber gently levels wings slowly when A/D controls are released
      this.planeRoll *= Math.exp(-rawDt * 0.24);
    }

    // Smooth elevator pitch + stall nose-drop protection below 74 m/s
    const stallDrop = this.planeSpeed < 74 ? -((74 - this.planeSpeed) / 22) * 0.35 : 0;
    const targetPitchRate = pitchInput * 0.68 * controlAuth + stallDrop;
    this.planePitchRate = lerp(this.planePitchRate, targetPitchRate, 1 - Math.exp(-rawDt * 7.2));
    this.planePitch = clamp(this.planePitch + this.planePitchRate * rawDt, -0.98, 0.98);

    // Coordinated bank-to-turn physics: tilted lift vector curves heading naturally
    // (roll < 0 = left wing down -> positive yaw = left turn)
    const bankTurn =
      -(9.81 * Math.tan(clamp(this.planeRoll, -1.08, 1.08))) / Math.max(70, this.planeSpeed);
    this.planeYaw += bankTurn * 2.55 * rawDt;

    // Shockwave turbulence buffeting when blast wave strikes aircraft
    let turbRoll = 0;
    let turbPitch = 0;
    if (this.planeTurbulenceTimer >= 0) {
      this.planeTurbulenceTimer += rawDt;
      const env = Math.exp(-this.planeTurbulenceTimer * 1.45) * this.planeTurbulenceStrength;
      if (env > 0.005) {
        turbRoll = Math.sin(this.planeTurbulenceTimer * 17.0) * env * 0.38;
        turbPitch = Math.cos(this.planeTurbulenceTimer * 13.0) * env * 0.16;
      } else {
        this.planeTurbulenceTimer = -1;
      }
    }

    const effPitch = clamp(this.planePitch + turbPitch, -1.05, 1.05);
    const cosP = Math.cos(effPitch);
    this._planeFwd.set(Math.sin(this.planeYaw) * cosP, Math.sin(effPitch), Math.cos(this.planeYaw) * cosP);
    this.planePos.addScaledVector(this._planeFwd, this.planeSpeed * rawDt);

    // Store transient turbulence visibly in roll for HUD & model rendering
    this.planeRoll = clamp(this.planeRoll + turbRoll * rawDt * 4.0, -1.24, 1.24);

    // Keep within 270 km world bounds and above terrain floor
    this.planePos.x = clamp(this.planePos.x, -126000, 126000);
    this.planePos.z = clamp(this.planePos.z, -126000, 126000);
    this.planePos.y = Math.min(this.planePos.y, 92000);

    const gnd = getTerrainHeight(this.planePos.x, this.planePos.z, this.activeMapId);
    const minAlt = gnd + 16.0;
    if (this.planePos.y < minAlt) {
      this.planePos.y = minAlt;
      if (this.planePitch < 0) {
        this.planePitch *= Math.exp(-rawDt * 10);
      }
    }
  }

  private updateFlightCamera(snapBlend = 0.24): void {
    const cosP = Math.cos(this.planePitch);
    this._planeFwd.set(
      Math.sin(this.planeYaw) * cosP,
      Math.sin(this.planePitch),
      Math.cos(this.planeYaw) * cosP
    );
    this._planeEuler.set(-this.planePitch, this.planeYaw, this.planeRoll, 'YXZ');
    this._planeQuat.setFromEuler(this._planeEuler);
    this._planeUp.set(0, 1, 0).applyQuaternion(this._planeQuat);
    // Blend world up and aircraft up for smooth horizon clarity
    this._planeUp.lerp(THREE.Object3D.DEFAULT_UP, 0.68).normalize();
    this._planeRight.crossVectors(this._planeFwd, this._planeUp).normalize();

    if (this.flightCamMode === 'cockpit') {
      const cosY = Math.cos(this.flightOrbitYaw);
      const sinY = Math.sin(this.flightOrbitYaw);
      const cosV = Math.cos(this.flightOrbitPitch);
      const sinV = Math.sin(this.flightOrbitPitch);
      this._camLookDir
        .set(0, 0, 0)
        .addScaledVector(this._planeFwd, cosY * cosV)
        .addScaledVector(this._planeRight, -sinY * cosV)
        .addScaledVector(this._planeUp, -sinV)
        .normalize();
      this._planeCamPos
        .copy(this.planePos)
        .addScaledVector(this._planeFwd, 15.6)
        .addScaledVector(this._planeUp, 1.15);
      this._planeCamTarget.copy(this._planeCamPos).addScaledVector(this._camLookDir, 220);
    } else {
      // Orbitable standoff chase camera controlled independently via mouse drag
      const dist = 78;
      const az = this.planeYaw + Math.PI + this.flightOrbitYaw;
      const el = clamp(0.24 + this.flightOrbitPitch, -0.55, 1.25);
      const horizDist = Math.cos(el) * dist;
      const vertDist = Math.sin(el) * dist;
      this._planeCamPos.set(
        this.planePos.x + Math.sin(az) * horizDist,
        this.planePos.y + vertDist,
        this.planePos.z + Math.cos(az) * horizDist
      );
      this._planeCamTarget
        .copy(this.planePos)
        .addScaledVector(this._planeFwd, 24 * Math.cos(this.flightOrbitYaw))
        .addScaledVector(this._planeUp, 3.0);
    }

    const gnd = getTerrainHeight(this._planeCamPos.x, this._planeCamPos.z, this.activeMapId);
    if (this._planeCamPos.y < gnd + 3.5) {
      this._planeCamPos.y = gnd + 3.5;
    }

    if (this.flightCamMode === 'chase' && snapBlend < 0.99 && this._chaseCamPos.lengthSq() > 1) {
      this._chaseCamPos.lerp(this._planeCamPos, snapBlend);
      this._chaseCamTarget.lerp(this._planeCamTarget, snapBlend);
      this.camera.position.copy(this._chaseCamPos);
      this.controls.target.copy(this._chaseCamTarget);
      this.camera.lookAt(this._chaseCamTarget);
    } else {
      this._chaseCamPos.copy(this._planeCamPos);
      this._chaseCamTarget.copy(this._planeCamTarget);
      this.camera.position.copy(this._planeCamPos);
      this.controls.target.copy(this._planeCamTarget);
      this.camera.lookAt(this._planeCamTarget);
    }
  }

  public possessNearestPerson(): void {
    if (this.hoveredPersonId) {
      this.possessPerson(this.hoveredPersonId);
      return;
    }
    const activePeople = getPeopleForMap(this.activeMapId);
    const fallbackId = this.activeMapId === 'city' ? 'city-newsstand' : 'town-messenger';
    let nearest = activePeople[0]?.id ?? fallbackId;
    let distance = Infinity;
    for (const person of activePeople) {
      const eye = this.people.getEye(person.id, this._eyePos);
      if (!eye) continue;
      const d = eye.distanceToSquared(this.camera.position);
      if (d < distance) {
        distance = d;
        nearest = person.id;
      }
    }
    // The shortcut jumps to the civic center when no resident is close to the camera.
    this.possessPerson(distance > 350 * 350 ? fallbackId : nearest);
  }

  public possessPerson(id: string): void {
    if (this.possessedId === id) return;
    if (this.flightActive) this.exitFlight(false);
    if (!this.returnView) {
      this.returnView = {
        pos: this.camera.position.clone().sub(this._shakeOffset),
        target: this.controls.target.clone().sub(this._shakeOffset),
        fov: this.camera.fov,
        vantageId: this.activeVantage,
        autoTrackEngaged: this.autoTrackEngaged,
      };
    }
    if (this.possessedId) this.people.release(this.possessedId);
    if (!this.people.possess(id)) return;

    this.audio.unlock();
    this.markInteracted();
    this.possessedId = id;
    this.hoveredPersonId = null;
    this.transition = null;
    this.heldKeys.clear();
    this.controls.enabled = false;
    this.lookYaw = this.people.getYaw(id);
    this.lookPitch = -0.025;
    this._shakeOffset.set(0, 0, 0);
    this.renderer.domElement.style.cursor = 'crosshair';
    this.camera.fov = 72;
    this.camera.updateProjectionMatrix();
    this.updateFirstPersonCamera();

    const arrival = getShockArrivalTime(
      this.getCameraDistFromGZ(),
      getYieldConfig(this.activeYieldId).yieldKt
    );
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);
    this.pushHud(true);
  }

  public releasePerson(restoreView = true): void {
    if (!this.possessedId) return;
    this.people.release(this.possessedId);
    this.possessedId = null;
    this.lookDragging = false;
    this.heldKeys.clear();
    this.controls.enabled = true;
    this.renderer.domElement.style.cursor = 'grab';
    this._shakeOffset.set(0, 0, 0);

    if (restoreView && this.returnView) {
      this.camera.position.copy(this.returnView.pos);
      this.controls.target.copy(this.returnView.target);
      this.camera.fov = this.returnView.fov;
      this.activeVantage = this.returnView.vantageId;
      this.autoTrackEngaged = this.returnView.autoTrackEngaged;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    }
    this.returnView = null;
    const arrival = getShockArrivalTime(
      this.getCameraDistFromGZ(),
      getYieldConfig(this.activeYieldId).yieldKt
    );
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);
    this.pushHud(true);
  }

  private updateFirstPersonCamera(): void {
    if (!this.possessedId || !this.people.getEye(this.possessedId, this._eyePos)) return;
    const flat = Math.cos(this.lookPitch);
    this._lookDir.set(
      -Math.sin(this.lookYaw) * flat,
      Math.sin(this.lookPitch),
      -Math.cos(this.lookYaw) * flat
    );
    this.camera.position.copy(this._eyePos);
    this.controls.target.copy(this._eyePos).addScaledVector(this._lookDir, 12);
    this.camera.lookAt(this.controls.target);
  }

  public togglePlay(): void {
    this.audio.unlock();
    this.markInteracted();
    if (!this.playing && this.simTime >= TIME_MAX - 0.1) {
      this.setTime(-3.0);
    }
    this.playing = !this.playing;
    if (this.playing) {
      const dist = this.getCameraDistFromGZ();
      this.audio.resetTriggers(
        this.simTime,
        getShockArrivalTime(dist, getYieldConfig(this.activeYieldId).yieldKt)
      );
    }
    this.pushHud(true);
  }

  public setPlaying(p: boolean): void {
    this.audio.unlock();
    this.playing = p;
    if (p) {
      const dist = this.getCameraDistFromGZ();
      this.audio.resetTriggers(
        this.simTime,
        getShockArrivalTime(dist, getYieldConfig(this.activeYieldId).yieldKt)
      );
    }
    this.pushHud(true);
  }

  public setTime(t: number): void {
    this.audio.unlock();
    this.markInteracted();
    this.simTime = clamp(t, TIME_MIN, TIME_MAX);
    this.prevSimTime = this.simTime;
    this.flashWhiteImpulse = 0; // Never blind user while manually scrubbing
    this.shockShakeTimer = -1;
    const dist = this.getCameraDistFromGZ();
    const arrival = getShockArrivalTime(dist, getYieldConfig(this.activeYieldId).yieldKt);
    this.shockHitFlag = this.simTime >= arrival;
    this.audio.resetTriggers(this.simTime, arrival);

    // If Auto-Track is engaged and user scrubs, snap camera smoothly to matching frame
    if (!this.possessedId && !this.flightActive && this.activeVantage === 'auto' && this.autoTrackEngaged) {
      this.computeAutoTrackPose(this.simTime, this._desiredAutoPos, this._desiredAutoTarget);
      this.camera.position.copy(this._desiredAutoPos);
      this.controls.target.copy(this._desiredAutoTarget);
      this.controls.update();
    }
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public reset(): void {
    this.playing = false;
    this.fireAnimTime = 0;
    this.setTime(-3.0);
  }

  public setTimeScaleMode(mode: TimeScaleMode): void {
    this.audio.unlock();
    this.timeScaleMode = mode;
    this.pushHud(true);
  }

  public setYield(yieldId: NukeYieldId): void {
    if (this.activeYieldId === yieldId) return;
    this.audio.unlock();
    this.markInteracted();
    this.activeYieldId = yieldId;
    const yKt = getYieldConfig(yieldId).yieldKt;

    this.detonation.setYield(yKt);
    this.fire.setYield(yKt);
    this.structures.setYield(yKt);
    this.town.setYield(yKt);
    this.city.setYield(yKt);
    this.highway.setYield(yKt);
    this.coloradoTowns.setYield(yKt);

    const arrival = getShockArrivalTime(this.getCameraDistFromGZ(), yKt);
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);

    if (!this.possessedId && !this.flightActive && this.activeVantage === 'auto' && this.autoTrackEngaged) {
      this.computeAutoTrackPose(this.simTime, this._desiredAutoPos, this._desiredAutoTarget);
      this.camera.position.copy(this._desiredAutoPos);
      this.controls.target.copy(this._desiredAutoTarget);
      this.controls.update();
    }
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public setMap(mapId: MapId): void {
    if (this.activeMapId === mapId) return;
    this.audio.unlock();
    this.markInteracted();
    if (this.flightActive) this.exitFlight(false);
    if (this.possessedId) this.releasePerson(false);

    this.scene.remove(this.detonation.group);
    this.scene.remove(this.fire.group);
    this.scene.remove(this.people.group);
    this.scene.remove(this.coloradoTowns.group);
    this.scene.remove(this.highway.group);
    this.scene.remove(this.city.group);
    this.scene.remove(this.town.group);
    this.scene.remove(this.structures.group);
    this.scene.remove(this.terrain.group);
    this.scene.remove(this.environment.group);

    this.detonation.dispose();
    this.fire.dispose();
    this.people.dispose();
    this.coloradoTowns.dispose();
    this.highway.dispose();
    this.city.dispose();
    this.town.dispose();
    this.structures.dispose();
    this.terrain.dispose();
    this.environment.dispose();

    this.activeMapId = mapId;
    const yKt = getYieldConfig(this.activeYieldId).yieldKt;
    this.scene.background = new THREE.Color(
      mapId === 'river_valley' ? 0x0b1721 : mapId === 'city' ? 0x0c0e18 : 0x0a1120
    );

    this.environment = createEnvironmentSystem(mapId);
    this.scene.add(this.environment.group);
    this.terrain = createTerrainSystem(mapId);
    this.scene.add(this.terrain.group);
    this.structures = createStructuresSystem(mapId, yKt);
    this.scene.add(this.structures.group);
    this.town = createTownSystem(mapId, yKt);
    this.scene.add(this.town.group);
    this.city = createCitySystem(mapId, yKt);
    this.scene.add(this.city.group);
    this.highway = createHighwaySystem(mapId, yKt);
    this.scene.add(this.highway.group);
    this.coloradoTowns = createColoradoTownsSystem(mapId, yKt);
    this.scene.add(this.coloradoTowns.group);
    this.people = createPeopleSystem(mapId, yKt);
    this.scene.add(this.people.group);
    this.fire = createFireSystem(mapId, yKt);
    this.scene.add(this.fire.group);
    this.detonation = createDetonationSystem(this.structures.guyWireAnchors, mapId, yKt);
    this.scene.add(this.detonation.group);

    this.presets = this.buildPresets();
    if (!getVantagePointsForMap(mapId).some((vp) => vp.id === this.activeVantage)) {
      this.activeVantage = 'auto';
    }
    const mapCams = getRecordingCamerasForMap(mapId);
    if (this.activeRecCamId && !mapCams.some((c) => c.id === this.activeRecCamId)) {
      this.activeRecCamId = null;
      this.controls.enabled = true;
    }
    if (!mapCams.some((c) => c.id === this.pipCamId)) {
      this.pipCamId = mapCams[0]?.id ?? 'fastax';
    }
    this.applyPreset(this.activeVantage, true);
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public setRecCamera(id: RecCameraId | null): void {
    this.audio.unlock();
    this.markInteracted();
    if (id && this.flightActive) {
      this.exitFlight(false);
    }
    if (id && this.possessedId) {
      this.releasePerson(false);
    }
    this.activeRecCamId = id;
    if (id) {
      this.pipCamId = id;
      this.controls.enabled = false;
      this.hoveredPersonId = null;
    } else {
      this.controls.enabled = !this.possessedId && !this.flightActive;
    }
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public setPipEnabled(enabled: boolean): void {
    this.audio.unlock();
    this.pipEnabled = enabled;
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public setPipCamera(id: RecCameraId): void {
    this.audio.unlock();
    this.pipCamId = id;
    this.lastPipRenderMs = -1000;
    this.pushHud(true);
  }

  public setPipViewport(leftPx: number, bottomPx: number, widthPx: number, heightPx: number): void {
    this.pipRect.x = Math.max(0, Math.round(leftPx));
    this.pipRect.y = Math.max(0, Math.round(bottomPx));
    this.pipRect.w = Math.max(0, Math.round(widthPx));
    this.pipRect.h = Math.max(0, Math.round(heightPx));
  }

  public toggleMute(): void {
    this.audio.unlock();
    this.audio.setMuted(!this.audio.isMuted());
    this.pushHud(true);
  }

  public setVantage(id: VantageId): void {
    this.audio.unlock();
    this.markInteracted();
    this.activeRecCamId = null;
    this.controls.enabled = true;
    if (this.flightActive) this.exitFlight(false);
    if (this.possessedId) this.releasePerson(false);
    const instant =
      this.camera.position.distanceTo(this.presets[id].pos) > 550 ||
      id === 's10000' ||
      id === 'aerial';
    this.applyPreset(id, instant);
    this.pushHud(true);
  }

  private applyPreset(id: VantageId, instant: boolean): void {
    this.activeVantage = id;
    this.autoTrackEngaged = id === 'auto';
    const preset = this.presets[id];

    const endPos = preset.pos.clone();
    const endTarget = preset.target.clone();
    if (id === 'auto') {
      this.computeAutoTrackPose(this.simTime, endPos, endTarget);
    }

    if (instant) {
      this.transition = null;
      this.camera.position.copy(endPos);
      this.controls.target.copy(endTarget);
      this.camera.fov = preset.fov;
      this.camera.updateProjectionMatrix();
      this.controls.update();
    } else {
      this.transition = {
        startPos: this.camera.position.clone(),
        endPos,
        startTarget: this.controls.target.clone(),
        endTarget,
        startFov: this.camera.fov,
        endFov: preset.fov,
        elapsed: 0,
        duration: 0.65,
      };
    }

    // Re-sync shockwave arrival trigger for the new camera station distance
    const dist = Math.hypot(endPos.x, endPos.z);
    const arrival = getShockArrivalTime(dist, getYieldConfig(this.activeYieldId).yieldKt);
    this.shockHitFlag = this.simTime >= arrival;
    this.shockShakeTimer = -1;
    this.audio.resetTriggers(this.simTime, arrival);
  }

  private computeAutoTrackPose(t: number, outPos: THREE.Vector3, outTarget: THREE.Vector3): void {
    const gzY = getTerrainHeight(0, 0, this.activeMapId);
    if (t <= 0) {
      // Iconic opening hero framing looking NE across floodlit 100-ft tower toward dawn Oscura Mtns
      const breathe = this.userHasInteracted ? 0 : Math.sin(this.wallTime * 0.42) * 3.8;
      outPos.set(-82 + breathe, gzY + 13.5 + Math.cos(this.wallTime * 0.31) * 0.6, 98);
      outTarget.set(0, gzY + 16.5, 0);
      return;
    }

    const yieldKt = getYieldConfig(this.activeYieldId).yieldKt;
    const blast = evaluateBlastState(t, yieldKt);
    const yScale = Math.cbrt(yieldKt / 21.0);
    // Smooth crane retreat keeping fireball and full mushroom cloud framed from 20t up to 50Mt
    const earlyDist = Math.max(
      85 * clamp(yScale, 0.45, 3.2),
      blast.capRadius * 2.85 + 72 * clamp(yScale, 0.35, 2.5)
    );
    const lateDist = blast.fireballTopY * 1.48 + Math.max(140, 380 * clamp(yScale, 0.25, 2.2));
    const dist = Math.max(earlyDist, lateDist * smoothstep(0.35, 3.2, t));

    // Gentle orbital sweep staying in the SW quadrant so the eastern dawn stays framed behind the cloud!
    const az = lerp(Math.atan2(98, -82), Math.atan2(0.85, -0.52), smoothstep(0.0, 120.0, t));
    const alt = gzY + 13.5 + smoothstep(0.1, 4.0, t) * 45 * clamp(yScale, 0.3, 2.0) + blast.fireballTopY * 0.24;

    outPos.set(Math.cos(az) * dist, Math.min(95000, alt), Math.sin(az) * dist);
    const lookY = lerp(gzY + 20, blast.fireballTopY * 0.48, smoothstep(0.02, 2.5, t));
    outTarget.set(smoothstep(1400, 16000, lookY) * 140 * clamp(yScale, 0.4, 2.2), lookY, 0);
  }

  private getEffectiveTimeScale(t: number): number {
    if (this.timeScaleMode === 'auto') return getAutoTimeScale(t);
    return parseFloat(this.timeScaleMode);
  }

  private computeChopperPos(out: THREE.Vector3): THREE.Vector3 {
    const ang = 0.85 + Math.max(0, this.simTime) * 0.045 + this.fireAnimTime * 0.03;
    const x = Math.cos(ang) * 2800;
    const z = Math.sin(ang) * 2800;
    const gy = getTerrainHeight(x, z, this.activeMapId);
    return out.set(x, gy + 410, z);
  }

  private getCameraDistFromGZ(): number {
    if (this.activeRecCamId) {
      const def = getRecordingCamerasForMap(this.activeMapId).find((c) => c.id === this.activeRecCamId);
      if (def) {
        if (def.isAerial) {
          return this.flightActive
            ? Math.hypot(this.planePos.x, this.planePos.y - BURST_HEIGHT_M, this.planePos.z)
            : Math.hypot(5940, 2400);
        }
        if (def.trackMode === 'chopper_orbit') {
          this.computeChopperPos(this._recPos);
          return Math.hypot(this._recPos.x, this._recPos.z);
        }
        const resolved = resolveRecordingCamera(def, this.activeMapId);
        return Math.hypot(resolved.pos[0], resolved.pos[2]);
      }
    }
    if (this.flightActive) {
      return Math.hypot(this.planePos.x, this.planePos.y - BURST_HEIGHT_M, this.planePos.z);
    }
    return Math.hypot(this.camera.position.x, this.camera.position.z);
  }

  private computeRecSignal(
    camDef: RecordingCameraDef,
    blast: ReturnType<typeof evaluateBlastState>,
    yieldKt: number
  ): {
    distM: number;
    arrivalS: number;
    psi: number;
    signalLost: boolean;
    staticLevel: number;
    syncRoll: number;
    empBurst: number;
  } {
    const resolved = resolveRecordingCamera(camDef, this.activeMapId);
    let distM: number;
    if (camDef.isAerial) {
      distM = this.flightActive
        ? Math.hypot(this.planePos.x, this.planePos.y - BURST_HEIGHT_M, this.planePos.z)
        : Math.hypot(5940, 2400);
    } else if (camDef.trackMode === 'chopper_orbit') {
      this.computeChopperPos(this._recPos);
      distM = Math.hypot(this._recPos.x, this._recPos.z);
    } else {
      distM = Math.hypot(resolved.pos[0], resolved.pos[2]);
    }
    const arrivalS = getShockArrivalTime(distM, yieldKt);
    const psi = getPeakOverpressurePsi(distM, yieldKt);
    const engulfed =
      blast.detonated &&
      distM < Math.max(blast.craterRadius * 1.05, blast.earlyFireballRadius * 1.02);
    const overpressureKill = blast.detonated && this.simTime >= arrivalS + 0.08 && psi > resolved.armorPsi;
    const signalLost = engulfed || overpressureKill;
    const empBurst = blast.detonated
      ? Math.exp(-Math.max(0, this.simTime) / 0.14) * clamp(Math.cbrt(yieldKt / 21.0), 0.4, 2.2)
      : 0;
    const shockDt = this.simTime - arrivalS;
    const shockTear =
      blast.detonated && shockDt >= 0 && shockDt < 1.8
        ? Math.exp(-shockDt * 2.1) * clamp(psi / 6.0, 0.25, 1.0)
        : 0;
    const staticLevel = signalLost ? 1.0 : clamp(0.15 + empBurst * 0.55 + shockTear * 0.68, 0.15, 0.96);
    const syncRoll = signalLost ? 0.55 : shockTear * 0.45 + empBurst * 0.22;
    return { distM, arrivalS, psi, signalLost, staticLevel, syncRoll, empBurst };
  }

  private positionRecCamera(
    camDef: RecordingCameraDef,
    blast: ReturnType<typeof evaluateBlastState>,
    yieldKt: number
  ): void {
    const resolved = resolveRecordingCamera(camDef, this.activeMapId);
    if (camDef.isAerial) {
      if (this.flightActive) {
        this._recPos.copy(this.planePos);
      } else {
        getB29OrbitPose(0, this.simTime, yieldKt, this._recPos, this._recDir);
      }
      this._recPos.y -= 2.4;
      this._recTarget.set(
        resolved.lookAt[0],
        blast.detonated ? Math.max(resolved.lookAt[1], blast.capCenterY * 0.45) : 120,
        resolved.lookAt[2]
      );
    } else if (camDef.trackMode === 'chopper_orbit') {
      this.computeChopperPos(this._recPos);
      const trackLift = blast.detonated ? blast.capCenterY * 0.40 : 0;
      this._recTarget.set(resolved.lookAt[0], Math.max(resolved.lookAt[1], trackLift), resolved.lookAt[2]);
    } else {
      const gy = getTerrainHeight(resolved.pos[0], resolved.pos[2], this.activeMapId);
      this._recPos.set(resolved.pos[0], gy + resolved.pos[1], resolved.pos[2]);
      const trackLift =
        camDef.trackMode === 'fixed'
          ? 0
          : blast.detonated
          ? blast.capCenterY * 0.34
          : 0;
      this._recTarget.set(resolved.lookAt[0], Math.max(resolved.lookAt[1], trackLift), resolved.lookAt[2]);
    }
    const dist = this._recPos.distanceTo(this._recTarget);
    const sig = this.computeRecSignal(camDef, blast, yieldKt);
    const shockDt = this.simTime - sig.arrivalS;
    if (blast.detonated && shockDt >= 0 && shockDt < 1.6) {
      const jolt = Math.exp(-shockDt * 2.8) * clamp(sig.psi * 0.08, 0.2, 2.2);
      this._recPos.x += Math.sin(this.wallTime * 54.0) * jolt;
      this._recPos.y += Math.cos(this.wallTime * 47.0) * jolt * 0.8;
    }
    this.recCamera.fov = resolved.fov;
    this.recCamera.aspect = camDef.resW / camDef.resH;
    this.recCamera.near = clamp(dist * 0.008, 0.4, 12.0);
    this.recCamera.far = 520000;
    this.recCamera.position.copy(this._recPos);
    this.recCamera.lookAt(this._recTarget);
    this.recCamera.updateProjectionMatrix();
    this.recCamera.updateMatrixWorld();
  }

  private loop = (nowMs: number): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.loop);

    const rawDt = Math.min(0.05, Math.max(0.0001, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;
    this.wallTime += rawDt;

    // 1. Advance simulation time
    this.prevSimTime = this.simTime;
    const effScale = this.getEffectiveTimeScale(this.simTime);
    if (this.playing) {
      this.fireAnimTime += rawDt;
      // Sub-step tiny crossing of T = 0 so AUTO mode never leaps past the 0.1–16 ms Fastax era!
      if (this.prevSimTime <= 0 && this.prevSimTime + rawDt * effScale > 0 && this.timeScaleMode === 'auto') {
        this.simTime = 0.00012;
      } else {
        this.simTime += rawDt * effScale;
      }
      if (this.simTime >= TIME_MAX) {
        this.simTime = TIME_MAX;
        this.playing = false;
      }
    }

    // 2. Evaluate exact yield-scaled blast physics
    const yieldKt = getYieldConfig(this.activeYieldId).yieldKt;
    const blast = evaluateBlastState(this.simTime, yieldKt);
    const dawnProgress = smoothstep(-10, 600, this.simTime);
    const simDt = this.simTime - this.prevSimTime;

    if (this.possessedId) {
      const pState = this.people.getAgentState(this.possessedId);
      const aliveMove = pState?.status !== 'dead' && pState?.status !== 'vaporized';
      const forward = aliveMove
        ? Number(this.heldKeys.has('KeyW') || this.heldKeys.has('ArrowUp')) -
          Number(this.heldKeys.has('KeyS') || this.heldKeys.has('ArrowDown'))
        : 0;
      const sideways = aliveMove ? Number(this.heldKeys.has('KeyD')) - Number(this.heldKeys.has('KeyA')) : 0;
      const moving = forward !== 0 || sideways !== 0;
      const norm = Math.max(1, Math.hypot(forward, sideways));
      const speed = this.heldKeys.has('ShiftLeft') || this.heldKeys.has('ShiftRight') ? 2.85 : 1.55;
      const stride = (speed * rawDt) / norm;
      this.people.moveControlled(
        this.possessedId,
        (-Math.sin(this.lookYaw) * forward + Math.cos(this.lookYaw) * sideways) * stride,
        (-Math.cos(this.lookYaw) * forward - Math.sin(this.lookYaw) * sideways) * stride,
        this.lookYaw,
        moving
      );
    }
    this.people.update(
      blast,
      simDt,
      this.playing,
      rawDt,
      dawnProgress,
      this.environment.fogWest,
      this.environment.fogEast
    );

    // 3. Trigger crisp, non-blinding detonation flash impulse on forward crossing of T = 0
    if (this.playing && this.prevSimTime <= 0 && this.simTime > 0) {
      const dist = this.getCameraDistFromGZ();
      const proxRange = 6500 * clamp(Math.cbrt(yieldKt / 21.0), 0.35, 3.0);
      const prox = clamp(1.0 / (1.0 + dist / proxRange), 0.22, 0.58);
      this.flashWhiteImpulse = 0.85 * prox;
    }
    this.flashWhiteImpulse *= Math.exp(-rawDt * 5.2);

    if (this.flightActive) {
      this.stepFlightPhysics(rawDt);
    }

    // 4. Camera transition or Auto-Track update
    // Remove previous frame's seismic shake before updating controls
    this.camera.position.sub(this._shakeOffset);
    this.controls.target.sub(this._shakeOffset);
    this._shakeOffset.set(0, 0, 0);

    if (this.flightActive) {
      this.updateFlightCamera();
    } else if (this.possessedId) {
      this.updateFirstPersonCamera();
    } else if (this.transition) {
      this.transition.elapsed += rawDt;
      const u = clamp(this.transition.elapsed / this.transition.duration, 0, 1);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      this.camera.position.lerpVectors(this.transition.startPos, this.transition.endPos, e);
      this.controls.target.lerpVectors(this.transition.startTarget, this.transition.endTarget, e);
      this.camera.fov = lerp(this.transition.startFov, this.transition.endFov, e);
      this.camera.updateProjectionMatrix();
      if (u >= 1) this.transition = null;
    } else if (this.activeVantage === 'auto' && this.autoTrackEngaged) {
      this.computeAutoTrackPose(this.simTime, this._desiredAutoPos, this._desiredAutoTarget);
      const rate = 1 - Math.exp(-rawDt * 4.5);
      this.camera.position.lerp(this._desiredAutoPos, rate);
      this.controls.target.lerp(this._desiredAutoTarget, rate);
    }

    if (!this.possessedId && !this.flightActive) this.controls.update();

    // Prevent camera from dipping beneath terrain
    const groundAtCam = getTerrainHeight(
      this.camera.position.x,
      this.camera.position.z,
      this.activeMapId
    );
    const pStateEye = this.possessedId ? this.people.getAgentState(this.possessedId) : undefined;
    const minEyeHeight = this.possessedId ? (pStateEye?.status === 'dead' ? 0.34 : 1.24) : 2.0;
    if (this.camera.position.y < groundAtCam + minEyeHeight) {
      this.camera.position.y = groundAtCam + minEyeHeight;
    }

    // Dynamic near plane for razor-sharp depth buffer precision across 0.25 m voxels to 26 km mountains
    const altAboveGround = Math.max(2.0, this.camera.position.y - groundAtCam);
    const distToTarget = this.camera.position.distanceTo(this.controls.target);
    const targetNear = this.flightActive
      ? this.flightCamMode === 'cockpit'
        ? 0.65
        : clamp(altAboveGround * 0.18, 0.8, 12.0)
      : clamp(Math.min(altAboveGround * 0.22, distToTarget * 0.015), 0.35, 16.0);
    if (Math.abs(this.camera.near - targetNear) / this.camera.near > 0.08) {
      this.camera.near = targetNear;
      this.camera.updateProjectionMatrix();
    }

    // 5. Physically delayed seismic/acoustic shockwave arrival at current camera distance
    const camDistM = this.getCameraDistFromGZ();
    const camArrivalS = getShockArrivalTime(camDistM, yieldKt);
    const camPeakPsi = getPeakOverpressurePsi(camDistM, yieldKt);

    if (this.playing && !this.shockHitFlag && this.simTime >= camArrivalS && this.simTime > 0) {
      this.shockHitFlag = true;
      this.shockShakeTimer = 0;
      this.shockShakeStrength = clamp(Math.log10(1 + camPeakPsi * 4.5) * 0.55, 0.14, 1.35);
      if (this.flightActive) {
        this.planeTurbulenceTimer = 0;
        this.planeTurbulenceStrength = clamp(Math.log10(1 + camPeakPsi * 3.0) * 0.85, 0.18, 1.4);
      }
    } else if (this.simTime < camArrivalS) {
      this.shockHitFlag = false;
    }

    let shockOpticalPulse = 0;
    if (this.shockShakeTimer >= 0) {
      this.shockShakeTimer += rawDt;
      const env = Math.exp(-this.shockShakeTimer * 2.6) * this.shockShakeStrength;
      const scale = clamp(distToTarget * 0.0085, 0.28, 3.8);
      if (env > 0.004) {
        this._shakeOffset.set(
          Math.sin(this.shockShakeTimer * 57.0) * env * scale,
          Math.cos(this.shockShakeTimer * 43.0) * env * scale * 1.15,
          Math.sin(this.shockShakeTimer * 68.0 + 1.4) * env * scale * 0.65
        );
        shockOpticalPulse = Math.exp(-this.shockShakeTimer * 7.5) * Math.min(1.0, this.shockShakeStrength * 1.4);
      } else {
        this.shockShakeTimer = -1;
      }
    }
    this.camera.position.add(this._shakeOffset);
    this.controls.target.add(this._shakeOffset);
    this.camera.updateMatrixWorld();

    // 6. Update audio
    this.audio.update(this.simTime, this.playing, effScale, camDistM, camArrivalS, camPeakPsi);

    // 7. Update 3D world subsystems
    this.environment.update(blast, this.wallTime, this.camera.position, dawnProgress);
    this.fire.update(
      blast,
      this.fireAnimTime,
      dawnProgress,
      this.environment.fogWest,
      this.environment.fogEast,
      this.environment.fogZenith
    );
    this.terrain.update(
      blast,
      dawnProgress,
      this.environment.fogWest,
      this.environment.fogEast,
      this.environment.fogZenith,
      this.wallTime,
      this.fire.getForestFireState(),
      this.fireAnimTime
    );
    let flightOverride: B29FlightOverride | null = null;
    if (this.flightActive) {
      this._b29Override.pos.copy(this.planePos);
      this._b29Override.yaw = this.planeYaw;
      this._b29Override.pitch = this.planePitch;
      this._b29Override.roll = this.planeRoll;
      this._b29Override.hideModel = this.flightCamMode === 'cockpit';
      flightOverride = this._b29Override;
    }
    this.structures.update(
      blast,
      this.wallTime,
      dawnProgress,
      this.environment.fogWest,
      this.environment.fogEast,
      flightOverride
    );
    this.town.update(blast, this.fireAnimTime, dawnProgress, this.fire.getRegionBurnState('town'));
    if (this.activeMapId === 'city') {
      this._cityFires.downtown = this.fire.getRegionBurnState('city_downtown');
      this._cityFires.midtown = this.fire.getRegionBurnState('city_midtown');
      this._cityFires.industrial = this.fire.getRegionBurnState('city_industrial');
      this._cityFires.stadium = this.fire.getRegionBurnState('city_stadium');
      this._cityFires.airport = this.fire.getRegionBurnState('city_airport');
      this._cityFires.suburbsE = this.fire.getRegionBurnState('city_suburbs_e');
      this._cityFires.suburbsW = this.fire.getRegionBurnState('city_suburbs_w');
      this._cityFires.suburbsN = this.fire.getRegionBurnState('city_suburbs_n');
      this._cityFires.suburbsS = this.fire.getRegionBurnState('city_suburbs_s');
      this._cityFires.park = this.fire.getRegionBurnState('city_park');
      this.city.update(
        blast,
        this.fireAnimTime,
        dawnProgress,
        this.environment.fogWest,
        this.environment.fogEast,
        this._cityFires
      );
    }
    this.highway.update(blast, this.wallTime, dawnProgress);
    this.coloradoTowns.update(blast, this.fireAnimTime, dawnProgress, [
      this.fire.getRegionBurnState('co_starkville'),
      this.fire.getRegionBurnState('co_salida'),
      this.fire.getRegionBurnState('co_silverton'),
      this.fire.getRegionBurnState('co_trinidad'),
    ]);
    this.detonation.update(
      blast,
      dawnProgress,
      this.environment.fogWest,
      this.environment.fogEast,
      this.environment.fogZenith,
      this.camera.position
    );

    // 8. Virtual Fastax neutral-density auto-exposure so close-up 16 ms blisters stay crisp without glare
    const proxRadiant = blast.flashIntensity / (1.0 + camDistM / 3200);
    const targetExposure = clamp(1.02 / (1.0 + proxRadiant * 0.82), 0.44, 1.08);
    this.smoothedExposure = lerp(this.smoothedExposure, targetExposure, 1 - Math.exp(-rawDt * 6.0));

    this.bloomPass.strength = clamp(0.20 + blast.flashIntensity * 0.16, 0.18, 0.42);
    this.filmPass.uniforms.uExposure.value = this.smoothedExposure;
    this.filmPass.uniforms.uFlashWhite.value = this.flashWhiteImpulse;
    this.filmPass.uniforms.uFlashTint.value.setRGB(
      lerp(1.0, blast.flashRGB[0], 0.45),
      lerp(1.0, blast.flashRGB[1], 0.45),
      lerp(1.0, blast.flashRGB[2], 0.45)
    );
    this.filmPass.uniforms.uGrainTime.value = this.wallTime % 100.0;
    this.filmPass.uniforms.uShockWave.value = shockOpticalPulse;

    // 9. Render (main view + optional low-res archival recording camera CRT/PiP feed)
    const mapCams = getRecordingCamerasForMap(this.activeMapId);
    const feedId = this.activeRecCamId ?? (this.pipEnabled ? this.pipCamId : null);
    const feedDef = feedId ? mapCams.find((c) => c.id === feedId) ?? mapCams[0] ?? null : null;

    if (feedDef) {
      const feedResolved = resolveRecordingCamera(feedDef, this.activeMapId);
      if (this.recRT.width !== feedDef.resW || this.recRT.height !== feedDef.resH) {
        this.recRT.setSize(feedDef.resW, feedDef.resH);
      }
      const sig = this.computeRecSignal(feedDef, blast, yieldKt);
      this.recQuadMat.uniforms.uRes.value.set(feedDef.resW, feedDef.resH);
      this.recQuadMat.uniforms.uWallTime.value = this.wallTime;
      const recProx = blast.flashIntensity / (1.0 + sig.distM / 3200);
      this.recQuadMat.uniforms.uExposure.value = clamp(1.04 / (1.0 + recProx * 0.82), 0.42, 1.12);
      this.recQuadMat.uniforms.uStaticLevel.value = sig.staticLevel;
      this.recQuadMat.uniforms.uSyncRoll.value = sig.syncRoll;
      this.recQuadMat.uniforms.uMonochrome.value = feedResolved.monochrome ? 1.0 : 0.0;
      this.recQuadMat.uniforms.uSignalLost.value = sig.signalLost ? 1.0 : 0.0;
      this.recQuadMat.uniforms.uEmpBurst.value = sig.empBurst;

      const pipIntervalMs = this.isSoftwareGl ? 75 : 42;
      const renderFeedScene =
        !sig.signalLost && (this.activeRecCamId !== null || nowMs - this.lastPipRenderMs >= pipIntervalMs);

      if (renderFeedScene) {
        this.lastPipRenderMs = nowMs;
        this.positionRecCamera(feedDef, blast, yieldKt);
        this.environment.update(blast, this.wallTime, this.recCamera.position, dawnProgress);
        this.detonation.update(
          blast,
          dawnProgress,
          this.environment.fogWest,
          this.environment.fogEast,
          this.environment.fogZenith,
          this.recCamera.position
        );
        this.renderer.setRenderTarget(this.recRT);
        this.renderer.clear();
        this.renderer.render(this.scene, this.recCamera);
        this.renderer.setRenderTarget(null);
      }

      if (this.activeRecCamId) {
        this.renderer.setScissorTest(false);
        this.renderer.setViewport(0, 0, this.width, this.height);
        this.renderer.render(this.recPostScene, this.recPostCamera);
      } else {
        if (renderFeedScene) {
          // Restore sky/glare alignment for primary camera before main render
          this.environment.update(blast, this.wallTime, this.camera.position, dawnProgress);
          this.detonation.update(
            blast,
            dawnProgress,
            this.environment.fogWest,
            this.environment.fogEast,
            this.environment.fogZenith,
            this.camera.position
          );
        }
        this.composer.render();
        if (this.pipRect.w > 4 && this.pipRect.h > 4) {
          this.renderer.setScissorTest(true);
          this.renderer.setViewport(this.pipRect.x, this.pipRect.y, this.pipRect.w, this.pipRect.h);
          this.renderer.setScissor(this.pipRect.x, this.pipRect.y, this.pipRect.w, this.pipRect.h);
          this.renderer.render(this.recPostScene, this.recPostCamera);
          this.renderer.setScissorTest(false);
          this.renderer.setViewport(0, 0, this.width, this.height);
        }
      }
    } else {
      this.composer.render();
    }

    // 10. Throttled HUD snapshot push (~25 Hz)
    if (nowMs - this.lastHudPushMs >= 40) {
      this.lastHudPushMs = nowMs;
      this.pushHud(false, shockOpticalPulse);
    }
  };

  private pushHud(force: boolean, shockPulse = 0): void {
    if (force) this.lastHudPushMs = performance.now();
    const yieldCfg = getYieldConfig(this.activeYieldId);
    const mapOption = MAP_OPTIONS.find((m) => m.id === this.activeMapId) ?? MAP_OPTIONS[0];
    const blast = evaluateBlastState(this.simTime, yieldCfg.yieldKt);
    const camDistM = this.getCameraDistFromGZ();
    const camArrivalS = getShockArrivalTime(camDistM, yieldCfg.yieldKt);
    const camPeakPsi = getPeakOverpressurePsi(camDistM, yieldCfg.yieldKt);

    const camInsideFireball =
      blast.detonated &&
      this.simTime < 4.0 &&
      this._proj.set(0, blast.capCenterY, 0).distanceTo(this.camera.position) < blast.capRadius * 0.92;

    const activePeople = getPeopleForMap(this.activeMapId);
    const possessed = activePeople.find((person) => person.id === this.possessedId);
    const hovered =
      this.possessedId || this.flightActive
        ? null
        : activePeople.find((person) => person.id === this.hoveredPersonId);
    const pStatesList = this.people.getAgentStates();
    const peopleStates: Record<string, PersonRuntimeState> = {};
    for (let i = 0; i < pStatesList.length; i++) {
      peopleStates[pStatesList[i].id] = pStatesList[i];
    }
    const possessedState = this.possessedId ? peopleStates[this.possessedId] : undefined;
    const hoveredState = hovered ? peopleStates[hovered.id] : undefined;

    const mapRecCams = getRecordingCamerasForMap(this.activeMapId);
    const activeRecDef = this.activeRecCamId
      ? mapRecCams.find((c) => c.id === this.activeRecCamId) ?? null
      : null;
    const pipDef = mapRecCams.find((c) => c.id === this.pipCamId) ?? mapRecCams[0];
    const activeRecSig = activeRecDef ? this.computeRecSignal(activeRecDef, blast, yieldCfg.yieldKt) : null;
    const pipSig = this.computeRecSignal(pipDef, blast, yieldCfg.yieldKt);

    const boosting =
      this.flightActive && (this.heldKeys.has('ShiftLeft') || this.heldKeys.has('ShiftRight'));
    const planeGroundY = this.flightActive
      ? getTerrainHeight(this.planePos.x, this.planePos.z, this.activeMapId)
      : 0;
    const headingDeg =
      ((Math.round(180 - (this.planeYaw * 180) / Math.PI) % 360) + 360) % 360;

    this._onHudUpdate({
      t: this.simTime,
      playing: this.playing,
      timeScaleMode: this.timeScaleMode,
      effectiveTimeScale: this.getEffectiveTimeScale(this.simTime),
      vantageId: this.activeVantage,
      autoTrackEngaged: this.autoTrackEngaged,
      phaseLabel: blast.phaseLabel,
      phaseCode: blast.phaseCode,
      detonated: blast.detonated,
      fireballRadiusM: blast.fireballRadius,
      temperatureK: blast.temperatureK,
      shockRadiusM: blast.shockRadius,
      shockMach: blast.shockMach,
      cloudTopM: blast.detonated ? blast.fireballTopY : 0,
      cameraDistM: camDistM,
      cameraArrivalS: camArrivalS,
      cameraPeakPsi: camPeakPsi,
      shockHitCamera: this.shockHitFlag,
      shockImpactFlash: shockPulse,
      cameraInsideFireball: camInsideFireball,
      possessedId: possessed?.id ?? null,
      possessedName: possessed?.name ?? null,
      possessedSite: possessed?.site ?? null,
      possessedStatus: possessedState?.status ?? null,
      possessedCause: possessedState?.cause ?? null,
      hoveredPerson: hovered
        ? {
            id: hovered.id,
            name: hovered.name,
            status: hoveredState?.status ?? 'alive',
            x: this.hoverX,
            y: this.hoverY,
          }
        : null,
      casualties: this.people.getCasualtySummary(),
      peopleStates,
      fire: this.fire.getTelemetry(),
      flightActive: this.flightActive,
      flightCamMode: this.flightCamMode,
      planeAltitudeM: this.flightActive ? Math.max(0, this.planePos.y - planeGroundY) : 0,
      planeSpeedMs: this.flightActive ? this.planeSpeed : 0,
      planeHeadingDeg: headingDeg,
      planeThrottlePct: this.flightActive ? (boosting ? 175 : Math.round(this.planeThrottle * 100)) : 65,
      planeBankDeg: this.flightActive ? Math.round((this.planeRoll * 180) / Math.PI) : 0,
      activeRecCamId: this.activeRecCamId,
      recSignalLost: activeRecSig?.signalLost ?? false,
      recStaticLevel: activeRecSig?.staticLevel ?? 0,
      pipEnabled: this.pipEnabled,
      pipCamId: this.pipCamId,
      pipSignalLost: pipSig.signalLost,
      mapId: this.activeMapId,
      mapLabel: mapOption.label,
      yieldId: this.activeYieldId,
      yieldKt: yieldCfg.yieldKt,
      yieldName: yieldCfg.name,
      yieldDisplay: yieldCfg.yieldDisplay,
      muted: this.audio.isMuted(),
    });
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this.onCanvasPointerDown);
    this.renderer.domElement.removeEventListener('pointermove', this.onCanvasPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onCanvasPointerLeave);
    this.renderer.domElement.removeEventListener('wheel', this.onCanvasWheel);
    window.removeEventListener('pointerup', this.onCanvasPointerUp);
    window.removeEventListener('pointercancel', this.onCanvasPointerUp);
    window.removeEventListener('keydown', this.onFirstPersonKeyDown);
    window.removeEventListener('keyup', this.onFirstPersonKeyUp);
    window.removeEventListener('blur', this.onWindowBlur);
    this.heldKeys.clear();
    this.recRT.dispose();
    this.recQuadGeo.dispose();
    this.recQuadMat.dispose();
    this.detonation.dispose();
    this.fire.dispose();
    this.people.dispose();
    this.coloradoTowns.dispose();
    this.highway.dispose();
    this.city.dispose();
    this.town.dispose();
    this.structures.dispose();
    this.terrain.dispose();
    this.environment.dispose();
    this.controls.dispose();
    this.audio.dispose();
    this.composer.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
