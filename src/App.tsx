import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  LogOut,
  Maximize2,
  Pause,
  Plane,
  Play,
  RotateCcw,
  Tv,
  UserRound,
  Video,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { HudSnapshot, TrinityEngine } from './sim/engine';
import { PersonStatus, getPeopleForMap } from './sim/people';
import {
  MAP_OPTIONS,
  MapId,
  NUKE_YIELDS,
  NukeYieldId,
  RecCameraId,
  TIME_MAX,
  TIME_SCALE_OPTIONS,
  TIMELINE_TICKS,
  TimeScaleMode,
  VantageId,
  clamp,
  formatDistance,
  formatMWTClock,
  formatTPlus,
  getRecordingCamerasForMap,
  getVantagePointsForMap,
  resolveRecordingCamera,
  sliderToTime,
  timeToSlider,
} from './sim/physics';

function formatTemp(k: number): string {
  if (k < 400) return '292 K';
  if (k >= 10000) return `${(k / 1000).toFixed(1)}k K`;
  return `${Math.round(k).toLocaleString()} K`;
}

function formatPsi(psi: number): string {
  if (psi >= 100) return `${Math.round(psi)} psi`;
  if (psi >= 10) return `${psi.toFixed(1)} psi`;
  return `${psi.toFixed(2)} psi`;
}

function formatScale(s: number): string {
  if (s < 0.01) return `${s.toFixed(4)}×`;
  if (s < 0.1) return `${s.toFixed(3)}×`;
  if (s < 1.0) return `${s.toFixed(2)}×`;
  if (s >= 10) return `${Math.round(s)}×`;
  return `${s.toFixed(1)}×`;
}

const INITIAL_DESERT_PEOPLE = getPeopleForMap('desert');

function statusBadgeMeta(status: PersonStatus): {
  label: string;
  dotClass: string;
  textClass: string;
} {
  switch (status) {
    case 'injured':
      return {
        label: 'INJ',
        dotClass: 'bg-orange-400',
        textClass: 'text-orange-300',
      };
    case 'dead':
      return {
        label: 'KIA',
        dotClass: 'bg-red-500',
        textClass: 'text-red-300',
      };
    case 'vaporized':
      return {
        label: 'VAP',
        dotClass: 'bg-stone-500',
        textClass: 'text-stone-400',
      };
    default:
      return {
        label: 'OK',
        dotClass: 'bg-amber-300/75',
        textClass: 'text-emerald-300',
      };
  }
}

const INITIAL_HUD: HudSnapshot = {
  t: -3.0,
  playing: false,
  timeScaleMode: 'auto',
  effectiveTimeScale: 1,
  vantageId: 'auto',
  autoTrackEngaged: true,
  phaseLabel: 'TERMINAL COUNTDOWN',
  phaseCode: 'ARMED',
  detonated: false,
  fireballRadiusM: 0,
  temperatureK: 292,
  shockRadiusM: 0,
  shockMach: 1,
  cloudTopM: 0,
  cameraDistM: 128,
  cameraArrivalS: 0.025,
  cameraPeakPsi: 420,
  shockHitCamera: false,
  shockImpactFlash: 0,
  cameraInsideFireball: false,
  possessedId: null,
  possessedName: null,
  possessedSite: null,
  possessedStatus: null,
  possessedCause: null,
  hoveredPerson: null,
  casualties: {
    alive: INITIAL_DESERT_PEOPLE.length,
    injured: 0,
    dead: 0,
    vaporized: 0,
  },
  peopleStates: {},
  fire: {
    activeFireCount: 0,
    firestormCount: 0,
    firestormNames: [],
    forestBurnIntensity: 0,
    wildfireReachM: 0,
  },
  flightActive: false,
  flightCamMode: 'chase',
  planeAltitudeM: 0,
  planeSpeedMs: 0,
  planeHeadingDeg: 0,
  planeThrottlePct: 65,
  planeBankDeg: 0,
  activeRecCamId: null,
  recSignalLost: false,
  recStaticLevel: 0,
  pipEnabled: false,
  pipCamId: 'fastax',
  pipSignalLost: false,
  mapId: 'desert',
  mapLabel: 'Jornada Desert',
  yieldId: 'trinity',
  yieldKt: 21.0,
  yieldName: 'TRINITY',
  yieldDisplay: '21.0 KT',
  muted: false,
};

export function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<TrinityEngine | null>(null);
  const pipScreenRef = useRef<HTMLDivElement | null>(null);
  const [hud, setHud] = useState<HudSnapshot>(INITIAL_HUD);
  const [showData, setShowData] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 768 : true
  );
  const [showHint, setShowHint] = useState(true);
  const [showPeople, setShowPeople] = useState(false);
  const [showCams, setShowCams] = useState(false);
  const topRightMenuRef = useRef<HTMLDivElement | null>(null);
  const simTimeRef = useRef(-3.0);
  simTimeRef.current = hud.t;
  const mapIdRef = useRef<MapId>(hud.mapId);
  mapIdRef.current = hud.mapId;
  const pipCamIdRef = useRef<RecCameraId>(hud.pipCamId);
  pipCamIdRef.current = hud.pipCamId;

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const engine = new TrinityEngine(
      el,
      (snap) => setHud(snap),
      () => setShowHint(false)
    );
    engineRef.current = engine;

    const hintTimer = window.setTimeout(() => setShowHint(false), 6200);

    return () => {
      window.clearTimeout(hintTimer);
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  const handleTogglePlay = useCallback(() => {
    engineRef.current?.togglePlay();
  }, []);

  const handleReset = useCallback(() => {
    engineRef.current?.reset();
  }, []);

  const handleVantage = useCallback((id: VantageId) => {
    setShowPeople(false);
    setShowCams(false);
    engineRef.current?.setVantage(id);
  }, []);

  const handlePossess = useCallback((id: string) => {
    setShowPeople(false);
    setShowCams(false);
    engineRef.current?.possessPerson(id);
  }, []);

  const handleRelease = useCallback(() => {
    setShowPeople(false);
    engineRef.current?.releasePerson();
  }, []);

  const handleToggleFlight = useCallback(() => {
    setShowPeople(false);
    setShowCams(false);
    engineRef.current?.toggleFlight();
  }, []);

  const handleToggleFlightCam = useCallback(() => {
    engineRef.current?.toggleFlightCameraMode();
  }, []);

  const handleTimeScale = useCallback((mode: TimeScaleMode) => {
    engineRef.current?.setTimeScaleMode(mode);
  }, []);

  const handleToggleMute = useCallback(() => {
    engineRef.current?.toggleMute();
  }, []);

  const handleScrub = useCallback((u: number) => {
    engineRef.current?.setTime(sliderToTime(u));
  }, []);

  const handleYieldChange = useCallback((id: NukeYieldId) => {
    engineRef.current?.setYield(id);
  }, []);

  const handleMapChange = useCallback((id: MapId) => {
    setShowPeople(false);
    setShowCams(false);
    engineRef.current?.setMap(id);
  }, []);

  const handleSelectRecCam = useCallback((id: RecCameraId | null) => {
    setShowPeople(false);
    setShowCams(false);
    engineRef.current?.setRecCamera(id);
  }, []);

  const handleTogglePip = useCallback(() => {
    engineRef.current?.setPipEnabled(!hud.pipEnabled);
  }, [hud.pipEnabled]);

  const handleSelectPipCam = useCallback((id: RecCameraId) => {
    engineRef.current?.setPipCamera(id);
    engineRef.current?.setPipEnabled(true);
  }, []);

  const handleCyclePipCam = useCallback(
    (dir: 1 | -1 = 1) => {
      const cams = getRecordingCamerasForMap(mapIdRef.current);
      if (cams.length === 0) return;
      const idx = Math.max(
        0,
        cams.findIndex((c) => c.id === hud.pipCamId)
      );
      const next = cams[(idx + dir + cams.length) % cams.length];
      if (next) engineRef.current?.setPipCamera(next.id);
    },
    [hud.pipCamId]
  );

  useEffect(() => {
    if (!showPeople && !showCams) return;
    const onOutside = (event: PointerEvent) => {
      if (topRightMenuRef.current && !topRightMenuRef.current.contains(event.target as Node)) {
        setShowPeople(false);
        setShowCams(false);
      }
    };
    window.addEventListener('pointerdown', onOutside);
    return () => window.removeEventListener('pointerdown', onOutside);
  }, [showPeople, showCams]);

  // Keep WebGL PiP scissor viewport synced with the corner CRT monitor frame
  useEffect(() => {
    const syncViewport = () => {
      const el = pipScreenRef.current;
      const eng = engineRef.current;
      if (!eng) return;
      if (!el || !hud.pipEnabled || hud.activeRecCamId) {
        eng.setPipViewport(0, 0, 0, 0);
        return;
      }
      const rect = el.getBoundingClientRect();
      eng.setPipViewport(rect.left, window.innerHeight - rect.bottom, rect.width, rect.height);
    };

    syncViewport();
    const el = pipScreenRef.current;
    const ro = el ? new ResizeObserver(syncViewport) : null;
    if (el && ro) ro.observe(el);
    window.addEventListener('resize', syncViewport);
    return () => {
      ro?.disconnect();
      window.removeEventListener('resize', syncViewport);
      engineRef.current?.setPipViewport(0, 0, 0, 0);
    };
  }, [hud.pipEnabled, hud.activeRecCamId]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        if (e.code !== 'Space') return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        engineRef.current?.togglePlay();
      } else if (e.key === 'Escape') {
        setShowPeople(false);
        setShowCams(false);
        engineRef.current?.setRecCamera(null);
      } else if (e.key === 'p' || e.key === 'P') {
        setShowCams(false);
        setShowPeople((v) => !v);
      } else if (e.key === 'c' || e.key === 'C') {
        setShowPeople(false);
        setShowCams((v) => !v);
      } else if (e.key === 'b' || e.key === 'B') {
        setShowPeople(false);
        setShowCams(false);
        engineRef.current?.toggleFlight();
      } else if (e.key === 'f' || e.key === 'F') {
        if (!engineRef.current?.isPossessing() && !engineRef.current?.isFlying()) {
          engineRef.current?.possessNearestPerson();
        }
      } else if (e.key === 'r' || e.key === 'R') {
        engineRef.current?.reset();
      } else if (e.key === 'm' || e.key === 'M') {
        engineRef.current?.toggleMute();
      } else if (e.key === 'd' || e.key === 'D') {
        setShowData((v) => !v);
      } else if (e.key === '[' || e.key === ']') {
        const cams = getRecordingCamerasForMap(mapIdRef.current);
        if (cams.length > 0) {
          const idx = Math.max(
            0,
            cams.findIndex((c) => c.id === pipCamIdRef.current)
          );
          const dir = e.key === ']' ? 1 : -1;
          const next = cams[(idx + dir + cams.length) % cams.length];
          if (next) engineRef.current?.setPipCamera(next.id);
        }
      } else if (
        !engineRef.current?.isPossessing() &&
        !engineRef.current?.isFlying() &&
        /^[0-9savkewngtiuhSAVKEWNGTIUH]$/.test(e.key)
      ) {
        const vp = getVantagePointsForMap(mapIdRef.current).find(
          (v) => v.key.toLowerCase() === e.key.toLowerCase()
        );
        if (vp) engineRef.current?.setVantage(vp.id);
      } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        if (engineRef.current?.isPossessing() || engineRef.current?.isFlying()) return;
        e.preventDefault();
        const curU = timeToSlider(simTimeRef.current);
        const step = e.shiftKey ? 0.04 : 0.012;
        const nextU = clamp(curU + (e.key === 'ArrowRight' ? step : -step), 0, 1);
        engineRef.current?.setTime(sliderToTime(nextU));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const sliderVal = timeToSlider(hud.t);
  const zeroPos = timeToSlider(0) * 100;
  const shockMarkerPos =
    hud.cameraArrivalS <= TIME_MAX ? timeToSlider(hud.cameraArrivalS) * 100 : null;
  const shockEta = Math.max(0, hud.cameraArrivalS - hud.t);
  const isPreZeroPaused = !hud.playing && hud.t <= 0;
  const mapRecCams = getRecordingCamerasForMap(hud.mapId);
  const activeRecDef = hud.activeRecCamId
    ? mapRecCams.find((c) => c.id === hud.activeRecCamId) ?? null
    : null;
  const activeRecMeta = activeRecDef ? resolveRecordingCamera(activeRecDef, hud.mapId) : null;
  const pipCamDef = mapRecCams.find((c) => c.id === hud.pipCamId) ?? mapRecCams[0];
  const pipCamMeta = resolveRecordingCamera(pipCamDef, hud.mapId);
  const mapVantages = getVantagePointsForMap(hud.mapId);
  const mapPeople = getPeopleForMap(hud.mapId);
  const mapPeopleSites = Array.from(new Set(mapPeople.map((person) => person.site)));
  const casualtyCount = hud.casualties.injured + hud.casualties.dead + hud.casualties.vaporized;

  // Phase badge styling
  const phaseTone = !hud.detonated
    ? 'text-amber-300 border-amber-400/35 bg-amber-500/10'
    : hud.t < 0.035
    ? 'text-sky-200 border-sky-300/45 bg-sky-400/15'
    : hud.t < 2.6
    ? 'text-orange-200 border-orange-400/45 bg-orange-500/15'
    : hud.t < 28
    ? 'text-amber-200 border-amber-300/35 bg-amber-400/10'
    : 'text-stone-200 border-white/20 bg-white/10';

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#080b12]">
      {/* Full-bleed 3D WebGL Canvas */}
      <div
        ref={mountRef}
        className="absolute inset-0 w-full h-full cursor-grab active:cursor-grabbing"
      />

      {/* Whisper-subtle Fastax Optical Viewfinder Corner Brackets */}
      <div className="pointer-events-none fixed inset-3 sm:inset-4 z-10">
        <div className="absolute top-0 left-0 w-4 h-4 border-t border-l border-white/20" />
        <div className="absolute top-0 right-0 w-4 h-4 border-t border-r border-white/20" />
        <div className="absolute bottom-0 left-0 w-4 h-4 border-b border-l border-white/20" />
        <div className="absolute bottom-0 right-0 w-4 h-4 border-b border-r border-white/20" />
      </div>

      {/* A single contextual hover label, instead of permanently labeling every resident. */}
      {hud.hoveredPerson && !hud.possessedId && !hud.flightActive && !hud.activeRecCamId && (
        <div
          className="pointer-events-none fixed z-20 -translate-x-1/2 -translate-y-full rounded-md border border-amber-300/35 bg-[#10141b]/95 px-2.5 py-1.5 text-center"
          style={{ left: `${hud.hoveredPerson.x}%`, top: `${hud.hoveredPerson.y - 2}%` }}
        >
          <div className="flex items-center justify-center gap-1.5 text-[11px] font-medium text-stone-100">
            <span>{hud.hoveredPerson.name}</span>
            {hud.hoveredPerson.status !== 'alive' && (
              <span
                className={`font-mono-tech text-[9px] ${
                  statusBadgeMeta(hud.hoveredPerson.status).textClass
                }`}
              >
                [{statusBadgeMeta(hud.hoveredPerson.status).label}]
              </span>
            )}
          </div>
          <div className="font-mono-tech text-[9px] tracking-wide text-amber-200">CLICK TO POSSESS</div>
        </div>
      )}

      {/* Full-Screen Archival Recording Camera CRT Viewfinder Banner */}
      {activeRecDef && activeRecMeta && (
        <div className="pointer-events-none fixed top-4 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1.5">
          <div className="pointer-events-auto hud-glass flex items-center gap-2.5 rounded-md border border-white/20 px-3 py-1.5 font-mono-tech text-[10px] tracking-wider">
            <span className="flex items-center gap-1.5 text-red-400 font-semibold">
              <span className="h-2 w-2 rounded-full bg-red-500" />
              REC
            </span>
            <span className="text-stone-100 font-semibold">{activeRecDef.code}</span>
            <span className="text-amber-200">{activeRecMeta.label}</span>
            <span className="hidden sm:inline text-stone-400">
              {activeRecDef.resW}×{activeRecDef.resH} · {activeRecMeta.fpsLabel}
            </span>
            {hud.recSignalLost && (
              <span className="rounded bg-red-500/25 border border-red-400/50 px-1.5 py-0.5 text-[9px] text-red-200">
                SIGNAL LOST
              </span>
            )}
            <button
              type="button"
              onClick={() => handleSelectRecCam(null)}
              className="ml-1 flex items-center gap-1 rounded border border-white/20 bg-white/10 px-2 py-0.5 text-[9px] text-stone-100 hover:bg-white/20 cursor-pointer"
            >
              <X className="w-3 h-3" />
              EXIT
            </button>
          </div>
        </div>
      )}

      {(hud.possessedId || (hud.flightActive && hud.flightCamMode === 'cockpit')) && (
        <div className="pointer-events-none fixed left-1/2 top-1/2 z-10 h-3 w-3 -translate-x-1/2 -translate-y-1/2">
          <span className="absolute left-1/2 top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-stone-100/70 shadow-[0_0_5px_rgba(255,255,255,0.55)]" />
          <span className="absolute left-1/2 top-0 h-[3px] w-px -translate-x-1/2 bg-stone-100/35" />
          <span className="absolute left-1/2 bottom-0 h-[3px] w-px -translate-x-1/2 bg-stone-100/35" />
        </div>
      )}

      {/* Top-Left Compact Mission Header, Yield & Map Selector */}
      <div className="fixed top-4 left-4 sm:top-5 sm:left-5 z-20 flex flex-col gap-1.5 pointer-events-none max-w-[calc(100vw-32px)] sm:max-w-[332px]">
        <div className="hud-glass rounded-lg px-3.5 py-2.5 pointer-events-auto">
          <div className="flex items-baseline gap-2.5 flex-wrap">
            <h1 className="text-sm sm:text-base font-semibold tracking-[0.20em] text-stone-50">
              {hud.yieldName}
            </h1>
            <span className="font-mono-tech text-[10px] tracking-[0.12em] text-stone-400">
              {hud.yieldDisplay} · {hud.mapLabel.toUpperCase()}
            </span>
          </div>

          <div className="mt-1 flex items-center gap-2.5 flex-wrap">
            <span className="font-mono-tech text-lg sm:text-xl font-semibold tracking-tight text-amber-200 leading-none">
              {formatTPlus(hud.t)}
            </span>
            <span
              className={`font-mono-tech text-[9px] font-medium tracking-[0.14em] px-1.5 py-0.5 rounded border uppercase ${phaseTone}`}
            >
              {hud.phaseCode}
            </span>
          </div>

          <div className="mt-1 flex items-center gap-2 font-mono-tech text-[10px] text-stone-400 tracking-wide">
            <span>{formatMWTClock(hud.t)}</span>
            <span className="text-stone-600 hidden sm:inline">·</span>
            <span className="hidden sm:inline text-stone-400/90">{hud.phaseLabel}</span>
          </div>

          {/* Yield Size & Terrain Map Selectors */}
          <div className="mt-2 pt-2 border-t border-white/10 flex flex-col gap-1.5">
            <div className="flex items-center gap-1 flex-wrap">
              <span className="font-mono-tech text-[9px] tracking-[0.12em] text-stone-500 mr-0.5">
                YIELD
              </span>
              {NUKE_YIELDS.map((y) => {
                const active = hud.yieldId === y.id;
                return (
                  <button
                    key={y.id}
                    type="button"
                    onClick={() => handleYieldChange(y.id)}
                    title={`${y.name} (${y.yieldDisplay})`}
                    className={`px-1.5 py-0.5 rounded font-mono-tech text-[10px] transition-colors cursor-pointer border ${
                      active
                        ? 'bg-amber-400/22 text-amber-200 border-amber-300/45'
                        : 'bg-white/[0.04] text-stone-400 border-white/8 hover:text-stone-100 hover:bg-white/10'
                    }`}
                  >
                    {y.shortLabel}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1">
              <span className="font-mono-tech text-[9px] tracking-[0.12em] text-stone-500 mr-0.5">
                MAP
              </span>
              {MAP_OPTIONS.map((m) => {
                const active = hud.mapId === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => handleMapChange(m.id)}
                    title={m.subtitle}
                    className={`flex-1 px-2 py-0.5 rounded font-mono-tech text-[10px] tracking-wider transition-colors cursor-pointer border ${
                      active
                        ? 'bg-emerald-400/18 text-emerald-200 border-emerald-300/40'
                        : 'bg-white/[0.04] text-stone-400 border-white/8 hover:text-stone-100 hover:bg-white/10'
                    }`}
                  >
                    {m.shortLabel}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Top-Right Compact Controls & Collapsible Physics Telemetry */}
      <div
        ref={topRightMenuRef}
        className="fixed top-[178px] right-4 sm:top-5 sm:right-5 z-20 flex flex-col items-end gap-2"
      >
        <div className="hud-glass relative rounded-lg p-1 flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setShowCams(false);
              setShowPeople((v) => !v);
            }}
            title="Choose a resident's eye-level view (P or F for nearest)"
            aria-expanded={showPeople}
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 font-mono-tech text-[10px] tracking-wider transition-colors cursor-pointer ${
              showPeople || hud.possessedId
                ? 'border-amber-300/35 bg-amber-400/18 text-amber-200'
                : 'border-transparent text-stone-300 hover:bg-white/8 hover:text-stone-100'
            }`}
          >
            <UserRound className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">PEOPLE</span>
          </button>
          <button
            type="button"
            onClick={handleToggleFlight}
            title="Pilot the B-29 observation plane (B)"
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 font-mono-tech text-[10px] tracking-wider transition-colors cursor-pointer ${
              hud.flightActive
                ? 'border-sky-300/45 bg-sky-400/20 text-sky-200'
                : 'border-transparent text-stone-300 hover:bg-white/8 hover:text-stone-100'
            }`}
          >
            <Plane className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{hud.flightActive ? 'EXIT B-29' : 'FLY B-29'}</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setShowPeople(false);
              setShowCams((v) => !v);
            }}
            title="Archival low-res recording cameras & CRT PiP monitor (C)"
            aria-expanded={showCams}
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 font-mono-tech text-[10px] tracking-wider transition-colors cursor-pointer ${
              showCams || hud.activeRecCamId || hud.pipEnabled
                ? 'border-amber-300/35 bg-amber-400/18 text-amber-200'
                : 'border-transparent text-stone-300 hover:bg-white/8 hover:text-stone-100'
            }`}
          >
            <Video className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">CAMS</span>
          </button>
          {hud.possessedId && (
            <button
              type="button"
              onClick={handleRelease}
              title="Exit person's POV (Esc)"
              className="flex items-center gap-1 rounded-md border border-amber-300/40 bg-amber-400/12 px-2 py-1.5 font-mono-tech text-[10px] text-amber-200 transition-colors hover:bg-amber-400/25 cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span className="hidden md:inline">EXIT POV</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowData((v) => !v)}
            title="Toggle telemetry (D)"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md font-mono-tech text-[10px] tracking-wider transition-colors cursor-pointer ${
              showData
                ? 'bg-amber-400/18 text-amber-200 border border-amber-300/35'
                : 'text-stone-300 hover:bg-white/8 border border-transparent'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">DATA</span>
          </button>
          <button
            type="button"
            onClick={handleToggleMute}
            title="Toggle audio (M)"
            className="p-1.5 rounded-md text-stone-300 hover:text-stone-50 hover:bg-white/8 transition-colors cursor-pointer"
          >
            {hud.muted ? <VolumeX className="w-3.5 h-3.5 text-stone-500" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={handleReset}
            title="Reset to T − 3.0 s (R)"
            className="p-1.5 rounded-md text-stone-300 hover:text-amber-200 hover:bg-white/8 transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          {showPeople && (
            <div
              role="menu"
              aria-label="Choose a person to possess"
              className="hud-glass absolute top-[calc(100%+8px)] right-0 z-30 w-64 sm:w-72 overflow-y-auto no-scrollbar rounded-lg p-2 shadow-2xl"
              style={{ maxHeight: 'min(52vh, 410px)' }}
            >
              <div className="flex items-center justify-between gap-2 px-2 py-1.5">
                <span className="font-mono-tech text-[10px] tracking-[0.12em] text-stone-200">
                  CHOOSE A VIEWPOINT
                </span>
                <span className="font-mono-tech text-[9px] text-stone-400">
                  {hud.detonated
                    ? `${hud.casualties.alive} OK · ${casualtyCount} CAS`
                    : `${mapPeople.length} WALKERS`}
                </span>
              </div>
              {mapPeopleSites.map((site) => (
                <div key={site} className="mt-1">
                  <div className="border-t border-white/10 px-2 pt-2 pb-1 font-mono-tech text-[9px] tracking-[0.11em] text-amber-200/85 uppercase">
                    {site}
                  </div>
                  {mapPeople.filter((person) => person.site === site).map((person) => {
                    const pStatus = hud.peopleStates[person.id]?.status ?? 'alive';
                    const meta = statusBadgeMeta(pStatus);
                    return (
                      <button
                        key={person.id}
                        type="button"
                        role="menuitem"
                        onClick={() => handlePossess(person.id)}
                        className={`flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors cursor-pointer ${
                          hud.possessedId === person.id
                            ? 'bg-amber-400/20 text-amber-100'
                            : 'text-stone-300 hover:bg-white/9 hover:text-white'
                        }`}
                      >
                        <span className="flex items-center gap-2 min-w-0">
                          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${meta.dotClass}`} />
                          <span className="truncate">{person.name}</span>
                        </span>
                        {pStatus !== 'alive' && (
                          <span className={`font-mono-tech text-[9px] shrink-0 ${meta.textClass}`}>
                            {meta.label}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              ))}
              <div className="border-t border-white/10 px-2 pt-2 pb-0.5 font-mono-tech text-[9px] leading-relaxed text-stone-500">
                CLICK A WALKER IN THE WORLD OR PRESS F FOR NEAREST
              </div>
            </div>
          )}

          {showCams && (
            <div
              role="menu"
              aria-label="Archival recording cameras"
              className="hud-glass absolute top-[calc(100%+8px)] right-0 z-30 w-68 sm:w-76 overflow-y-auto no-scrollbar rounded-lg p-2 shadow-2xl"
              style={{ maxHeight: 'min(52vh, 410px)' }}
            >
              <div className="flex items-center justify-between gap-2 px-2 py-1.5 border-b border-white/10">
                <span className="font-mono-tech text-[10px] tracking-[0.12em] text-stone-200">
                  ARCHIVAL RECORDING CAMS
                </span>
                <button
                  type="button"
                  onClick={handleTogglePip}
                  className={`flex items-center gap-1 rounded px-1.5 py-0.5 font-mono-tech text-[9px] border cursor-pointer transition-colors ${
                    hud.pipEnabled
                      ? 'border-amber-300/45 bg-amber-400/20 text-amber-200'
                      : 'border-white/15 bg-white/5 text-stone-400 hover:text-stone-200'
                  }`}
                >
                  <Tv className="w-3 h-3" />
                  PiP {hud.pipEnabled ? 'ON' : 'OFF'}
                </button>
              </div>
              <div className="mt-1 space-y-1">
                {mapRecCams.map((cam) => {
                  const meta = resolveRecordingCamera(cam, hud.mapId);
                  const isFull = hud.activeRecCamId === cam.id;
                  const isPip = hud.pipEnabled && hud.pipCamId === cam.id && !hud.activeRecCamId;
                  return (
                    <div
                      key={cam.id}
                      className={`flex items-center gap-1 rounded-md px-1.5 py-1 transition-colors border ${
                        isFull
                          ? 'bg-amber-400/20 border-amber-300/40'
                          : 'border-transparent hover:bg-white/7'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSelectRecCam(isFull ? null : cam.id)}
                        className="flex-1 text-left min-w-0 cursor-pointer"
                      >
                        <div className="flex items-center gap-1.5 font-mono-tech text-[10px] text-stone-100">
                          <span className="text-amber-300">{cam.code}</span>
                          <span className="truncate font-medium">{meta.label}</span>
                        </div>
                        <div className="font-mono-tech text-[9px] text-stone-400">
                          {cam.resW}×{cam.resH} · {meta.fpsLabel}
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSelectPipCam(cam.id)}
                        title="Monitor in corner PiP window"
                        className={`shrink-0 rounded px-1.5 py-0.5 font-mono-tech text-[9px] border cursor-pointer transition-colors ${
                          isPip
                            ? 'border-amber-300/50 bg-amber-400/22 text-amber-200'
                            : 'border-white/12 bg-white/5 text-stone-400 hover:text-stone-100'
                        }`}
                      >
                        PiP
                      </button>
                    </div>
                  );
                })}
              </div>
              {hud.activeRecCamId && (
                <button
                  type="button"
                  onClick={() => handleSelectRecCam(null)}
                  className="mt-2 w-full rounded-md border border-white/15 bg-white/8 py-1.5 font-mono-tech text-[10px] text-stone-200 hover:bg-white/15 cursor-pointer"
                >
                  RETURN TO MAIN CAMERA (ESC)
                </button>
              )}
            </div>
          )}
        </div>

        {showData && !showPeople && !showCams && (
          <div className="hud-glass rounded-lg px-3 py-2.5 w-52 sm:w-56 font-mono-tech text-[10px] space-y-1.5">
            <TelemetryRow
              label="FIREBALL R"
              value={hud.detonated ? formatDistance(hud.fireballRadiusM) : '—'}
              accent={hud.detonated && hud.t < 2}
            />
            <TelemetryRow
              label="APPARENT T"
              value={formatTemp(hud.temperatureK)}
              accent={hud.temperatureK > 3000}
            />
            <TelemetryRow
              label="SHOCK R"
              value={
                hud.detonated
                  ? `${formatDistance(hud.shockRadiusM)} · M${hud.shockMach.toFixed(hud.shockMach >= 10 ? 0 : 2)}`
                  : '—'
              }
            />
            <TelemetryRow
              label="CLOUD TOP"
              value={hud.detonated ? formatDistance(hud.cloudTopM) : '30 m (tower)'}
            />
            <div className="h-px bg-white/10 my-1" />
            <TelemetryRow label="CAM RANGE" value={formatDistance(hud.cameraDistM)} />
            <TelemetryRow label="PEAK ΔP" value={formatPsi(hud.cameraPeakPsi)} />
            <TelemetryRow
              label="SHOCK ETA"
              value={
                !hud.detonated
                  ? `T+${hud.cameraArrivalS.toFixed(hud.cameraArrivalS < 1 ? 3 : 2)}s`
                  : hud.shockHitCamera
                  ? 'ARRIVED'
                  : `−${shockEta.toFixed(shockEta < 1 ? 2 : 1)} s`
              }
              highlight={
                hud.shockHitCamera
                  ? 'text-orange-300 font-semibold'
                  : hud.detonated
                  ? 'text-sky-300'
                  : 'text-stone-300'
              }
            />
            {hud.detonated && (
              <>
                <div className="h-px bg-white/10 my-1" />
                <TelemetryRow
                  label="PERSONNEL"
                  value={`${hud.casualties.alive} OK · ${hud.casualties.injured} INJ · ${hud.casualties.dead + hud.casualties.vaporized} KIA`}
                  highlight={casualtyCount > 0 ? 'text-orange-300' : 'text-emerald-300'}
                />
                {hud.fire.activeFireCount > 0 && (
                  <TelemetryRow
                    label="FIRES"
                    value={
                      hud.fire.firestormCount > 0
                        ? `${hud.fire.activeFireCount} ZONES · ${hud.fire.firestormCount} STORM${hud.fire.firestormCount > 1 ? 'S' : ''}`
                        : `${hud.fire.activeFireCount} ACTIVE`
                    }
                    highlight={hud.fire.firestormCount > 0 ? 'text-orange-300 font-semibold' : 'text-amber-200'}
                  />
                )}
                {hud.fire.wildfireReachM > 0 && hud.fire.forestBurnIntensity > 0.02 && (
                  <TelemetryRow
                    label="WILDFIRE R"
                    value={formatDistance(hud.fire.wildfireReachM)}
                    accent={hud.fire.forestBurnIntensity > 0.35}
                  />
                )}
              </>
            )}
          </div>
        )}
      </div>

      {/* Corner Low-Res Archival PiP CRT Monitor */}
      {hud.pipEnabled && !hud.activeRecCamId && (
        <div className="fixed bottom-[168px] left-3 sm:bottom-[156px] sm:left-5 z-20 w-48 sm:w-60 rounded-lg border border-white/25 bg-[#090c12] shadow-2xl overflow-hidden">
          <div className="flex items-center justify-between gap-1.5 border-b border-white/12 bg-[#0d121b] px-2 py-1 font-mono-tech text-[9px]">
            <div className="flex items-center gap-1.5 min-w-0">
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-red-500" />
              <span className="truncate text-amber-200 font-medium">
                {pipCamDef.code} · {pipCamMeta.label}
              </span>
            </div>
            <div className="flex items-center gap-0.5 shrink-0">
              <button
                type="button"
                onClick={() => handleCyclePipCam(-1)}
                title="Previous archival camera ([)"
                className="rounded p-0.5 text-stone-400 hover:bg-white/10 hover:text-stone-100 cursor-pointer"
              >
                <ChevronLeft className="w-3 h-3" />
              </button>
              <button
                type="button"
                onClick={() => handleCyclePipCam(1)}
                title="Next archival camera (])"
                className="rounded p-0.5 text-stone-400 hover:bg-white/10 hover:text-stone-100 cursor-pointer"
              >
                <ChevronRight className="w-3 h-3" />
              </button>
              <button
                type="button"
                onClick={() => handleSelectRecCam(pipCamDef.id)}
                title="Expand full screen"
                className="rounded p-0.5 text-stone-400 hover:bg-white/10 hover:text-stone-100 cursor-pointer"
              >
                <Maximize2 className="w-2.5 h-2.5" />
              </button>
              <button
                type="button"
                onClick={() => engineRef.current?.setPipEnabled(false)}
                title="Close PiP monitor"
                className="rounded p-0.5 text-stone-400 hover:bg-white/10 hover:text-stone-100 cursor-pointer"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          </div>
          <div ref={pipScreenRef} className="relative w-full aspect-video bg-transparent">
            <div className="pointer-events-none absolute top-1 left-1.5 font-mono-tech text-[8px] text-white/75 drop-shadow">
              {pipCamDef.resW}×{pipCamDef.resH}
            </div>
            {hud.pipSignalLost && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <span className="rounded bg-black/75 border border-red-400/50 px-1.5 py-0.5 font-mono-tech text-[9px] tracking-wider text-red-300">
                  SIGNAL LOST
                </span>
              </div>
            )}
          </div>
        </div>
      )}

      {((hud.possessedId && hud.possessedStatus !== 'dead' && hud.possessedStatus !== 'vaporized') ||
        hud.flightActive) && (
        <div className="fixed bottom-[164px] left-4 z-20 grid grid-cols-3 gap-1.5 sm:hidden">
          {[
            { code: 'KeyW', label: hud.flightActive ? 'UP' : 'W', col: 'col-start-2' },
            { code: 'KeyA', label: 'A', col: 'col-start-1' },
            { code: 'KeyS', label: hud.flightActive ? 'DN' : 'S', col: '' },
            { code: 'KeyD', label: 'D', col: '' },
            ...(hud.flightActive ? [{ code: 'ShiftLeft', label: 'JET', col: 'col-span-3 w-full' }] : []),
          ].map((key) => (
            <button
              key={key.code}
              type="button"
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                engineRef.current?.setMovementInput(key.code, true);
              }}
              onPointerUp={() => engineRef.current?.setMovementInput(key.code, false)}
              onPointerCancel={() => engineRef.current?.setMovementInput(key.code, false)}
              onLostPointerCapture={() => engineRef.current?.setMovementInput(key.code, false)}
              style={{ touchAction: 'none' }}
              className={`hud-glass flex h-9 ${key.code === 'ShiftLeft' ? 'w-full' : 'w-9'} items-center justify-center rounded-md font-mono-tech text-[10px] text-amber-100 active:bg-amber-400/25 ${key.col}`}
            >
              {key.label}
            </button>
          ))}
        </div>
      )}

      {/* Bottom-Center Dock: Status Pills + Vantage Selector + Timeline */}
      <div className="fixed bottom-3.5 sm:bottom-5 left-1/2 -translate-x-1/2 z-20 w-[calc(100%-24px)] max-w-[920px] flex flex-col items-center gap-2 pointer-events-none">
        {/* Contextual Transient Status Pills */}
        <div className="flex items-center justify-center gap-2 flex-wrap min-h-[24px]">
          {hud.shockImpactFlash > 0.08 && (
            <div className="hud-glass-subtle px-2.5 py-1 rounded-full border-orange-400/55 bg-orange-500/20 font-mono-tech text-[10px] tracking-[0.14em] text-orange-200 font-medium">
              SHOCKWAVE IMPACT · {formatPsi(hud.cameraPeakPsi).toUpperCase()}
            </div>
          )}

          {hud.detonated &&
            !hud.shockHitCamera &&
            hud.cameraDistM > 320 &&
            hud.shockImpactFlash <= 0.08 && (
              <div className="hud-glass-subtle px-2.5 py-1 rounded-full border-sky-300/30 font-mono-tech text-[10px] tracking-[0.12em] text-sky-200/95">
                SILENT FLASH · SHOCKWAVE IN {shockEta.toFixed(1)} s
              </div>
            )}

          {hud.detonated && hud.fire.firestormCount > 0 && hud.shockImpactFlash <= 0.08 && (
            <div className="hud-glass-subtle px-2.5 py-1 rounded-full border-orange-400/45 bg-orange-500/15 font-mono-tech text-[10px] tracking-[0.12em] text-orange-200">
              FIRESTORM · {hud.fire.firestormNames.slice(0, 2).join(' · ')}
            </div>
          )}

          {hud.cameraInsideFireball && (
            <button
              type="button"
              onClick={() => handleVantage('auto')}
              className="pointer-events-auto hud-glass-subtle px-2.5 py-1 rounded-full border-amber-300/45 bg-amber-500/15 font-mono-tech text-[10px] tracking-[0.1em] text-amber-200 hover:bg-amber-500/25 transition-colors cursor-pointer"
            >
              INSIDE FIREBALL · SWITCH TO AUTO-TRACK
            </button>
          )}

          {hud.vantageId === 'auto' && !hud.autoTrackEngaged && (
            !hud.possessedId &&
            !hud.flightActive &&
            <button
              type="button"
              onClick={() => handleVantage('auto')}
              className="pointer-events-auto hud-glass-subtle flex items-center gap-1.5 px-2.5 py-1 rounded-full border-white/15 font-mono-tech text-[10px] tracking-[0.1em] text-stone-300 hover:text-amber-200 hover:border-amber-300/40 transition-colors cursor-pointer"
            >
              <Crosshair className="w-3 h-3" />
              FREE ORBIT · RE-LOCK TRACK
            </button>
          )}

          {hud.flightActive && (
            <div className="pointer-events-auto hud-glass-subtle flex items-center gap-2 rounded-full border-sky-300/35 px-3 py-1 font-mono-tech text-[10px] tracking-wide text-stone-200 flex-wrap justify-center">
              <span className="h-1.5 w-1.5 rounded-full bg-sky-300" />
              <span className="text-sky-200 font-semibold">B-29 PILOT</span>
              <span className="text-stone-300">
                ALT {formatDistance(hud.planeAltitudeM)} · {Math.round(hud.planeSpeedMs)} m/s · THR{' '}
                {hud.planeThrottlePct}% · BANK {hud.planeBankDeg >= 0 ? `+${hud.planeBankDeg}` : hud.planeBankDeg}° · HDG{' '}
                {String(hud.planeHeadingDeg).padStart(3, '0')}°
              </span>
              <button
                type="button"
                onClick={handleToggleFlightCam}
                className="rounded border border-sky-300/35 bg-sky-400/15 px-1.5 py-0.5 text-[9px] text-sky-100 hover:bg-sky-400/30 cursor-pointer"
              >
                {hud.flightCamMode === 'chase' ? 'CHASE (V)' : 'COCKPIT (V)'}
              </button>
              <span className="hidden md:inline text-stone-400">
                WASD/Arrows Steer · Q/E Throttle · Shift WEP · Drag Orbit View · V Cam · Esc Exit
              </span>
            </div>
          )}

          {hud.possessedId && (
            <div className="hud-glass-subtle flex items-center gap-2 rounded-full border-amber-300/30 px-3 py-1 font-mono-tech text-[10px] tracking-wide text-stone-200">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  hud.possessedStatus ? statusBadgeMeta(hud.possessedStatus).dotClass : 'bg-amber-300'
                }`}
              />
              <span className="text-amber-200">POV: {hud.possessedName?.toUpperCase()}</span>
              {hud.possessedStatus && hud.possessedStatus !== 'alive' && (
                <span
                  className={`rounded border border-white/15 bg-black/40 px-1.5 py-0.5 text-[9px] font-semibold ${
                    statusBadgeMeta(hud.possessedStatus).textClass
                  }`}
                >
                  {statusBadgeMeta(hud.possessedStatus).label}
                  {hud.possessedCause ? ` · ${hud.possessedCause.toUpperCase()}` : ''}
                </span>
              )}
              <span className="hidden sm:inline text-stone-500">/</span>
              <span className="hidden sm:inline text-stone-400">
                {hud.possessedSite} · WASD walk · Drag to look · Shift run · Esc exit
              </span>
              <span className="sm:hidden text-stone-400">Drag look · Esc exit</span>
            </div>
          )}

          {showHint && !hud.detonated && !hud.possessedId && !hud.flightActive && !hud.activeRecCamId && (
            <div className="hud-glass-subtle px-3 py-1 rounded-full font-mono-tech text-[10px] tracking-wide text-stone-300/85 transition-opacity duration-700">
              Drag to orbit · Space to detonate · B fly B-29 · C archival cams · P for people
            </div>
          )}
        </div>

        {/* Row 1: Historical Vantage Point Chips */}
        <div className="pointer-events-auto hud-glass rounded-lg p-1 flex items-center gap-1 max-w-full overflow-x-auto no-scrollbar">
          {mapVantages.map((vp) => {
            const active =
              !hud.possessedId && !hud.flightActive && !hud.activeRecCamId && hud.vantageId === vp.id;
            return (
              <button
                key={vp.id}
                type="button"
                onClick={() => handleVantage(vp.id)}
                className={`flex items-center gap-1.5 px-2 py-1.5 rounded-md whitespace-nowrap transition-all cursor-pointer border ${
                  active
                    ? 'bg-amber-400/18 border-amber-300/45 text-amber-100 shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]'
                    : 'bg-transparent border-transparent text-stone-300 hover:text-stone-50 hover:bg-white/7'
                }`}
              >
                <span
                  className={`font-mono-tech text-[9px] px-1 rounded ${
                    active ? 'bg-amber-300/25 text-amber-200' : 'bg-white/8 text-stone-500'
                  }`}
                >
                  {vp.key}
                </span>
                <span className="text-[11px] sm:text-xs font-medium tracking-wide">{vp.label}</span>
                <span className="font-mono-tech text-[9px] text-stone-400 hidden md:inline">
                  {vp.sublabel}
                </span>
              </button>
            );
          })}
        </div>

        {/* Row 2: Transport + Piecewise-Log Timeline + Time-Scale */}
        <div className="pointer-events-auto hud-glass rounded-xl px-3 py-2.5 w-full flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5 sm:gap-3.5">
          {/* Play / Detonate / Pause */}
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={handleTogglePlay}
              className={`flex items-center justify-center gap-1.5 h-9 px-3.5 rounded-lg font-mono-tech text-[11px] font-semibold tracking-[0.12em] transition-all cursor-pointer border ${
                isPreZeroPaused
                  ? 'bg-amber-500/90 hover:bg-amber-400 text-stone-950 border-amber-200/70 animate-detonate'
                  : hud.playing
                  ? 'bg-white/14 hover:bg-white/20 text-stone-100 border-white/25'
                  : 'bg-amber-400/20 hover:bg-amber-400/30 text-amber-200 border-amber-300/45'
              }`}
            >
              {hud.playing ? (
                <>
                  <Pause className="w-3.5 h-3.5 fill-current" />
                  <span>PAUSE</span>
                </>
              ) : isPreZeroPaused ? (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>DETONATE</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>PLAY</span>
                </>
              )}
            </button>

            {/* Mobile compact time-scale selector */}
            <div className="flex sm:hidden items-center ml-auto gap-0.5 bg-white/5 rounded-md p-0.5 border border-white/10">
              {(['auto', '0.02', '1', '5', '50'] as TimeScaleMode[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => handleTimeScale(m)}
                  className={`px-2 py-1 rounded font-mono-tech text-[10px] ${
                    hud.timeScaleMode === m
                      ? 'bg-amber-400/25 text-amber-200'
                      : 'text-stone-400'
                  }`}
                >
                  {m === 'auto' ? 'AUTO' : `${m}×`}
                </button>
              ))}
            </div>
          </div>

          {/* Piecewise-Logarithmic Timeline Scrubber */}
          <div className="flex-1 flex flex-col justify-center min-w-0 pt-0.5">
            <div className="relative h-5 flex items-center">
              {/* Base track */}
              <div className="absolute inset-x-0 h-[3px] rounded-full bg-white/14 overflow-hidden">
                {/* Pre-zero segment subtle tint */}
                <div
                  className="absolute top-0 bottom-0 left-0 bg-white/12"
                  style={{ width: `${zeroPos}%` }}
                />
                {/* Filled progress */}
                <div
                  className="absolute top-0 bottom-0 left-0 bg-gradient-to-r from-amber-500/80 via-amber-300 to-orange-300"
                  style={{ width: `${sliderVal * 100}%` }}
                />
              </div>

              {/* T = 0 detonation hairline */}
              <div
                className="pointer-events-none absolute top-1/2 -translate-y-1/2 w-[1.5px] h-3 bg-white/75 rounded-full"
                style={{ left: `${zeroPos}%` }}
              />

              {/* Current vantage point shockwave arrival marker */}
              {shockMarkerPos !== null && hud.cameraDistM > 50 && (
                <div
                  title={`Shockwave arrives at camera: T+${hud.cameraArrivalS.toFixed(2)}s`}
                  className="pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2 h-2 rotate-45 bg-sky-300 border border-stone-950 shadow-[0_0_8px_rgba(125,211,252,0.9)]"
                  style={{ left: `${shockMarkerPos}%` }}
                />
              )}

              <input
                type="range"
                min={0}
                max={1}
                step={0.0002}
                value={sliderVal}
                aria-label="Simulation time scrubber (logarithmic)"
                onChange={(e: React.ChangeEvent<HTMLInputElement>) =>
                  handleScrub(parseFloat(e.target.value))
                }
                className="trinity-slider relative z-10 w-full h-5"
              />
            </div>

            {/* Clickable logarithmic milestone ticks */}
            <div className="relative h-3.5 mt-0.5 select-none">
              {TIMELINE_TICKS.map((tick) => (
                <button
                  key={tick.label}
                  type="button"
                  onClick={() => engineRef.current?.setTime(tick.time)}
                  style={{
                    left: `${tick.pos * 100}%`,
                    transform:
                      tick.pos === 0
                        ? 'translateX(0%)'
                        : tick.pos === 1
                        ? 'translateX(-100%)'
                        : 'translateX(-50%)',
                  }}
                  className={`absolute top-0 font-mono-tech text-[9px] leading-none transition-colors cursor-pointer hover:text-amber-200 ${
                    tick.major ? 'text-stone-300 font-medium' : 'text-stone-500 hidden sm:inline'
                  }`}
                >
                  {tick.label}
                </button>
              ))}
            </div>
          </div>

          {/* Desktop Time-Scale Selector */}
          <div className="hidden sm:flex items-center gap-0.5 shrink-0 bg-white/[0.04] rounded-lg p-0.5 border border-white/10">
            {TIME_SCALE_OPTIONS.map((opt) => {
              const active = hud.timeScaleMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleTimeScale(opt.id)}
                  title={
                    opt.id === 'auto'
                      ? 'Adaptive time scale: stretches Fastax milliseconds, then runs real-time'
                      : `Run at ${opt.label} wall-clock time`
                  }
                  className={`px-2 py-1.5 rounded-md font-mono-tech text-[10px] tracking-tight transition-colors cursor-pointer whitespace-nowrap ${
                    active
                      ? 'bg-amber-400/22 text-amber-200 border border-amber-300/35'
                      : 'text-stone-400 hover:text-stone-100 hover:bg-white/6 border border-transparent'
                  }`}
                >
                  {opt.id === 'auto' && active && hud.detonated
                    ? `AUTO ${formatScale(hud.effectiveTimeScale)}`
                    : opt.id === '1'
                    ? '1×'
                    : opt.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

function TelemetryRow({
  label,
  value,
  accent,
  highlight,
}: {
  label: string;
  value: string;
  accent?: boolean;
  highlight?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-2 leading-tight">
      <span className="text-stone-500 tracking-[0.1em]">{label}</span>
      <span
        className={
          highlight ?? (accent ? 'text-amber-200 font-medium' : 'text-stone-200')
        }
      >
        {value}
      </span>
    </div>
  );
}

export default App;
