import * as THREE from 'three';
import { BURST_HEIGHT_M, BlastState, MapId, clamp, mulberry32 } from './physics';

const SKY_VERT = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldDir = normalize(position);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_FRAG = /* glsl */ `
  uniform float uWallTime;
  uniform float uDawnProgress;
  uniform float uValleyMode;
  uniform float uCityMode;
  uniform vec3 uZenithCol;
  uniform vec3 uHorizonWest;
  uniform vec3 uHorizonEast;
  uniform vec3 uFireballDir;
  uniform vec3 uFireballColor;
  uniform float uFlashIntensity;
  uniform float uVioletGlow;

  varying vec3 vWorldDir;

  float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float elev = clamp(dir.y, 0.0, 1.0);

    // Directional horizon gradient: cool slate-indigo west, rose-amber/misty teal dawn east (+X)
    float eastness = smoothstep(-0.35, 0.85, dir.x);
    vec3 horizon = mix(uHorizonWest, uHorizonEast, eastness);

    // Faint warm sodium-vapor urban skyglow along the metropolitan horizon before dawn
    if (uCityMode > 0.5) {
      float cityGlow = exp(-elev * 13.5) * (1.0 - clamp(uFlashIntensity * 1.8, 0.0, 0.82)) * (1.0 - uDawnProgress * 0.45);
      horizon += vec3(0.32, 0.19, 0.09) * cityGlow;
    }

    // Crisp dawn solar crest glowing behind the eastern ridge
    vec3 sunDir = normalize(vec3(0.95, 0.06, -0.22));
    float sunDot = max(0.0001, dot(dir, sunDir));
    float dawnCrest = pow(sunDot, 10.0) * exp(-elev * 9.5) * mix(0.55, 1.05, uDawnProgress);
    vec3 sunCrestCol = mix(vec3(1.0, 0.62, 0.34), vec3(0.96, 0.74, 0.46), uValleyMode);
    horizon += sunCrestCol * dawnCrest;

    // Mid-sky transition band
    vec3 midDesert = mix(vec3(0.11, 0.17, 0.30), vec3(0.28, 0.25, 0.34), eastness * 0.65 + uDawnProgress * 0.25);
    vec3 midValley = mix(vec3(0.10, 0.20, 0.29), vec3(0.24, 0.31, 0.37), eastness * 0.65 + uDawnProgress * 0.25);
    vec3 midCity = mix(vec3(0.10, 0.15, 0.27), vec3(0.27, 0.23, 0.31), eastness * 0.65 + uDawnProgress * 0.25);
    vec3 midSky = mix(mix(midDesert, midValley, uValleyMode), midCity, uCityMode);
    vec3 col = mix(horizon, midSky, smoothstep(0.0, 0.20, elev));
    col = mix(col, uZenithCol, smoothstep(0.16, 0.72, elev));

    // Subtle below-horizon ground reflection fill
    if (dir.y < 0.0) {
      col = mix(horizon, vec3(0.05, 0.05, 0.06), 1.0 - smoothstep(-0.25, 0.0, dir.y));
    }

    // Crisp twinkling pre-dawn stars in upper dome (dimmed by dawn glow & nuclear flash)
    float starMask = smoothstep(0.10, 0.38, elev) * (1.0 - eastness * 0.45 * (1.0 - elev)) *
                     (1.0 - clamp(uFlashIntensity * 3.8, 0.0, 1.0)) * (1.0 - uDawnProgress * 0.42);
    if (starMask > 0.01) {
      vec3 cell = floor(dir * 290.0);
      float h = hash31(cell);
      if (h > 0.9955) {
        vec3 center = normalize(cell + 0.5);
        float d = length(dir - center) * 290.0;
        float core = 1.0 - smoothstep(0.0, 0.34, d);
        float twinkle = 0.68 + 0.32 * sin(uWallTime * (2.2 + fract(h * 73.1) * 4.5) + h * 100.0);
        vec3 sCol = mix(vec3(0.78, 0.86, 1.0), vec3(1.0, 0.90, 0.78), fract(h * 19.7));
        col += sCol * core * twinkle * starMask * (0.65 + fract(h * 41.3) * 1.05);
      }
    }

    // All-sky atmospheric Rayleigh/Mie nuclear flash scattering
    if (uFlashIntensity > 0.001) {
      float bDot = max(0.0001, dot(dir, normalize(uFireballDir)));
      float mieHalo = pow(bDot, 3.5) * 1.15 + pow(bDot, 18.0) * 1.45;
      float horizonScatter = exp(-elev * 2.8) * 0.85 + 0.32;
      vec3 scatter = uFireballColor * uFlashIntensity * (horizonScatter * 0.82 + mieHalo * 0.68);
      col += scatter * 0.98;
      // Signature faint violet-magenta ionized-air twilight dome glow
      col += vec3(0.46, 0.22, 0.78) * uVioletGlow * (0.28 + 0.72 * pow(bDot, 2.2)) * 0.56;
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

export interface EnvironmentSystem {
  group: THREE.Group;
  fogWest: THREE.Color;
  fogEast: THREE.Color;
  fogZenith: THREE.Color;
  update: (blast: BlastState, wallTime: number, cameraPos: THREE.Vector3, dawnProgress: number) => void;
  dispose: () => void;
}

export function createEnvironmentSystem(mapId: MapId = 'desert'): EnvironmentSystem {
  const isValley = mapId === 'river_valley';
  const isCity = mapId === 'city';
  const group = new THREE.Group();
  group.name = isCity ? 'CityAtmosphere' : isValley ? 'ValleyAtmosphere' : 'DesertAtmosphere';

  const fogWest = new THREE.Color(isValley ? 0x1b2b34 : isCity ? 0x1e2638 : 0x1f2a3f);
  const fogEast = new THREE.Color(isValley ? 0x5c584e : isCity ? 0x744d40 : 0x7c4b39);
  const fogZenith = new THREE.Color(isValley ? 0x0a1622 : isCity ? 0x091122 : 0x0b1326);

  const skyUniforms = {
    uWallTime: { value: 0 },
    uDawnProgress: { value: 0 },
    uValleyMode: { value: isValley ? 1.0 : 0.0 },
    uCityMode: { value: isCity ? 1.0 : 0.0 },
    uZenithCol: { value: fogZenith.clone() },
    uHorizonWest: { value: fogWest.clone() },
    uHorizonEast: { value: fogEast.clone() },
    uFireballDir: { value: new THREE.Vector3(0, 0.05, -1) },
    uFireballColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFlashIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
  };

  // Large 280 km radius dome so even 61 km tall / 84 km wide 50 Mt clouds remain enclosed
  const skyGeo = new THREE.SphereGeometry(280000, 48, 32);
  const skyMat = new THREE.ShaderMaterial({
    vertexShader: SKY_VERT,
    fragmentShader: SKY_FRAG,
    uniforms: skyUniforms,
    side: THREE.BackSide,
    depthWrite: false,
  });
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.frustumCulled = false;
  skyMesh.renderOrder = -10;
  group.add(skyMesh);

  // ---- Distant Layered Microvoxel Storm-Remnant & Valley Mist Clouds ----
  const rand = mulberry32(isValley ? 91450716 : 7161945);
  const cloudClusterCount = isValley ? 62 : 48;
  const blocksPerCluster = 18;
  const totalBlocks = cloudClusterCount * blocksPerCluster;

  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = boxGeo.index;
  instGeo.attributes.position = boxGeo.attributes.position;
  instGeo.attributes.normal = boxGeo.attributes.normal;

  const cOffsets = new Float32Array(totalBlocks * 3);
  const cScales = new Float32Array(totalBlocks * 3);
  let k = 0;
  for (let c = 0; c < cloudClusterCount; c++) {
    const ang = rand() * Math.PI * 2;
    const dist = 9500 + rand() * 58000;
    const cx = Math.cos(ang) * dist;
    const cz = Math.sin(ang) * dist;
    const cy = (isValley ? 2600 : 3200) + rand() * 2800;
    const span = 1600 + rand() * 3400;
    for (let b = 0; b < blocksPerCluster; b++) {
      const ox = (rand() - 0.5) * span;
      const oz = (rand() - 0.5) * span * 0.72;
      const centerWeight = 1.0 - clamp(Math.hypot(ox, oz) / (span * 0.6), 0, 1);
      const oy = (rand() - 0.35) * (140 + centerWeight * 280);
      cOffsets[k * 3] = cx + ox;
      cOffsets[k * 3 + 1] = cy + oy;
      cOffsets[k * 3 + 2] = cz + oz;
      cScales[k * 3] = 360 + rand() * 880 * (0.45 + 0.55 * centerWeight);
      cScales[k * 3 + 1] = 80 + rand() * 180 * (0.35 + 0.65 * centerWeight);
      cScales[k * 3 + 2] = 340 + rand() * 820 * (0.45 + 0.55 * centerWeight);
      k++;
    }
  }
  instGeo.setAttribute('aOffset', new THREE.InstancedBufferAttribute(cOffsets, 3));
  instGeo.setAttribute('aScale', new THREE.InstancedBufferAttribute(cScales, 3));
  instGeo.instanceCount = totalBlocks;
  instGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 4000, 0), 74000);

  const cloudUniforms = {
    uDrift: { value: 0 },
    uDawnProgress: skyUniforms.uDawnProgress,
    uValleyMode: skyUniforms.uValleyMode,
    uFireballPos: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFireballColor: skyUniforms.uFireballColor,
    uFlashIntensity: skyUniforms.uFlashIntensity,
    uFogWest: skyUniforms.uHorizonWest,
    uFogEast: skyUniforms.uHorizonEast,
  };

  const cloudMat = new THREE.ShaderMaterial({
    uniforms: cloudUniforms,
    vertexShader: /* glsl */ `
      attribute vec3 aOffset;
      attribute vec3 aScale;
      uniform float uDrift;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vDist;
      void main() {
        vec3 wp = aOffset + vec3(uDrift, 0.0, uDrift * 0.35) + position * aScale;
        vNormal = normal;
        vWorldPos = wp;
        vec4 mv = viewMatrix * vec4(wp, 1.0);
        vDist = -mv.z;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uDawnProgress;
      uniform float uValleyMode;
      uniform vec3 uFireballPos;
      uniform vec3 uFireballColor;
      uniform float uFlashIntensity;
      uniform vec3 uFogWest;
      uniform vec3 uFogEast;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      varying float vDist;
      void main() {
        vec3 N = normalize(vNormal);
        float east = smoothstep(-0.3, 0.9, normalize(vWorldPos).x);
        vec3 topDesert = mix(vec3(0.14, 0.19, 0.30), vec3(0.24, 0.28, 0.40), uDawnProgress);
        vec3 topValley = mix(vec3(0.18, 0.24, 0.33), vec3(0.30, 0.36, 0.45), uDawnProgress);
        vec3 topCol = mix(topDesert, topValley, uValleyMode);
        vec3 botDesert = mix(vec3(0.09, 0.11, 0.18), vec3(0.42, 0.24, 0.22), east * (0.65 + 0.35 * uDawnProgress));
        vec3 botValley = mix(vec3(0.11, 0.16, 0.21), vec3(0.36, 0.31, 0.29), east * (0.65 + 0.35 * uDawnProgress));
        vec3 botCol = mix(botDesert, botValley, uValleyMode);
        vec3 col = mix(botCol, topCol, N.y * 0.5 + 0.5);

        // Eastern dawn rim along cloud bellies & east faces
        col += vec3(0.95, 0.54, 0.34) * max(0.0, N.x) * (0.28 + 0.48 * east) * mix(0.6, 1.15, uDawnProgress);

        // Brilliant under-lighting from nuclear flash!
        if (uFlashIntensity > 0.002) {
          vec3 toB = uFireballPos - vWorldPos;
          float dB = length(toB);
          float ndl = max(0.0, dot(N, toB / max(dB, 0.001)));
          float atten = 1.0 / (1.0 + pow(max(0.0001, dB) / 18000.0, 1.35));
          col += uFireballColor * uFlashIntensity * (0.28 + 0.82 * ndl) * atten * 1.38;
        }

        // Soft blend into distant horizon sky
        vec3 viewDir = normalize(vWorldPos - cameraPosition);
        vec3 fogCol = mix(uFogWest, uFogEast, smoothstep(-0.35, 0.85, viewDir.x));
        float fogAmt = clamp(smoothstep(24000.0, 74000.0, vDist) * 0.88, 0.0, 0.88);
        gl_FragColor = vec4(mix(col, fogCol, fogAmt), 1.0);
      }
    `,
  });
  const cloudsMesh = new THREE.Mesh(instGeo, cloudMat);
  cloudsMesh.frustumCulled = false;
  group.add(cloudsMesh);

  const _baseWest = new THREE.Color();
  const _baseEast = new THREE.Color();
  const _baseZenith = new THREE.Color();
  const _flashCol = new THREE.Color();

  const update = (
    blast: BlastState,
    wallTime: number,
    cameraPos: THREE.Vector3,
    dawnProgress: number
  ) => {
    // Keep sky dome centered on camera so far horizon is always equidistant
    skyMesh.position.copy(cameraPos);

    if (isValley) {
      _baseZenith.setRGB(0.04 + dawnProgress * 0.03, 0.08 + dawnProgress * 0.05, 0.13 + dawnProgress * 0.06);
      _baseWest.setRGB(0.10 + dawnProgress * 0.05, 0.18 + dawnProgress * 0.07, 0.21 + dawnProgress * 0.07);
      _baseEast.setRGB(0.36 + dawnProgress * 0.16, 0.34 + dawnProgress * 0.13, 0.29 + dawnProgress * 0.08);
    } else if (isCity) {
      _baseZenith.setRGB(0.035 + dawnProgress * 0.03, 0.065 + dawnProgress * 0.045, 0.135 + dawnProgress * 0.06);
      _baseWest.setRGB(0.11 + dawnProgress * 0.05, 0.145 + dawnProgress * 0.055, 0.22 + dawnProgress * 0.06);
      _baseEast.setRGB(0.44 + dawnProgress * 0.17, 0.28 + dawnProgress * 0.11, 0.22 + dawnProgress * 0.06);
    } else {
      _baseZenith.setRGB(0.04 + dawnProgress * 0.03, 0.07 + dawnProgress * 0.04, 0.14 + dawnProgress * 0.06);
      _baseWest.setRGB(0.11 + dawnProgress * 0.05, 0.15 + dawnProgress * 0.06, 0.23 + dawnProgress * 0.07);
      _baseEast.setRGB(0.46 + dawnProgress * 0.18, 0.27 + dawnProgress * 0.11, 0.21 + dawnProgress * 0.06);
    }

    _flashCol.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    const f = blast.flashIntensity;

    // Synchronize horizon fog with sky flash scattering so terrain/mountains melt seamlessly into lit sky
    fogZenith.setRGB(
      _baseZenith.r + _flashCol.r * f * 0.36,
      _baseZenith.g + _flashCol.g * f * 0.36,
      _baseZenith.b + _flashCol.b * f * 0.36
    );
    fogWest.setRGB(
      _baseWest.r + _flashCol.r * f * 0.72,
      _baseWest.g + _flashCol.g * f * 0.72,
      _baseWest.b + _flashCol.b * f * 0.72
    );
    fogEast.setRGB(
      _baseEast.r + _flashCol.r * f * 0.72,
      _baseEast.g + _flashCol.g * f * 0.72,
      _baseEast.b + _flashCol.b * f * 0.72
    );

    skyUniforms.uWallTime.value = wallTime;
    skyUniforms.uDawnProgress.value = dawnProgress;
    skyUniforms.uZenithCol.value.copy(_baseZenith);
    skyUniforms.uHorizonWest.value.copy(_baseWest);
    skyUniforms.uHorizonEast.value.copy(_baseEast);
    skyUniforms.uFireballDir.value
      .set(0 - cameraPos.x, Math.max(80, blast.capCenterY) - cameraPos.y, 0 - cameraPos.z)
      .normalize();
    skyUniforms.uFireballColor.value.copy(_flashCol);
    skyUniforms.uFlashIntensity.value = f;
    skyUniforms.uVioletGlow.value = blast.violetGlow;

    cloudUniforms.uDrift.value = wallTime * 14.0;
    cloudUniforms.uFireballPos.value.set(0, Math.max(120, blast.capCenterY), 0);
  };

  const dispose = () => {
    skyGeo.dispose();
    skyMat.dispose();
    boxGeo.dispose();
    instGeo.dispose();
    cloudMat.dispose();
  };

  return { group, fogWest, fogEast, fogZenith, update, dispose };
}
