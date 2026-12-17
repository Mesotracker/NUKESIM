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
  mulberry32,
  smoothstep,
} from './physics';
import { getTerrainHeight } from './terrain';
import type { StructuresSystem } from './structures';

const CLOUD_VERT = /* glsl */ `
  attribute vec4 aSeed; // x, y, z, w in [0, 1]
  attribute float aRole; // 0 cap/plume, 1 core, 2 stem, 3 inner baseSurge, 4 collar, 5 wilson, 6 pileus

  uniform float uTime;
  uniform float uCapRadius;
  uniform float uCapHeight;
  uniform float uCapCenterY;
  uniform float uEarlyRadius;
  uniform float uTorusMorph;
  uniform float uAnvilFactor;
  uniform float uMushroomFactor;
  uniform float uPileusFactor;
  uniform float uVortexAngle;
  uniform float uStemFactor;
  uniform float uStemRadiusBase;
  uniform float uStemRadiusWaist;
  uniform float uStemTopY;
  uniform float uStemRise;
  uniform float uBaseSurgeRadius;
  uniform float uBaseSurgeHeight;
  uniform float uBaseSurgeAlpha;
  uniform float uShockRadius;
  uniform float uShockAlpha;
  uniform float uCollarFactor;
  uniform float uWilsonAlpha;
  uniform float uWilsonRadius;
  uniform float uValleyMode;

  uniform float uTemperatureK;
  uniform float uCoreHeat;
  uniform float uBlisterMottle;
  uniform float uVioletGlow;
  uniform float uDawnProgress;
  uniform vec3 uFlashColor;

  varying vec3 vColor;
  varying vec3 vEmissive;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;
  varying float vAO;
  varying float vRole;
  varying float vCrevice;

  const float PI = 3.14159265;
  const float TAU = 6.28318530;

  // Fast 2-octave trigonometric turbulence with domain-warping capability (low GPU vertex ALU)
  float fbm2(vec3 p) {
    float v = 0.5 * (
      sin(p.x) * cos(p.y * 1.13 + p.z * 0.71) +
      sin(p.y * 1.27 - p.x * 0.63) * cos(p.z * 0.97)
    ) * 0.5;
    p = p * 2.13 + vec3(1.7, -2.3, 3.1);
    v += 0.25 * (
      sin(p.x) * cos(p.y * 1.13 + p.z * 0.71) +
      sin(p.y * 1.27 - p.x * 0.63) * cos(p.z * 0.97)
    ) * 0.5;
    return v;
  }

  vec3 blackbody(float heat) {
    vec3 cDark = vec3(0.24, 0.045, 0.015);
    vec3 cRed = vec3(0.96, 0.16, 0.03);
    vec3 cOrg = vec3(1.0, 0.54, 0.12);
    vec3 cGold = vec3(1.0, 0.89, 0.56);
    vec3 cWhite = vec3(1.28, 1.24, 1.18);
    vec3 cBlue = vec3(0.92, 1.08, 1.48);
    vec3 c = mix(cDark, cRed, smoothstep(0.0, 0.25, heat));
    c = mix(c, cOrg, smoothstep(0.22, 0.52, heat));
    c = mix(c, cGold, smoothstep(0.48, 0.78, heat));
    c = mix(c, cWhite, smoothstep(0.75, 1.08, heat));
    c = mix(c, cBlue, smoothstep(1.08, 1.48, heat));
    return c;
  }

  void main() {
    vNormal = normal;
    vRole = aRole;
    vCrevice = 0.0;
    vec3 center = vec3(0.0, -99999.0, 0.0);
    float size = 0.0;
    vec3 albedo = vec3(0.6);
    vec3 emissive = vec3(0.0);
    float ao = 1.0;

    float az = aSeed.x * TAU;
    float ca = cos(az);
    float sa = sin(az);

    if (uTime <= 0.00001) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float subPlume = 1.0 - uMushroomFactor;
    float subDriftX = subPlume * smoothstep(4.0, 85.0, uTime) * uCapRadius * 0.24;

    // ---- ROLE 0: DOMAIN-WARPED FIREBALL DOME -> TOROIDAL MUSHROOM CAP OR TURBULENT 500t-STYLE PLUME ----
    if (aRole < 0.5) {
      float cosPhi = mix(-0.88, 1.0, aSeed.y);
      float sinPhi = sqrt(max(0.0, 1.0 - cosPhi * cosPhi));
      vec3 sphDir = vec3(ca * sinPhi, cosPhi, sa * sinPhi);

      // Domain-warped Rayleigh-Taylor / Brixner blister lobes
      vec3 warp = vec3(
        fbm2(sphDir * 2.4 + vec3(0.0, -uVortexAngle * 0.25, 1.2)),
        fbm2(sphDir * 2.4 + vec3(3.1, uVortexAngle * 0.30, -0.7)),
        fbm2(sphDir * 2.4 + vec3(-1.9, 0.8, uVortexAngle * 0.22))
      ) * 0.48;
      float lobe = fbm2((sphDir + warp) * 3.6 + vec3(0.0, -uVortexAngle * 0.45, 0.0));
      float fineLobe = fbm2((sphDir + warp * 0.5) * 8.4 + vec3(2.1, uVortexAngle * 0.85, -1.4));
      float rShell = mix(0.66, 1.12, pow(max(0.0001, aSeed.z), 0.54));
      float billowAmp = mix(1.0, 1.55, subPlume);
      float blister = 1.0 + lobe * 0.22 * billowAmp + fineLobe * 0.10 * billowAmp;

      vec3 posEarly = sphDir * uCapRadius * rShell * blister;
      float plumeStretch = mix(0.92, 1.16, subPlume * smoothstep(0.6, 28.0, uTime));
      posEarly.y *= plumeStretch;
      posEarly.x += subDriftX * (0.75 + 0.35 * aSeed.w);
      posEarly.xz *= 1.0 + subPlume * smoothstep(4.0, 75.0, uTime) * (0.14 + 0.18 * aSeed.y);
      posEarly.y += uCapCenterY;
      if (posEarly.y < uCapRadius * 0.10) {
        float push = max(0.0, (uCapRadius * 0.10 - posEarly.y) / max(1.0, uCapRadius));
        posEarly.xz *= (1.0 + push * 0.34);
        posEarly.y = max(posEarly.y, uCapRadius * 0.05 * aSeed.w);
      }

      // Rolling toroidal mushroom vortex with Kelvin-Helmholtz rim curling + tropopause anvil spread
      float polSpeed = 0.72 + 0.56 * aSeed.w;
      float theta = aSeed.y * TAU - uVortexAngle * polSpeed;
      float majorR = uCapRadius * mix(0.46, 0.68, uAnvilFactor);
      float minorR = uCapRadius * mix(0.42, 0.31, uAnvilFactor);

      float tubeFill = mix(0.26, 1.14, pow(max(0.0001, aSeed.z), 0.48));
      vec3 torusSample = vec3(ca * (1.2 + cos(theta)), sin(theta) * 1.4, sa * (1.2 + cos(theta)));
      float tLobe = fbm2((torusSample + warp * 0.4) * 3.1 + vec3(0.0, -uVortexAngle * 0.28, 0.0));
      float tFine = fbm2(torusSample * 7.2 + vec3(aSeed.w * 4.0, uVortexAngle * 0.55, 0.0));
      float khCurl = sin(az * 7.0 + theta * 2.0 + tLobe * 3.0) * 0.055 * uTorusMorph;
      float disp = 1.0 + tLobe * 0.34 + tFine * 0.16 + khCurl;

      float crownFill = step(0.84, aSeed.w);
      float skirtSag = uAnvilFactor * smoothstep(0.68, 1.0, aSeed.z) * (0.28 + 0.35 * aSeed.y);
      float rHoriz = mix(
        majorR + cos(theta) * minorR * tubeFill * disp * (1.0 + uAnvilFactor * 0.12),
        uCapRadius * mix(0.48, 0.62, uAnvilFactor) * sqrt(max(0.0, aSeed.z)),
        crownFill
      );
      float yOff = mix(
        sin(theta) * minorR * tubeFill * disp * mix(0.84, 0.46, uAnvilFactor) - minorR * skirtSag,
        minorR * (0.45 + 0.58 * aSeed.y + tLobe * 0.25) * mix(0.95, 0.50, uAnvilFactor),
        crownFill
      );
      vec3 posTorus = vec3(ca * rHoriz, uCapCenterY + yOff, sa * rHoriz);

      center = mix(posEarly, posTorus, uTorusMorph);
      float shearAmt = smoothstep(1400.0, 42000.0, center.y) * max(180.0, uCapRadius * 0.16) * (0.35 + 0.65 * smoothstep(20.0, 400.0, uTime));
      center.x += shearAmt * uMushroomFactor;
      center.y = max(center.y, 1.5);

      float baseSize = uCapRadius * mix(0.064, 0.168, aSeed.w * 0.65 + (1.0 - aSeed.z) * 0.35);
      float nonMushroomFade = mix(1.0, 1.0 - smoothstep(65.0, 175.0, uTime) * 0.88, subPlume);
      size = baseSize * mix(1.0, 0.78, smoothstep(0.65, 1.05, aSeed.z) * aSeed.x) * nonMushroomFade;

      // ---- Rich Radiative & Convective Smoke Coloration (dark soot + glowing fissures for sub-0.25 kt) ----
      float outerFactor = clamp(aSeed.z, 0.0, 1.0);
      float heightNorm = clamp((center.y - (uCapCenterY - uCapHeight)) / max(1.0, uCapHeight * 2.1), 0.0, 1.0);
      float crevice = clamp(0.56 - lobe * 0.95 - fineLobe * 0.65 - tLobe * 0.75 * uTorusMorph, 0.0, 1.0);
      vCrevice = crevice;
      ao = mix(0.38, 1.18, clamp(outerFactor * 0.62 + (1.0 - crevice) * 0.48 + heightNorm * 0.25, 0.0, 1.0));

      float sunHigh = smoothstep(2200.0, 7800.0, center.y);
      vec3 smokeBelly = mix(vec3(0.24, 0.20, 0.19), vec3(0.18, 0.18, 0.20), uValleyMode);
      vec3 smokeMid = mix(vec3(0.54, 0.46, 0.42), vec3(0.76, 0.66, 0.59), sunHigh);
      vec3 smokeTop = mix(vec3(0.78, 0.73, 0.69), vec3(0.98, 0.87, 0.78), sunHigh * (0.4 + 0.6 * uDawnProgress));
      float eastness = clamp(ca * 0.5 + 0.5, 0.0, 1.0);
      smokeTop = mix(smokeTop * vec3(0.86, 0.90, 0.98), smokeTop * vec3(1.06, 0.93, 0.84), eastness);

      vec3 smokeCol = mix(smokeBelly, smokeMid, smoothstep(0.08, 0.55, heightNorm));
      smokeCol = mix(smokeCol, smokeTop, smoothstep(0.45, 0.95, heightNorm));
      float dirtSkirt = (1.0 - smoothstep(0.0, 0.34, heightNorm)) * (1.0 - uTorusMorph * 0.45) * smoothstep(0.004, 0.08, uTime);
      vec3 dirtCol = mix(vec3(0.18, 0.14, 0.11), vec3(0.12, 0.12, 0.12), uValleyMode);
      smokeCol = mix(smokeCol, dirtCol, dirtSkirt * 0.85);

      // Sub-0.25 kt Sailor-Hat-style dark charcoal soot shell with glowing convective orange fissures
      vec3 subSootCol = mix(vec3(0.11, 0.095, 0.092), vec3(0.27, 0.22, 0.19), (1.0 - crevice) * 0.55 + heightNorm * 0.22);
      smokeCol = mix(smokeCol, subSootCol, subPlume * 0.84);

      float cellWave = abs(sin(sphDir.x * 16.0 + lobe * 4.5) * cos(sphDir.y * 16.0 - fineLobe * 4.0) + sin(sphDir.z * 16.0));
      float crackMask = smoothstep(0.90, 1.36, cellWave + crevice * 0.58);
      float blisterHeat = mix(0.22, 1.24, crackMask);

      // Deep radiative core glow bleeds vividly through inner throat & deep lobe crevices
      float throatHeat = (1.0 - smoothstep(0.0, 0.78, heightNorm)) * (1.0 - outerFactor * 0.48) * (1.0 - smoothstep(10.0, 52.0, uTime));
      float crackHeat = crevice * (1.0 - smoothstep(3.5, 42.0, uTime)) * mix(0.84, 1.15, subPlume);
      float subFireGlow = subPlume * crevice * (1.0 - smoothstep(16.0, 58.0, uTime)) * (0.48 + 0.52 * (1.0 - heightNorm * 0.5));
      float baseHeat = clamp(uCoreHeat * (1.38 - outerFactor * 0.42) + throatHeat * 0.96 + crackHeat * 0.74 + subFireGlow * 0.78, 0.0, 1.5);
      if (uTime < 0.003) {
        baseHeat += (1.0 - smoothstep(0.0001, 0.003, uTime)) * 0.45;
      }
      float finalHeat = mix(baseHeat, blisterHeat, uBlisterMottle * 0.88);
      finalHeat *= (1.0 - dirtSkirt * 0.45);

      vec3 fireCol = blackbody(finalHeat);
      float fireBlend = clamp(smoothstep(0.12, 0.62, finalHeat) * (1.0 - smoothstep(22.0, 72.0, uTime) * 0.78), 0.0, 1.0);
      albedo = mix(smokeCol, vec3(0.14, 0.11, 0.095), uBlisterMottle * 0.78 * (1.0 - crackMask));
      emissive = fireCol * fireBlend * mix(0.92, 2.25, clamp(finalHeat, 0.0, 1.0));

      // Signature ionized-air violet-magenta glow sheathing the outer cap!
      float rimShell = smoothstep(0.56, 0.98, outerFactor) * smoothstep(0.22, 0.88, heightNorm);
      emissive += vec3(0.62, 0.30, 0.94) * rimShell * uVioletGlow * (0.50 + 0.42 * sin(az * 3.0 + aSeed.w * 6.0));
    }

    // ---- ROLE 1: INNER INCANDESCENT HDR PLASMA CORE ----
    else if (aRole < 1.5) {
      float coreFadeEnd = mix(52.0, 24.0, subPlume);
      float coreVis = (1.0 - smoothstep(8.0, coreFadeEnd, uTime));
      if (coreVis <= 0.005) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float cosPhi = mix(-0.85, 0.95, aSeed.y);
      float sinPhi = sqrt(max(0.0, 1.0 - cosPhi * cosPhi));
      vec3 d = vec3(ca * sinPhi, cosPhi, sa * sinPhi);
      float r = uCapRadius * mix(0.12, 0.52, aSeed.z) * mix(1.0, 0.72, uTorusMorph);
      float cyCore = max(2.0, uCapCenterY + d.y * r * 0.68);
      center = vec3(d.x * r + subDriftX * 0.85 + smoothstep(1400.0, 12000.0, cyCore) * max(280.0, uCapRadius * 0.14) * uMushroomFactor, cyCore, d.z * r);
      size = uCapRadius * mix(0.095, 0.21, aSeed.w) * coreVis;
      float heat = clamp(uCoreHeat * 1.42 + 0.20, 0.0, 1.5);
      if (uTime < 0.002) heat = 1.48;
      albedo = vec3(1.0, 0.92, 0.72);
      emissive = blackbody(heat) * mix(0.85, 2.45, coreVis);
    }

    // ---- ROLE 2: RISING DIRT & ASH STEM (MUSHROOM) OR THICK CHURNING 500t-STYLE PLUME NECK ----
    else if (aRole < 2.5) {
      float subNeckVis = subPlume * smoothstep(0.08, 0.55, uTime) * (1.0 - smoothstep(65.0, 175.0, uTime) * 0.88);
      float effStem = max(uStemFactor, subNeckVis);
      if (effStem <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float h = fract(aSeed.y + uStemRise * (0.24 + 0.16 * aSeed.w));
      float loopFade = smoothstep(0.0, 0.09, h) * (1.0 - smoothstep(0.90, 1.0, h));
      float topY = mix(uStemTopY + uCapHeight * 0.45, max(20.0, uCapCenterY + uCapHeight * 0.10), subPlume);
      float y = h * topY;

      float foot = pow(max(0.0001, 1.0 - h), 2.4);
      float throat = h * h * h;
      float mushroomProfile = mix(uStemRadiusWaist, uStemRadiusBase, foot) + uStemRadiusWaist * throat * 0.75;
      // Thick flaring column connecting base surge cleanly into the cauliflower head for sub-0.25 kt
      float subProfile = uCapRadius * mix(0.96, 0.56, smoothstep(0.0, 0.82, h));
      float rProfile = mix(mushroomProfile, subProfile, subPlume);

      float turb = fbm2(vec3(ca * 2.5, h * 8.0 - uStemRise * 1.4, sa * 2.5));
      float rad = rProfile * mix(0.32, 1.12, pow(max(0.0001, aSeed.z), 0.55)) * (1.0 + turb * (0.26 + 0.18 * subPlume));

      float shearX = smoothstep(1400.0, 42000.0, y) * max(180.0, uCapRadius * 0.16) * (0.35 + 0.65 * smoothstep(20.0, 400.0, uTime)) * uMushroomFactor;
      center = vec3(ca * rad + shearX + subDriftX * h * 0.8, y, sa * rad);
      size = max(subPlume > 0.5 ? 2.8 : 12.0, rProfile * mix(0.16, 0.38, aSeed.w)) * effStem * loopFade;

      vec3 dirtDark = mix(vec3(0.22, 0.17, 0.14), vec3(0.14, 0.14, 0.14), uValleyMode);
      vec3 dirtTan = mix(vec3(0.56, 0.44, 0.35), vec3(0.36, 0.34, 0.31), uValleyMode);
      vec3 ashLight = vec3(0.68, 0.62, 0.58);
      vec3 mushCol = mix(dirtDark, dirtTan, clamp(0.45 + turb * 0.6 + (1.0 - h) * 0.35, 0.0, 1.0));
      mushCol = mix(mushCol, ashLight, smoothstep(0.45, 0.95, h) * smoothstep(20.0, 90.0, uTime));
      vec3 subCol = mix(vec3(0.10, 0.09, 0.09), vec3(0.28, 0.22, 0.18), clamp(0.35 + turb * 0.55 + h * 0.25, 0.0, 1.0));
      albedo = mix(mushCol, subCol, subPlume);
      ao = mix(0.48, 1.12, aSeed.z * 0.7 + 0.3);

      float throatGlow = smoothstep(0.35, 0.98, h) * (1.0 - smoothstep(3.5, 28.0, uTime));
      float subColumnFire = subPlume * (1.0 - smoothstep(12.0, 52.0, uTime)) * smoothstep(-0.15, 0.35, -turb) * (0.55 + 0.45 * (1.0 - aSeed.z));
      float coreSpark = (1.0 - aSeed.z) * (1.0 - smoothstep(1.5, 18.0, uTime)) * 0.72;
      emissive = blackbody(0.38 + max(throatGlow, subColumnFire) * 0.78) * (throatGlow * 1.42 + subColumnFire * 1.55 + coreSpark);
    }

    // ---- ROLE 3: CENTRAL STEM BASE SURGE OR BROAD FLARING 500t-STYLE GROUND SKIRT ----
    else if (aRole < 3.5) {
      if (uBaseSurgeAlpha <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float roll = fract(aSeed.z + uTime * mix(0.028, 0.045, subPlume));
      float rollFade = smoothstep(0.0, 0.12, roll) * (1.0 - smoothstep(0.80, 1.0, roll));
      float surgeR = mix(
        min(uBaseSurgeRadius, max(uStemRadiusBase * 2.2, uCapRadius * 0.68)),
        max(uCapRadius * 1.55, uBaseSurgeRadius),
        subPlume
      );
      float minR = mix(max(24.0, uStemRadiusBase * 0.55), max(4.0, uCapRadius * 0.22), subPlume);
      float r = mix(minR, surgeR, roll);
      float skirtTurb = fbm2(vec3(ca * 3.4, roll * 4.5, sa * 3.4));
      float curlY = sin(roll * PI) * uBaseSurgeHeight * (0.42 + 0.58 * aSeed.y) * (1.0 + skirtTurb * 0.35 * subPlume);
      center = vec3(ca * r, max(2.0, curlY), sa * r);
      size = clamp(surgeR * mix(0.048, 0.095, subPlume), 2.5, 112.0) * mix(0.6, 1.28, aSeed.y) * rollFade * uBaseSurgeAlpha;
      vec3 surgeA = mix(vec3(0.42, 0.33, 0.27), vec3(0.24, 0.24, 0.23), uValleyMode);
      vec3 surgeB = mix(vec3(0.70, 0.60, 0.50), vec3(0.54, 0.55, 0.55), uValleyMode);
      vec3 mushSurge = mix(surgeA, surgeB, aSeed.y * 0.65 + roll * 0.3);
      vec3 subSkirtCol = mix(vec3(0.14, 0.12, 0.11), vec3(0.42, 0.36, 0.32), roll * 0.55 + aSeed.y * 0.35);
      albedo = mix(mushSurge, subSkirtCol, subPlume);
      ao = mix(0.52, 1.1, aSeed.y);
      float dustFire = smoothstep(0.01, 0.25, uTime) * (1.0 - smoothstep(1.2, 8.0, uTime)) * (1.0 - smoothstep(uEarlyRadius * 0.8, uEarlyRadius * 4.2, length(center.xz)));
      float subSkirtFire = subPlume * (1.0 - roll * 0.72) * (1.0 - smoothstep(8.0, 38.0, uTime)) * smoothstep(-0.2, 0.35, -skirtTurb);
      emissive = vec3(1.0, 0.55, 0.20) * dustFire * 0.95 + blackbody(0.45 + subSkirtFire * 0.65) * subSkirtFire * 1.45;
    }

    // ---- ROLE 4: 3-TIER STEM CONDENSATION SKIRT COLLARS ----
    else if (aRole < 4.5) {
      if (uCollarFactor <= 0.01 || uStemTopY < 320.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float ringIdx = floor(aSeed.w * 3.0) * 0.5; // 0.0, 0.5, 1.0
      float ringY = uStemTopY * mix(0.42, 0.84, ringIdx);
      float ringR = mix(uStemRadiusWaist * 1.48, uCapRadius * 0.78, ringIdx) * mix(0.78, 1.18, aSeed.z);
      float thick = clamp(ringR * 0.075, 16.0, 175.0);
      float wave = sin(az * 7.0 + ringIdx * 2.1 + uVortexAngle * 0.4) * thick * 0.4;
      float shearX = smoothstep(1400.0, 42000.0, ringY) * max(180.0, uCapRadius * 0.16) * (0.35 + 0.65 * smoothstep(20.0, 400.0, uTime));
      center = vec3(ca * ringR + shearX, ringY + (aSeed.y - 0.5) * thick + wave, sa * ringR);
      float rFade = smoothstep(0.0, 0.2, aSeed.z) * (1.0 - smoothstep(0.85, 1.0, aSeed.z));
      size = clamp(ringR * 0.084, 15.0, 155.0) * uCollarFactor * (0.45 + 0.55 * rFade);
      albedo = mix(vec3(0.78, 0.84, 0.92), vec3(0.96, 0.94, 0.95), aSeed.y * 0.7 + 0.3);
      emissive = vec3(0.18, 0.20, 0.26) * uCollarFactor;
      ao = 1.05;
    }

    // ---- ROLE 5: FLEETING WILSON CONDENSATION CLOUD ----
    else if (aRole < 5.5) {
      if (uWilsonAlpha <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float elev = mix(0.04, 0.86, pow(max(0.0001, aSeed.y), 0.85));
      float rHoriz = sqrt(max(0.0, 1.0 - elev * elev));
      float r = uWilsonRadius * mix(0.86, 1.02, aSeed.z);
      center = vec3(ca * rHoriz * r, elev * r * 0.76 + 8.0, sa * rHoriz * r);
      float dissolve = smoothstep(1.0 - uWilsonAlpha * 1.25, 1.05 - uWilsonAlpha * 0.4, aSeed.w);
      size = clamp(uWilsonRadius * 0.064, 6.0, 108.0) * dissolve * uWilsonAlpha;
      albedo = vec3(0.88, 0.92, 0.97);
      emissive = uFlashColor * 0.38 * uWilsonAlpha + vec3(0.18, 0.22, 0.28) * uWilsonAlpha;
      ao = 1.08;
    }

    // ---- ROLE 6: HIGH-ALTITUDE PILEUS ICE-CAP CONDENSATION DOME ----
    else {
      if (uPileusFactor <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      float domeElev = mix(0.18, 0.98, aSeed.y);
      float domeHoriz = sqrt(max(0.0, 1.0 - domeElev * domeElev));
      float domeR = uCapRadius * mix(0.98, 1.18, aSeed.z);
      float py = uCapCenterY + uCapHeight * 0.72 + domeElev * uCapHeight * 0.56;
      float shearX = smoothstep(1400.0, 42000.0, py) * max(180.0, uCapRadius * 0.16) * (0.35 + 0.65 * smoothstep(20.0, 400.0, uTime));
      center = vec3(ca * domeHoriz * domeR + shearX, py, sa * domeHoriz * domeR);
      size = clamp(uCapRadius * 0.072, 16.0, 220.0) * uPileusFactor * (0.45 + 0.55 * aSeed.w);
      albedo = vec3(0.94, 0.96, 0.99);
      emissive = vec3(0.24, 0.26, 0.34) * uPileusFactor;
      ao = 1.12;
    }

    if (size <= 0.02) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float dCam = length(cameraPosition - center);
    float camFade = smoothstep(size * 1.15, size * 3.8, dCam);
    size *= camFade;

    if (size <= 0.02) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    vec3 wp = center + position * size;
    vWorldPos = wp;
    vColor = albedo;
    vEmissive = emissive;
    vAO = ao;

    vec4 mv = viewMatrix * vec4(wp, 1.0);
    vDist = -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`;

const CLOUD_FRAG = /* glsl */ `
  uniform float uDawnProgress;
  uniform float uFlashIntensity;
  uniform float uCoreHeat;
  uniform vec3 uFlashColor;
  uniform vec3 uCapPos;
  uniform vec3 uFogHorizonWest;
  uniform vec3 uFogHorizonEast;
  uniform vec3 uFogZenith;

  varying vec3 vColor;
  varying vec3 vEmissive;
  varying vec3 vNormal;
  varying vec3 vWorldPos;
  varying float vDist;
  varying float vAO;
  varying float vRole;
  varying float vCrevice;

  void main() {
    vec3 N = normalize(vNormal);

    vec3 skyAmb = mix(vec3(0.20, 0.28, 0.44), vec3(0.32, 0.40, 0.56), uDawnProgress);
    vec3 gndAmb = vec3(0.14, 0.11, 0.10);
    vec3 light = mix(gndAmb, skyAmb, N.y * 0.5 + 0.5) * 1.25;

    vec3 dawnDir = normalize(vec3(0.92, 0.34, -0.22));
    float altSun = smoothstep(900.0, 8200.0, vWorldPos.y);
    float ndlDawn = max(0.0, dot(N, dawnDir));
    light += vec3(1.04, 0.72, 0.50) * ndlDawn * mix(0.45, 1.55, altSun * (0.45 + 0.55 * uDawnProgress));

    float ndlWest = max(0.0, dot(N, normalize(vec3(-0.7, 0.55, 0.35))));
    light += vec3(0.32, 0.44, 0.68) * ndlWest * 0.38;

    // Radiative internal core scattering in deep cap fissures & upward bounce on stem/dust
    vec3 emissive = vEmissive;
    if (vRole < 0.5 && uCoreHeat > 0.04) {
      float internalScatter = vCrevice * pow(max(0.0001, uCoreHeat), 0.85) * 0.72;
      emissive += vec3(1.0, 0.48, 0.12) * internalScatter;
    }

    if (uFlashIntensity > 0.002 && vRole > 1.5) {
      vec3 toCap = uCapPos - vWorldPos;
      float dC = length(toCap);
      float ndlCap = clamp(dot(N, toCap / max(dC, 0.001)) * 0.8 + 0.25, 0.0, 1.0);
      float atten = 1.0 / (1.0 + pow(max(0.0001, dC) / 3600.0, 1.35));
      light += uFlashColor * uFlashIntensity * ndlCap * atten * 3.4;
    }

    vec3 col = min(vColor * light * vAO + emissive, vec3(24.0));

    vec3 toCam = vWorldPos - cameraPosition;
    float camLen = length(toCam);
    vec3 viewDir = camLen > 0.001 ? toCam / camLen : vec3(0.0, 0.0, -1.0);
    float east = smoothstep(-0.35, 0.85, viewDir.x);
    float elev = smoothstep(0.0, 0.42, max(0.0, viewDir.y));
    vec3 fogCol = mix(mix(uFogHorizonWest, uFogHorizonEast, east), uFogZenith, elev);
    float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 86000.0, 1.45)), 0.0, 0.65);
    float lum = dot(emissive, vec3(0.299, 0.587, 0.114));
    fogAmt *= (1.0 - clamp(lum * 0.35, 0.0, 0.85));
    col = mix(col, fogCol, fogAmt);

    gl_FragColor = vec4(max(vec3(0.0), col), 1.0);
  }
`;

export interface DetonationSystem {
  group: THREE.Group;
  setYield: (yieldKt: number) => void;
  update: (
    blast: BlastState,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color,
    cameraPos: THREE.Vector3
  ) => void;
  dispose: () => void;
}

export function createDetonationSystem(
  guyWireAnchors: StructuresSystem['guyWireAnchors'],
  mapId: MapId = 'desert',
  initialYieldKt = YIELD_KT
): DetonationSystem {
  const isValley = mapId === 'river_valley';
  const group = new THREE.Group();
  group.name = 'TrinityDetonation';

  const rand = mulberry32(19450529);
  const disposableGeos: THREE.BufferGeometry[] = [];
  const disposableMats: THREE.Material[] = [];

  // =========================================================================
  // 1. 15,400-CUBE GPU VOLUMETRIC MICROVOXEL CLOUD & FIREBALL (LAG-OPTIMIZED)
  // =========================================================================
  const counts = [
    7800, // 0: Fireball / toroidal mushroom cap (or 500t-style billowing plume)
    1100, // 1: Inner incandescent HDR core
    2900, // 2: Rising dirt stem / churning plume neck
    1400, // 3: Central base surge / ground skirt
    950,  // 4: 3-tier stem condensation collar rings
    600,  // 5: Wilson condensation dome
    650,  // 6: High-altitude pileus ice-cap dome
  ];
  const totalVoxels = counts.reduce((a, b) => a + b, 0);

  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  disposableGeos.push(boxGeo);
  const instGeo = new THREE.InstancedBufferGeometry();
  instGeo.index = boxGeo.index;
  instGeo.attributes.position = boxGeo.attributes.position;
  instGeo.attributes.normal = boxGeo.attributes.normal;
  disposableGeos.push(instGeo);

  const seeds = new Float32Array(totalVoxels * 4);
  const roles = new Float32Array(totalVoxels);

  let idx = 0;
  for (let r = 0; r < counts.length; r++) {
    const c = counts[r];
    for (let i = 0; i < c; i++) {
      seeds[idx * 4] = rand();
      seeds[idx * 4 + 1] = rand();
      seeds[idx * 4 + 2] = rand();
      seeds[idx * 4 + 3] = rand();
      roles[idx] = r;
      idx++;
    }
  }

  instGeo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  instGeo.setAttribute('aRole', new THREE.InstancedBufferAttribute(roles, 1));
  instGeo.instanceCount = totalVoxels;
  instGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 32000, 0), 140000);

  const cloudUniforms = {
    uTime: { value: -3.0 },
    uCapRadius: { value: 0 },
    uCapHeight: { value: 0 },
    uCapCenterY: { value: BURST_HEIGHT_M },
    uEarlyRadius: { value: 0 },
    uTorusMorph: { value: 0 },
    uAnvilFactor: { value: 0 },
    uMushroomFactor: { value: 1.0 },
    uPileusFactor: { value: 0 },
    uVortexAngle: { value: 0 },
    uStemFactor: { value: 0 },
    uStemRadiusBase: { value: 0 },
    uStemRadiusWaist: { value: 0 },
    uStemTopY: { value: 0 },
    uStemRise: { value: 0 },
    uBaseSurgeRadius: { value: 0 },
    uBaseSurgeHeight: { value: 0 },
    uBaseSurgeAlpha: { value: 0 },
    uShockRadius: { value: 0 },
    uShockAlpha: { value: 0 },
    uCollarFactor: { value: 0 },
    uWilsonAlpha: { value: 0 },
    uWilsonRadius: { value: 0 },
    uValleyMode: { value: isValley ? 1.0 : 0.0 },
    uTemperatureK: { value: 292 },
    uCoreHeat: { value: 0 },
    uBlisterMottle: { value: 0 },
    uVioletGlow: { value: 0 },
    uDawnProgress: { value: 0 },
    uFlashIntensity: { value: 0 },
    uFlashColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uCapPos: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
    uFogZenith: { value: new THREE.Color(0x0c1324) },
  };

  const cloudMat = new THREE.ShaderMaterial({
    vertexShader: CLOUD_VERT,
    fragmentShader: CLOUD_FRAG,
    uniforms: cloudUniforms,
    depthWrite: true,
    transparent: false,
  });
  disposableMats.push(cloudMat);

  const cloudMesh = new THREE.Mesh(instGeo, cloudMat);
  cloudMesh.frustumCulled = false;
  cloudMesh.visible = false;
  group.add(cloudMesh);

  // =========================================================================
  // 1b. TURBULENT CONVECTIVE BLACKBODY PLASMA CORE SPHERE
  // =========================================================================
  const coreGeo = new THREE.IcosahedronGeometry(1, 4);
  disposableGeos.push(coreGeo);
  const coreUniforms = {
    uTime: { value: 0 },
    uHeat: { value: 1.0 },
    uBoost: { value: 2.0 },
    uFlashColor: { value: new THREE.Color(1, 0.96, 0.88) },
  };
  const coreMat = new THREE.ShaderMaterial({
    uniforms: coreUniforms,
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uHeat;
      uniform float uBoost;
      uniform vec3 uFlashColor;
      varying vec3 vNormalW;
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;

      float plasmaNoise(vec3 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 4; i++) {
          v += a * (sin(p.x * 2.1 + uTime * 2.8) * cos(p.y * 2.3 - uTime * 2.2) + cos(p.z * 2.5 + uTime * 1.9)) * 0.5;
          p = p * 2.15 + vec3(1.4, -1.9, 2.6);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 N = normalize(vNormalW);
        vec3 toCam = cameraPosition - vWorldPos;
        float vLen = length(toCam);
        vec3 V = vLen > 0.001 ? toCam / vLen : vec3(0.0, 0.0, 1.0);
        float gran = plasmaNoise(vLocalPos * 4.2);
        float limb = pow(max(0.05, abs(dot(N, V))), 0.45);
        float cell = clamp(0.68 + gran * 0.45, 0.25, 1.35);
        vec3 hotCol = mix(vec3(1.0, 0.52, 0.14), uFlashColor, clamp(uHeat * cell, 0.0, 1.0));
        gl_FragColor = vec4(min(hotCol * uBoost * (0.72 + 0.38 * limb) * cell, vec3(18.0)), 1.0);
      }
    `,
  });
  disposableMats.push(coreMat);
  const innerCoreSphere = new THREE.Mesh(coreGeo, coreMat);
  innerCoreSphere.visible = false;
  group.add(innerCoreSphere);

  // =========================================================================
  // 1c. ADDITIVE IONIZED-AIR PLASMA CORONA SHELL
  // =========================================================================
  const coronaGeo = new THREE.SphereGeometry(1, 32, 24);
  disposableGeos.push(coronaGeo);
  const coronaUniforms = {
    uTime: { value: 0 },
    uIntensity: { value: 0 },
    uVioletGlow: { value: 0 },
    uFlashColor: { value: new THREE.Color(1, 0.96, 0.88) },
  };
  const coronaMat = new THREE.ShaderMaterial({
    uniforms: coronaUniforms,
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uIntensity;
      uniform float uVioletGlow;
      uniform vec3 uFlashColor;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;

      void main() {
        vec3 N = normalize(vNormalW);
        vec3 toCam = cameraPosition - vWorldPos;
        float vLen = length(toCam);
        vec3 V = vLen > 0.001 ? toCam / vLen : vec3(0.0, 0.0, 1.0);
        float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.2);
        float flicker = 0.82 + 0.18 * sin(vLocalPos.y * 12.0 - uTime * 9.0 + vLocalPos.x * 8.0);
        vec3 ionized = mix(uFlashColor, vec3(0.62, 0.44, 1.0), clamp(uVioletGlow * 1.15, 0.0, 0.75));
        float a = fresnel * flicker * uIntensity;
        gl_FragColor = vec4(ionized * a * 1.45, clamp(a, 0.0, 0.78));
      }
    `,
  });
  disposableMats.push(coronaMat);
  const coronaMesh = new THREE.Mesh(coronaGeo, coronaMat);
  coronaMesh.frustumCulled = false;
  coronaMesh.visible = false;
  group.add(coronaMesh);

  // =========================================================================
  // 1d. INCANDESCENT RISING EMBERS & PLASMA SPARKS (550 Points)
  // =========================================================================
  const emberCount = 550;
  const emberGeo = new THREE.BufferGeometry();
  const emberSeedPos = new Float32Array(emberCount * 3);
  const emberSeeds = new Float32Array(emberCount * 4);
  for (let i = 0; i < emberCount; i++) {
    emberSeedPos[i * 3] = 0;
    emberSeedPos[i * 3 + 1] = 0;
    emberSeedPos[i * 3 + 2] = 0;
    emberSeeds[i * 4] = rand();
    emberSeeds[i * 4 + 1] = rand();
    emberSeeds[i * 4 + 2] = rand();
    emberSeeds[i * 4 + 3] = rand();
  }
  emberGeo.setAttribute('position', new THREE.BufferAttribute(emberSeedPos, 3));
  emberGeo.setAttribute('aEmberSeed', new THREE.BufferAttribute(emberSeeds, 4));
  emberGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 6000, 0), 50000);
  disposableGeos.push(emberGeo);

  const emberUniforms = {
    uTime: { value: 0 },
    uCapRadius: { value: 100 },
    uCapCenterY: { value: 50 },
    uStemTopY: { value: 40 },
    uStemRadiusWaist: { value: 40 },
    uMushroomFactor: { value: 1 },
    uDriftX: { value: 0 },
    uCoreHeat: { value: 1 },
    uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 1.5) : 1 },
  };
  const emberMat = new THREE.ShaderMaterial({
    uniforms: emberUniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      attribute vec4 aEmberSeed;
      uniform float uTime;
      uniform float uCapRadius;
      uniform float uCapCenterY;
      uniform float uStemTopY;
      uniform float uStemRadiusWaist;
      uniform float uMushroomFactor;
      uniform float uDriftX;
      uniform float uCoreHeat;
      uniform float uPixelRatio;
      varying float vLife;
      varying float vHeat;

      void main() {
        float phase = fract(aEmberSeed.y + uTime * (0.14 + 0.18 * aEmberSeed.w));
        float az = aEmberSeed.x * 6.2831853 + phase * (3.2 + aEmberSeed.z * 2.5);
        float inCap = step(0.45, aEmberSeed.z);
        float colRad = mix(uCapRadius * (0.28 + 0.65 * aEmberSeed.w), uStemRadiusWaist * (0.45 + 0.75 * aEmberSeed.w), uMushroomFactor);
        float rad = mix(
          colRad,
          uCapRadius * (0.28 + 0.68 * phase),
          inCap
        );
        float colTop = mix(max(12.0, uCapCenterY), max(30.0, uStemTopY * 1.05), uMushroomFactor);
        float y = mix(
          phase * colTop,
          uCapCenterY + (phase - 0.42) * uCapRadius * 0.88,
          inCap
        );
        float dx = mix(uDriftX * phase, uDriftX, inCap);
        vec3 wp = vec3(cos(az) * rad + dx, max(1.0, y), sin(az) * rad);
        vLife = smoothstep(0.0, 0.15, phase) * (1.0 - smoothstep(0.75, 1.0, phase)) * smoothstep(0.03, 0.22, uCoreHeat);
        vHeat = clamp(uCoreHeat * (0.8 + 0.5 * aEmberSeed.w), 0.15, 1.25);

        vec4 mv = viewMatrix * vec4(wp, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp((1300.0 / max(20.0, -mv.z)) * (0.7 + 1.1 * aEmberSeed.w) * uPixelRatio, 1.5, 7.5);
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vLife;
      varying float vHeat;
      void main() {
        vec2 c = gl_PointCoord - 0.5;
        float d = length(c);
        if (d > 0.5 || vLife <= 0.005) discard;
        float glow = exp(-d * d * 12.0) * vLife;
        vec3 col = mix(vec3(1.0, 0.38, 0.06), vec3(1.0, 0.92, 0.65), clamp(vHeat - 0.35, 0.0, 1.0));
        gl_FragColor = vec4(col * glow * 1.45, glow);
      }
    `,
  });
  disposableMats.push(emberMat);
  const emberPoints = new THREE.Points(emberGeo, emberMat);
  emberPoints.frustumCulled = false;
  emberPoints.visible = false;
  group.add(emberPoints);

  // =========================================================================
  // 2. GUY-WIRE "ROPE TRICK" PLASMA SPIKES (0.1 ms – 32 ms)
  // =========================================================================
  const ropeCount = 320;
  const ropeMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
  disposableMats.push(ropeMat);
  const ropeMesh = new THREE.InstancedMesh(boxGeo, ropeMat, ropeCount);
  ropeMesh.frustumCulled = false;
  ropeMesh.visible = false;
  const ropeSeeds: Array<{ wireIdx: number; frac: number; jx: number; jy: number; jz: number; sz: number }> = [];
  for (let i = 0; i < ropeCount; i++) {
    ropeSeeds.push({
      wireIdx: i % Math.max(1, guyWireAnchors.length),
      frac: rand(),
      jx: rand() - 0.5,
      jy: rand() - 0.5,
      jz: rand() - 0.5,
      sz: 0.45 + rand() * 0.95,
    });
  }
  group.add(ropeMesh);

  // =========================================================================
  // 3. TRANSLUCENT FRESNEL MACH-STEM SHOCKWAVE DOME
  // =========================================================================
  const shockGeo = new THREE.SphereGeometry(1, 64, 36, 0, Math.PI * 2, 0, Math.PI * 0.52);
  disposableGeos.push(shockGeo);
  const shockUniforms = {
    uAlpha: { value: 0 },
    uColor: { value: new THREE.Color(0xdbe9ff) },
    uRadius: { value: 1 },
  };
  const shockMat = new THREE.ShaderMaterial({
    uniforms: shockUniforms,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vNormalW = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uAlpha;
      uniform vec3 uColor;
      uniform float uRadius;
      varying vec3 vNormalW;
      varying vec3 vWorldPos;
      varying vec3 vLocalPos;
      void main() {
        vec3 N = normalize(vNormalW);
        vec3 V = normalize(cameraPosition - vWorldPos);
        float fresnel = pow(max(0.0001, 1.0 - abs(dot(N, V))), 2.8);
        float groundCollar = exp(-pow(max(0.0001, vLocalPos.y) / 0.14, 1.7)) * 1.45;
        float bands = 0.85 + 0.15 * sin(floor(vLocalPos.y * 64.0) * 1.7 + floor(atan(vLocalPos.z, vLocalPos.x + 0.0001) * 48.0));
        float topFade = 1.0 - smoothstep(0.25, 1.0, vLocalPos.y);
        float a = (fresnel * 1.15 + groundCollar * 0.55) * bands * (0.42 + 0.58 * topFade) * uAlpha;
        gl_FragColor = vec4(uColor * (1.0 + groundCollar * 0.45), clamp(a, 0.0, 0.72));
      }
    `,
  });
  disposableMats.push(shockMat);
  const shockMesh = new THREE.Mesh(shockGeo, shockMat);
  shockMesh.position.set(0, 0, 0);
  shockMesh.frustumCulled = false;
  shockMesh.visible = false;
  group.add(shockMesh);

  // =========================================================================
  // 3b. FIREBALL-LOCAL OPTICAL GLARE
  // =========================================================================
  const glareGeo = new THREE.PlaneGeometry(1, 1);
  disposableGeos.push(glareGeo);
  const glareUniforms = {
    uIntensity: { value: 0 },
    uColor: { value: new THREE.Color(1, 0.95, 0.86) },
    uSize: { value: 120 },
    uCenter: { value: new THREE.Vector3(0, BURST_HEIGHT_M, 0) },
    uAspect: { value: 1.0 },
  };
  const glareMat = new THREE.ShaderMaterial({
    uniforms: glareUniforms,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      uniform vec3 uCenter;
      uniform float uSize;
      varying vec2 vUv;
      void main() {
        vUv = uv * 2.0 - 1.0;
        vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
        vec3 camUp = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
        vec3 wp = uCenter + (camRight * position.x + camUp * position.y) * uSize;
        gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uIntensity;
      uniform vec3 uColor;
      varying vec2 vUv;

      void main() {
        if (uIntensity <= 0.001) discard;
        float r = length(vUv);
        float core = exp(-r * r * 18.0) * 1.35;
        float halo = exp(-r * 2.35) * 0.62;
        float ang = atan(vUv.y, vUv.x + 0.0001);
        float rays = pow(max(0.0001, abs(cos(ang * 3.0))), 26.0) * exp(-r * 3.4) * 0.55;
        float streakH = exp(-abs(vUv.y) * 52.0) * exp(-abs(vUv.x) * 1.55) * 0.85;
        float streakV = exp(-abs(vUv.x) * 58.0) * exp(-abs(vUv.y) * 2.4) * 0.38;
        float rimQ = (r - 0.42) * 7.5;
        float rim = exp(-(rimQ * rimQ)) * 0.22;
        float a = (core + halo + rays + streakH + streakV + rim) * uIntensity;
        vec3 c = uColor * (1.0 + rim * vec3(0.35, 0.12, 0.55).r * 2.0);
        gl_FragColor = vec4(c * a, clamp(a, 0.0, 1.0));
      }
    `,
  });
  disposableMats.push(glareMat);
  const glareMesh = new THREE.Mesh(glareGeo, glareMat);
  glareMesh.frustumCulled = false;
  glareMesh.renderOrder = 6;
  glareMesh.visible = false;
  group.add(glareMesh);

  // =========================================================================
  // 4. TRANSLUCENT SHOCKWAVE HAZE & SITE PYROLYSIS SMOKE PARTICLES
  //    (2,200 soft translucent haze particles scaled cleanly to yield)
  // =========================================================================
  const shockHazeCount = 2200;
  const shockHazeGeo = new THREE.BufferGeometry();
  const shPos = new Float32Array(shockHazeCount * 3);
  const shSeed = new Float32Array(shockHazeCount * 4);
  for (let i = 0; i < shockHazeCount; i++) {
    shPos[i * 3] = 0;
    shPos[i * 3 + 1] = 0;
    shPos[i * 3 + 2] = 0;
    shSeed[i * 4] = rand();
    shSeed[i * 4 + 1] = rand();
    shSeed[i * 4 + 2] = rand();
    shSeed[i * 4 + 3] = rand();
  }
  shockHazeGeo.setAttribute('position', new THREE.BufferAttribute(shPos, 3));
  shockHazeGeo.setAttribute('aSeed', new THREE.BufferAttribute(shSeed, 4));
  shockHazeGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 120, 0), 80000);
  disposableGeos.push(shockHazeGeo);

  const shockHazeUniforms = {
    uTime: { value: 0 },
    uShockRadius: { value: 0 },
    uEarlyRadius: { value: 0 },
    uMaxMachDust: { value: 1800 },
    uBaseSurgeAlpha: { value: 0 },
    uShockAlpha: { value: 0 },
    uValleyMode: { value: isValley ? 1.0 : 0.0 },
    uDawnProgress: { value: 0 },
    uFlashIntensity: { value: 0 },
    uFlashColor: { value: new THREE.Color(1, 0.96, 0.88) },
    uFogHorizonWest: { value: new THREE.Color(0x1f283a) },
    uFogHorizonEast: { value: new THREE.Color(0x6e4738) },
    uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 1.5) : 1 },
    uViewportH: { value: typeof window !== 'undefined' ? window.innerHeight : 900 },
  };

  const shockHazeMat = new THREE.ShaderMaterial({
    uniforms: shockHazeUniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    vertexShader: /* glsl */ `
      attribute vec4 aSeed;
      uniform float uTime;
      uniform float uShockRadius;
      uniform float uEarlyRadius;
      uniform float uMaxMachDust;
      uniform float uBaseSurgeAlpha;
      uniform float uShockAlpha;
      uniform float uPixelRatio;
      uniform float uViewportH;
      varying float vAlpha;
      varying float vDist;
      varying float vHeightNorm;
      varying float vShade;
      varying vec3 vWorldPos;

      void main() {
        float az = aSeed.x * 6.2831853 + (aSeed.w - 0.5) * 0.25;
        float distFade = 1.0 - smoothstep(uMaxMachDust * 0.35, uMaxMachDust, uShockRadius);
        float lag = mix(0.72, 0.995, pow(max(0.0001, aSeed.z), 0.65));
        float r = max(uEarlyRadius * 0.88, uShockRadius * lag);
        float swirl = sin(az * 7.0 + aSeed.z * 9.0 + uTime * 0.8) * (3.0 + r * 0.012);
        float hazeH = clamp(r * 0.048, 2.0, 34.0) * (0.25 + 0.75 * (1.0 - smoothstep(0.84, 1.0, lag)));
        float y = 0.8 + pow(max(0.0001, aSeed.y), 1.4) * hazeH;

        vec3 wp = vec3(cos(az) * (r + swirl), y, sin(az) * (r + swirl));
        vWorldPos = wp;
        vHeightNorm = aSeed.y;
        vShade = aSeed.w;

        float wakeFade = smoothstep(0.72, 0.88, lag) * (1.0 - smoothstep(0.96, 1.0, lag));
        vAlpha = distFade * wakeFade * clamp(uBaseSurgeAlpha * 0.42 + uShockAlpha * 0.55, 0.0, 1.0) * 0.22;

        if (vAlpha <= 0.004) {
          gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          gl_PointSize = 0.0;
          return;
        }

        vec4 mv = viewMatrix * vec4(wp, 1.0);
        vDist = -mv.z;
        gl_Position = projectionMatrix * mv;

        float worldSize = clamp(r * 0.009, 1.8, 16.0) * (0.6 + 0.7 * aSeed.w);
        gl_PointSize = clamp((worldSize * uViewportH * 0.92 / max(10.0, -mv.z)) * uPixelRatio, 1.5, 34.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uValleyMode;
      uniform float uDawnProgress;
      uniform float uFlashIntensity;
      uniform vec3 uFlashColor;
      uniform vec3 uFogHorizonWest;
      uniform vec3 uFogHorizonEast;
      varying float vAlpha;
      varying float vDist;
      varying float vHeightNorm;
      varying float vShade;
      varying vec3 vWorldPos;

      void main() {
        if (vAlpha <= 0.004) discard;
        vec2 c = gl_PointCoord - 0.5;
        float r = length(c) * 2.0;
        if (r > 1.0) discard;
        float puff = exp(-r * r * 3.8) * (1.0 - smoothstep(0.50, 1.0, r));

        vec3 dustA = mix(vec3(0.58, 0.48, 0.39), vec3(0.38, 0.37, 0.35), uValleyMode);
        vec3 dustB = mix(vec3(0.82, 0.74, 0.64), vec3(0.64, 0.64, 0.62), uValleyMode);
        vec3 col = mix(dustA, dustB, vHeightNorm * 0.65 + vShade * 0.35);

        float amb = mix(0.42, 0.70, uDawnProgress);
        col *= amb + uFlashColor * uFlashIntensity * 0.72;

        vec3 toCam = vWorldPos - cameraPosition;
        float cLen = length(toCam);
        vec3 viewDir = cLen > 0.001 ? toCam / cLen : vec3(0.0, 0.0, -1.0);
        vec3 fogCol = mix(uFogHorizonWest, uFogHorizonEast, smoothstep(-0.35, 0.85, viewDir.x));
        float fogAmt = clamp(1.0 - exp(-pow(max(0.0001, vDist) / 46000.0, 1.48)), 0.0, 0.88);
        col = mix(col, fogCol, fogAmt);

        gl_FragColor = vec4(max(vec3(0.0), col), clamp(puff * vAlpha, 0.0, 0.45));
      }
    `,
  });
  disposableMats.push(shockHazeMat);
  const shockHazePoints = new THREE.Points(shockHazeGeo, shockHazeMat);
  shockHazePoints.frustumCulled = false;
  shockHazePoints.renderOrder = 4;
  shockHazePoints.visible = false;
  group.add(shockHazePoints);

  interface DustPuff {
    cx: number;
    cy: number;
    cz: number;
    vx: number;
    vy: number;
    vz: number;
    startT: number;
    duration: number;
    maxSize: number;
    color: THREE.Color;
    isPyrolysis: boolean;
    distanceM: number;
    pyroJitter: number;
    burstJitter: number;
    enabled: boolean;
  }
  const puffs: DustPuff[] = [];
  const addSitePuffs = (
    site: { x: number; z: number; distanceM: number },
    pyroCount: number,
    burstCount: number,
    spread: number,
    burstSpeed: number,
    puffScale: number
  ) => {
    const gy = getTerrainHeight(site.x, site.z, mapId);
    const ox = site.x / Math.max(1, site.distanceM);
    const oz = site.z / Math.max(1, site.distanceM);
    for (let i = 0; i < pyroCount; i++) {
      puffs.push({
        cx: site.x + (rand() - 0.5) * spread * 0.7,
        cy: gy + 1.2 + rand() * 3.5,
        cz: site.z + (rand() - 0.5) * spread * 0.7,
        vx: (rand() - 0.5) * 1.4 + ox * 0.7,
        vy: 1.4 + rand() * 2.8,
        vz: (rand() - 0.5) * 1.4 + oz * 0.7,
        startT: 0.2,
        duration: 1.6 + rand() * 2.2,
        maxSize: (1.4 + rand() * 2.0) * puffScale,
        color: new THREE.Color(0xd2d0ca),
        isPyrolysis: true,
        distanceM: site.distanceM,
        pyroJitter: rand(),
        burstJitter: rand(),
        enabled: true,
      });
    }
    for (let i = 0; i < burstCount; i++) {
      const ang = (rand() - 0.5) * 1.5;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const dx = ox * ca - oz * sa;
      const dz = ox * sa + oz * ca;
      const spd = burstSpeed * (0.22 + rand() * 0.85);
      puffs.push({
        cx: site.x + (rand() - 0.5) * spread,
        cy: gy + 0.6 + rand() * 2.8,
        cz: site.z + (rand() - 0.5) * spread,
        vx: dx * spd,
        vy: (1.2 + rand() * 4.5) * puffScale,
        vz: dz * spd,
        startT: 1.0,
        duration: 5.0 + rand() * 7.5,
        maxSize: (2.2 + rand() * 3.8) * puffScale,
        color: new THREE.Color(isValley ? (rand() > 0.45 ? 0x736c63 : 0x5c5852) : rand() > 0.45 ? 0x9b8670 : 0x7e6b58),
        isPyrolysis: false,
        distanceM: site.distanceM,
        pyroJitter: rand(),
        burstJitter: rand(),
        enabled: true,
      });
    }
  };

  addSitePuffs(SITES.jumbo, 85, 380, 18, 22, 1.0);
  addSitePuffs(SITES.sheds, 140, 480, 28, 20, 1.05);
  addSitePuffs(SITES.town, 160, 520, 56, 22, 1.1);
  addSitePuffs(SITES.ranch, 40, 240, 34, 11, 0.9);
  addSitePuffs(SITES.weststop, 30, 160, 26, 9, 0.85);
  addSitePuffs(SITES.northsiding, 30, 160, 26, 9, 0.85);
  addSitePuffs(SITES.s10000, 0, 120, 30, 7, 0.75);

  const siteHazeGeo = new THREE.BufferGeometry();
  const sitePosArr = new Float32Array(puffs.length * 3);
  const siteColArr = new Float32Array(puffs.length * 3);
  const siteParamArr = new Float32Array(puffs.length * 2); // x = worldSize, y = alpha
  for (let i = 0; i < puffs.length; i++) {
    siteColArr[i * 3] = puffs[i].color.r;
    siteColArr[i * 3 + 1] = puffs[i].color.g;
    siteColArr[i * 3 + 2] = puffs[i].color.b;
  }
  const sitePosAttr = new THREE.BufferAttribute(sitePosArr, 3);
  sitePosAttr.setUsage(THREE.DynamicDrawUsage);
  const siteParamAttr = new THREE.BufferAttribute(siteParamArr, 2);
  siteParamAttr.setUsage(THREE.DynamicDrawUsage);
  siteHazeGeo.setAttribute('position', sitePosAttr);
  siteHazeGeo.setAttribute('aColor', new THREE.BufferAttribute(siteColArr, 3));
  siteHazeGeo.setAttribute('aParam', siteParamAttr);
  siteHazeGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 60, 0), 30000);
  disposableGeos.push(siteHazeGeo);

  const siteHazeUniforms = {
    uLightTint: { value: new THREE.Color(1, 1, 1) },
    uPixelRatio: shockHazeUniforms.uPixelRatio,
    uViewportH: shockHazeUniforms.uViewportH,
  };
  const siteHazeMat = new THREE.ShaderMaterial({
    uniforms: siteHazeUniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute vec2 aParam;
      uniform float uPixelRatio;
      uniform float uViewportH;
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vColor = aColor;
        vAlpha = aParam.y;
        vec4 mv = viewMatrix * modelMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp((aParam.x * uViewportH * 0.95 / max(6.0, -mv.z)) * uPixelRatio, 1.5, 48.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uLightTint;
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        if (vAlpha <= 0.005) discard;
        vec2 c = gl_PointCoord - 0.5;
        float r = length(c) * 2.0;
        if (r > 1.0) discard;
        float soft = exp(-r * r * 3.4) * (1.0 - smoothstep(0.5, 1.0, r));
        gl_FragColor = vec4(vColor * uLightTint, soft * vAlpha);
      }
    `,
  });
  disposableMats.push(siteHazeMat);
  const siteHazePoints = new THREE.Points(siteHazeGeo, siteHazeMat);
  siteHazePoints.frustumCulled = false;
  siteHazePoints.renderOrder = 4;
  siteHazePoints.visible = false;
  group.add(siteHazePoints);

  const setYield = (yieldKt: number) => {
    for (let i = 0; i < puffs.length; i++) {
      const p = puffs[i];
      const arrival = getShockArrivalTime(p.distanceM, yieldKt);
      const psi = getPeakOverpressurePsi(p.distanceM, yieldKt);
      p.enabled = psi >= (p.isPyrolysis ? 1.1 : 0.28);
      if (p.isPyrolysis) {
        p.startT = 0.14 + p.pyroJitter * Math.max(0.4, arrival - 0.35);
      } else {
        p.startT = arrival + p.burstJitter * 0.55;
      }
    }
  };
  setYield(initialYieldKt);

  const _pos = new THREE.Vector3();
  const _scale = new THREE.Vector3();
  const _quat = new THREE.Quaternion();
  const _mat = new THREE.Matrix4();
  const zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);
  const _ropeCol = new THREE.Color();

  const update = (
    blast: BlastState,
    dawnProgress: number,
    fogWest: THREE.Color,
    fogEast: THREE.Color,
    fogZenith: THREE.Color,
    cameraPos: THREE.Vector3
  ) => {
    const t = blast.t;
    if (!blast.detonated || t <= 0.00001) {
      cloudMesh.visible = false;
      innerCoreSphere.visible = false;
      coronaMesh.visible = false;
      emberPoints.visible = false;
      ropeMesh.visible = false;
      shockMesh.visible = false;
      shockHazePoints.visible = false;
      siteHazePoints.visible = false;
      glareMesh.visible = false;
      return;
    }

    cloudMesh.visible = true;
    cloudUniforms.uTime.value = t;
    cloudUniforms.uCapRadius.value = blast.capRadius;
    cloudUniforms.uCapHeight.value = blast.capHeight;
    cloudUniforms.uCapCenterY.value = blast.capCenterY;
    cloudUniforms.uEarlyRadius.value = blast.earlyFireballRadius;
    cloudUniforms.uTorusMorph.value = blast.torusMorph;
    cloudUniforms.uAnvilFactor.value = blast.anvilFactor;
    cloudUniforms.uMushroomFactor.value = blast.mushroomFactor;
    cloudUniforms.uPileusFactor.value = blast.pileusFactor;
    cloudUniforms.uVortexAngle.value = blast.vortexAngle;
    cloudUniforms.uStemFactor.value = blast.stemFactor;
    cloudUniforms.uStemRadiusBase.value = blast.stemRadiusBase;
    cloudUniforms.uStemRadiusWaist.value = blast.stemRadiusWaist;
    cloudUniforms.uStemTopY.value = blast.stemTopY;
    cloudUniforms.uStemRise.value = blast.stemRise;
    cloudUniforms.uBaseSurgeRadius.value = blast.baseSurgeRadius;
    cloudUniforms.uBaseSurgeHeight.value = blast.baseSurgeHeight;
    cloudUniforms.uBaseSurgeAlpha.value = blast.baseSurgeAlpha;
    cloudUniforms.uShockRadius.value = blast.shockRadius;
    cloudUniforms.uShockAlpha.value = blast.shockAlpha;
    cloudUniforms.uCollarFactor.value = blast.collarFactor;
    cloudUniforms.uWilsonAlpha.value = blast.wilsonAlpha;
    cloudUniforms.uWilsonRadius.value = blast.wilsonRadius;
    cloudUniforms.uTemperatureK.value = blast.temperatureK;
    cloudUniforms.uCoreHeat.value = blast.coreHeat;
    cloudUniforms.uBlisterMottle.value = blast.blisterMottle;
    cloudUniforms.uVioletGlow.value = blast.violetGlow;
    cloudUniforms.uDawnProgress.value = dawnProgress;
    cloudUniforms.uFlashIntensity.value = blast.flashIntensity;
    cloudUniforms.uFlashColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    cloudUniforms.uCapPos.value.set(0, blast.capCenterY, 0);
    cloudUniforms.uFogHorizonWest.value.copy(fogWest);
    cloudUniforms.uFogHorizonEast.value.copy(fogEast);
    cloudUniforms.uFogZenith.value.copy(fogZenith);

    const subPlume = 1.0 - blast.mushroomFactor;
    const subDriftX = subPlume * smoothstep(4.0, 85.0, t) * blast.capRadius * 0.24;
    const shearX =
      subDriftX +
      blast.mushroomFactor *
        smoothstep(1400, 42000, blast.capCenterY) *
        Math.max(180, blast.capRadius * 0.16) *
        (0.35 + 0.65 * smoothstep(20, 400, t));

    // Fireball-local optical glare
    const glareVis = blast.luminosity > 0.015;
    glareMesh.visible = glareVis;
    if (glareVis) {
      glareUniforms.uCenter.value.set(shearX, Math.max(18, blast.capCenterY), 0);
      const camDist = cameraPos.distanceTo(glareUniforms.uCenter.value);
      glareUniforms.uSize.value = clamp(blast.capRadius * 5.6 + camDist * 0.045 + 22, 26, 12000);
      glareUniforms.uIntensity.value =
        clamp(blast.luminosity * 1.42, 0, 2.5) * clamp(0.55 + camDist / 900, 0.55, 1.0);
      glareUniforms.uColor.value.setRGB(
        Math.min(1.35, blast.flashRGB[0] * 1.12),
        Math.min(1.35, blast.flashRGB[1] * 1.06),
        Math.min(1.35, blast.flashRGB[2] * 1.02)
      );
    }

    // Turbulent Convective Blackbody Plasma Core Sphere
    const plugVis = t < 3.6 && blast.coreHeat > 0.06;
    innerCoreSphere.visible = plugVis;
    if (plugVis) {
      const fade = 1.0 - smoothstep(1.2, 3.6, t);
      const rPlug = blast.capRadius * 0.72 * fade;
      innerCoreSphere.position.set(shearX * 0.5, Math.max(rPlug * 0.15, blast.capCenterY), 0);
      innerCoreSphere.scale.set(rPlug, rPlug * 0.78, rPlug);
      coreUniforms.uTime.value = t;
      coreUniforms.uHeat.value = blast.coreHeat;
      coreUniforms.uBoost.value = t < 0.005 ? 2.75 : (1.0 - blast.blisterMottle * 0.52) * 2.15;
      coreUniforms.uFlashColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    }

    // Additive Ionized-Air Plasma Corona Shell
    const coronaVis = blast.luminosity > 0.04 && t < 18.0;
    coronaMesh.visible = coronaVis;
    if (coronaVis) {
      const rCor = blast.capRadius * 1.14;
      coronaMesh.position.set(shearX * 0.55, Math.max(rCor * 0.2, blast.capCenterY), 0);
      coronaMesh.scale.set(rCor, rCor * mixY(blast.torusMorph), rCor);
      coronaUniforms.uTime.value = t;
      coronaUniforms.uIntensity.value = clamp(blast.luminosity * 0.42, 0, 0.75) * (1.0 - smoothstep(8.0, 18.0, t));
      coronaUniforms.uVioletGlow.value = blast.violetGlow;
      coronaUniforms.uFlashColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
    }

    // Incandescent Rising Embers & Sparks
    const embersVis = t > 0.02 && t < 65.0 && blast.coreHeat > 0.03;
    emberPoints.visible = embersVis;
    if (embersVis) {
      emberUniforms.uTime.value = t;
      emberUniforms.uCapRadius.value = blast.capRadius;
      emberUniforms.uCapCenterY.value = blast.capCenterY;
      emberUniforms.uStemTopY.value = blast.stemTopY;
      emberUniforms.uStemRadiusWaist.value =
        blast.mushroomFactor > 0.1 ? Math.max(18, blast.stemRadiusWaist) : Math.max(4, blast.capRadius * 0.45);
      emberUniforms.uMushroomFactor.value = blast.mushroomFactor;
      emberUniforms.uDriftX.value = subDriftX;
      emberUniforms.uCoreHeat.value = blast.coreHeat;
    }

    // Guy-wire Rope-Trick plasma spikes
    if (blast.ropeTrickFactor > 0.01 && guyWireAnchors.length > 0) {
      ropeMesh.visible = true;
      const isBlue = t < 0.0025;
      _ropeCol.setRGB(isBlue ? 1.85 : 2.15, isBlue ? 2.1 : 1.65, isBlue ? 2.65 : 0.85);
      ropeMat.color.copy(_ropeCol);
      for (let i = 0; i < ropeCount; i++) {
        const s = ropeSeeds[i];
        const gw = guyWireAnchors[s.wireIdx];
        const maxDist = Math.min(gw.length * 1.45, blast.ropeTrickLength);
        const startDist = blast.earlyFireballRadius * 0.78;
        const along = startDist + s.frac * Math.max(2.0, maxDist - startDist);
        if (along > maxDist) {
          ropeMesh.setMatrixAt(i, zeroMat);
          continue;
        }
        const taper = 1.0 - s.frac * 0.78;
        const spread = (1.1 + (1.0 - s.frac) * 3.8) * blast.ropeTrickFactor;
        _pos.copy(gw.top).addScaledVector(gw.dir, along);
        _pos.x += s.jx * spread;
        _pos.y = Math.max(0.5, _pos.y + s.jy * spread);
        _pos.z += s.jz * spread;
        const sz = s.sz * (1.2 + taper * 3.4) * blast.ropeTrickFactor;
        _scale.set(sz, sz, sz);
        _mat.compose(_pos, _quat, _scale);
        ropeMesh.setMatrixAt(i, _mat);
      }
      ropeMesh.instanceMatrix.needsUpdate = true;
    } else {
      ropeMesh.visible = false;
    }

    // Translucent Mach-stem shockwave dome
    if (blast.shockAlpha > 0.002 && blast.shockRadius > 20) {
      shockMesh.visible = true;
      shockMesh.scale.set(blast.shockRadius, blast.shockRadius * 0.92, blast.shockRadius);
      shockUniforms.uAlpha.value = clamp(blast.shockAlpha * 1.15, 0, 0.85);
      shockUniforms.uRadius.value = blast.shockRadius;
      shockUniforms.uColor.value.setRGB(
        0.86 + blast.flashRGB[0] * 0.25 * blast.flashIntensity,
        0.91 + blast.flashRGB[1] * 0.18 * blast.flashIntensity,
        1.0
      );
    } else {
      shockMesh.visible = false;
    }

    // Translucent Shockwave-Trailing Smoke Haze Particles
    const maxMachDust = clamp(1600 * Math.cbrt(Math.max(0.001, blast.yieldKt) / YIELD_KT), 320, 4800);
    const hasShockHaze =
      blast.shockRadius > 16 &&
      blast.shockRadius < maxMachDust &&
      (blast.baseSurgeAlpha > 0.008 || blast.shockAlpha > 0.005);
    shockHazePoints.visible = hasShockHaze;
    if (hasShockHaze) {
      shockHazeUniforms.uTime.value = t;
      shockHazeUniforms.uShockRadius.value = blast.shockRadius;
      shockHazeUniforms.uEarlyRadius.value = blast.earlyFireballRadius;
      shockHazeUniforms.uMaxMachDust.value = maxMachDust;
      shockHazeUniforms.uBaseSurgeAlpha.value = blast.baseSurgeAlpha;
      shockHazeUniforms.uShockAlpha.value = blast.shockAlpha;
      shockHazeUniforms.uDawnProgress.value = dawnProgress;
      shockHazeUniforms.uFlashIntensity.value = blast.flashIntensity;
      shockHazeUniforms.uFlashColor.value.setRGB(blast.flashRGB[0], blast.flashRGB[1], blast.flashRGB[2]);
      shockHazeUniforms.uFogHorizonWest.value.copy(fogWest);
      shockHazeUniforms.uFogHorizonEast.value.copy(fogEast);
      if (typeof window !== 'undefined') {
        shockHazeUniforms.uViewportH.value = window.innerHeight;
      }
    }

    // Site pyrolysis smoke & impact haze plumes (translucent particles)
    const lit = clamp(0.42 + dawnProgress * 0.22 + blast.flashIntensity * 1.15, 0.35, 1.85);
    siteHazeUniforms.uLightTint.value.setRGB(
      lit * (0.85 + blast.flashRGB[0] * 0.25),
      lit * (0.85 + blast.flashRGB[1] * 0.22),
      lit * (0.90 + blast.flashRGB[2] * 0.18)
    );
    let anyPuff = false;
    for (let i = 0; i < puffs.length; i++) {
      const p = puffs[i];
      if (!p.enabled) {
        siteParamArr[i * 2 + 1] = 0;
        continue;
      }
      const age = t - p.startT;
      if (age <= 0 || age >= p.duration) {
        siteParamArr[i * 2 + 1] = 0;
        continue;
      }
      anyPuff = true;
      const u = age / p.duration;
      const dragT = p.isPyrolysis ? age : (1 - Math.exp(-age * 0.52)) / 0.52;
      sitePosArr[i * 3] = p.cx + p.vx * dragT;
      sitePosArr[i * 3 + 1] = Math.max(p.cy, p.cy + p.vy * dragT);
      sitePosArr[i * 3 + 2] = p.cz + p.vz * dragT;
      const grow = smoothstep(0.0, 0.22, u) * (1.0 - smoothstep(0.45, 1.0, u));
      siteParamArr[i * 2] = p.maxSize * (0.65 + 0.75 * u);
      siteParamArr[i * 2 + 1] = grow * (p.isPyrolysis ? 0.38 : 0.44);
    }
    siteHazePoints.visible = anyPuff;
    if (anyPuff) {
      sitePosAttr.needsUpdate = true;
      siteParamAttr.needsUpdate = true;
    }
  };

  const dispose = () => {
    for (const g of disposableGeos) g.dispose();
    for (const m of disposableMats) m.dispose();
  };

  return { group, setYield, update, dispose };
}

function mixY(torusMorph: number): number {
  return 0.88 - torusMorph * 0.24;
}
