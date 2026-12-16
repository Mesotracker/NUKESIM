import { clamp } from './physics';

export class TrinityAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private windGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private muted = false;
  private unlocked = false;
  private lastCountdownSec: number | null = null;
  private shockFiredForRun = false;
  private zeroFiredForRun = false;

  public unlock(): void {
    if (this.unlocked && this.ctx) {
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      return;
    }
    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.72;
      this.masterGain.connect(this.ctx.destination);

      // Build reusable 3-second soft brown/pink noise buffer
      const sr = this.ctx.sampleRate;
      const len = sr * 3;
      this.noiseBuffer = this.ctx.createBuffer(1, len, sr);
      const data = this.noiseBuffer.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      for (let i = 0; i < len; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.09;
        b6 = white * 0.115926;
      }

      // Gentle continuous Jornada del Muerto pre-dawn wind bed
      const windSrc = this.ctx.createBufferSource();
      windSrc.buffer = this.noiseBuffer;
      windSrc.loop = true;
      const windFilter = this.ctx.createBiquadFilter();
      windFilter.type = 'bandpass';
      windFilter.frequency.value = 185;
      windFilter.Q.value = 0.9;
      this.windGain = this.ctx.createGain();
      this.windGain.gain.value = 0.14;
      windSrc.connect(windFilter);
      windFilter.connect(this.windGain);
      this.windGain.connect(this.masterGain);
      windSrc.start();

      this.unlocked = true;
    } catch {
      // Ignore Web Audio errors on restricted devices
    }
  }

  public setMuted(m: boolean): void {
    this.muted = m;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(m ? 0 : 0.72, this.ctx.currentTime, 0.04);
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public resetTriggers(t: number, arrivalS: number): void {
    this.lastCountdownSec = t < 0 ? Math.ceil(t) : null;
    this.zeroFiredForRun = t > 0;
    this.shockFiredForRun = t >= arrivalS;
  }

  private playPip(freq: number, dur: number, vol: number): void {
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(vol, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(gain);
    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + dur + 0.02);
  }

  private playShockBoom(peakPsi: number, distanceM: number, timeScale: number): void {
    if (!this.ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = this.ctx.currentTime;
    const intensity = clamp(Math.log10(1 + peakPsi * 4.0) / 1.9, 0.35, 1.0);
    const stretch = clamp(1 / Math.max(0.25, Math.min(1.0, timeScale)), 1.0, 2.2);

    // 1. Sub-bass N-wave pressure punch
    const sub = this.ctx.createOscillator();
    const subGain = this.ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(118 * (0.75 + 0.25 * intensity), now);
    sub.frequency.exponentialRampToValueAtTime(22, now + 0.55 * stretch);
    subGain.gain.setValueAtTime(0.0001, now);
    subGain.gain.linearRampToValueAtTime(0.95 * intensity, now + 0.012);
    subGain.gain.exponentialRampToValueAtTime(0.0001, now + 2.4 * stretch);
    sub.connect(subGain);
    subGain.connect(this.masterGain);
    sub.start(now);
    sub.stop(now + 2.6 * stretch);

    // 2. Sharp shock-front supersonic crack (brighter closer in)
    const crack = this.ctx.createBufferSource();
    crack.buffer = this.noiseBuffer;
    const crackFilter = this.ctx.createBiquadFilter();
    crackFilter.type = 'lowpass';
    const cutoff = clamp(2400 / (1 + distanceM / 2800), 340, 2600);
    crackFilter.frequency.setValueAtTime(cutoff, now);
    crackFilter.frequency.exponentialRampToValueAtTime(110, now + 1.8 * stretch);
    const crackGain = this.ctx.createGain();
    crackGain.gain.setValueAtTime(0.0001, now);
    crackGain.gain.linearRampToValueAtTime(1.1 * intensity, now + 0.008);
    crackGain.gain.exponentialRampToValueAtTime(0.0001, now + 3.2 * stretch);
    crack.connect(crackFilter);
    crackFilter.connect(crackGain);
    crackGain.connect(this.masterGain);
    crack.start(now);
    crack.stop(now + 3.4 * stretch);

    // 3. Long rolling desert-and-Oscura-Mountain echo thunder (8–11 s)
    const rumble = this.ctx.createBufferSource();
    rumble.buffer = this.noiseBuffer;
    rumble.loop = true;
    const rumbleFilter = this.ctx.createBiquadFilter();
    rumbleFilter.type = 'lowpass';
    rumbleFilter.frequency.setValueAtTime(220, now + 0.4);
    rumbleFilter.frequency.exponentialRampToValueAtTime(62, now + 9.5);
    const rumbleGain = this.ctx.createGain();
    rumbleGain.gain.setValueAtTime(0.0001, now);
    rumbleGain.gain.linearRampToValueAtTime(0.58 * intensity, now + 0.65);
    rumbleGain.gain.exponentialRampToValueAtTime(0.18 * intensity, now + 3.8);
    // Secondary faint mountain-escarpment echo reflection
    rumbleGain.gain.linearRampToValueAtTime(0.32 * intensity, now + 4.9);
    rumbleGain.gain.exponentialRampToValueAtTime(0.0001, now + 10.5);
    rumble.connect(rumbleFilter);
    rumbleFilter.connect(rumbleGain);
    rumbleGain.connect(this.masterGain);
    rumble.start(now);
    rumble.stop(now + 10.8);
  }

  public update(
    t: number,
    playing: boolean,
    timeScale: number,
    cameraDistM: number,
    cameraArrivalS: number,
    cameraPeakPsi: number
  ): void {
    if (!this.unlocked || !this.ctx || !this.windGain) return;

    // Modulate desert wind subtly (quiets eerily in the silent flash before the shock hits)
    const inSilentFlash = t > 0 && t < cameraArrivalS;
    const targetWind = playing ? (inSilentFlash ? 0.04 : 0.14) : 0.09;
    this.windGain.gain.setTargetAtTime(targetWind, this.ctx.currentTime, 0.12);

    if (!playing || this.muted) return;

    // Countdown radio pips (-10 .. -1)
    if (t < 0 && t >= -10.0) {
      const sec = Math.ceil(t);
      if (this.lastCountdownSec === null || sec > this.lastCountdownSec) {
        if (sec <= -1) {
          this.playPip(sec >= -3 ? 960 : 780, 0.075, 0.14);
        }
      }
      this.lastCountdownSec = sec;
    }

    // Detonation firing relay click at T = 0
    if (t > 0 && !this.zeroFiredForRun) {
      this.zeroFiredForRun = true;
      this.playPip(1320, 0.055, 0.16);
    }

    // Physically delayed N-wave shockwave boom at exact arrival time!
    if (t >= cameraArrivalS && !this.shockFiredForRun && t > 0) {
      this.shockFiredForRun = true;
      this.playShockBoom(cameraPeakPsi, cameraDistM, timeScale);
    }
  }

  public dispose(): void {
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
