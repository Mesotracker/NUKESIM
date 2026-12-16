import * as THREE from 'three';

const _tmpColor = new THREE.Color();

// 6 box face definitions: normal + 4 CCW corners in [0..1] + baked directional AO multiplier
const FACES = [
  // +Y top
  { n: [0, 1, 0], c: [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]], shade: 1.06 },
  // -Y bottom
  { n: [0, -1, 0], c: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], shade: 0.62 },
  // +X east
  { n: [1, 0, 0], c: [[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]], shade: 0.94 },
  // -X west
  { n: [-1, 0, 0], c: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]], shade: 0.84 },
  // +Z south
  { n: [0, 0, 1], c: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], shade: 0.91 },
  // -Z north
  { n: [0, 0, -1], c: [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]], shade: 0.80 },
] as const;

export interface VoxelColorSpec {
  hex: number;
  jitter?: number; // slight brightness jitter (default 0.04)
  emissive?: boolean; // when true, stores >1 linear color for HDR bloom (or boosted brightness)
}

export class VoxelBuilder {
  private positions: number[] = [];
  private normals: number[] = [];
  private colors: number[] = [];
  private indices: number[] = [];
  private seed = 1337;

  constructor(seed = 1337) {
    this.seed = seed >>> 0;
  }

  private rand(): number {
    let a = (this.seed = (this.seed + 0x6d2b79f5) | 0);
    a = Math.imul(a ^ (a >>> 15), 1 | a);
    a = (a + Math.imul(a ^ (a >>> 7), 61 | a)) ^ a;
    return ((a ^ (a >>> 14)) >>> 0) / 4294967296;
  }

  /**
   * Adds a single axis-aligned rectangular prism with min corner (x, y, z) and size (w, h, d).
   */
  addPrism(
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    colorHex: number,
    jitter = 0.045,
    skipBottom = false,
    brightness = 1.0
  ): void {
    if (w <= 0 || h <= 0 || d <= 0) return;
    _tmpColor.setHex(colorHex);
    const j = (this.rand() - 0.5) * 2 * jitter;
    const baseR = Math.max(0, _tmpColor.r + j) * brightness;
    const baseG = Math.max(0, _tmpColor.g + j) * brightness;
    const baseB = Math.max(0, _tmpColor.b + j) * brightness;

    for (let f = 0; f < 6; f++) {
      if (skipBottom && f === 1) continue;
      const face = FACES[f];
      const vStart = this.positions.length / 3;
      const s = face.shade;
      for (let i = 0; i < 4; i++) {
        const corner = face.c[i];
        this.positions.push(x + corner[0] * w, y + corner[1] * h, z + corner[2] * d);
        this.normals.push(face.n[0], face.n[1], face.n[2]);
        this.colors.push(baseR * s, baseG * s, baseB * s);
      }
      this.indices.push(vStart, vStart + 1, vStart + 2, vStart, vStart + 2, vStart + 3);
    }
  }

  /**
   * Adds a prism centered on X and Z, resting at y (bottom = y).
   */
  addCentered(
    cx: number,
    y: number,
    cz: number,
    w: number,
    h: number,
    d: number,
    colorHex: number,
    jitter = 0.045,
    skipBottom = false,
    brightness = 1.0
  ): void {
    this.addPrism(cx - w * 0.5, y, cz - d * 0.5, w, h, d, colorHex, jitter, skipBottom, brightness);
  }

  /**
   * Subdivides a volume into crisp visible microvoxel bricks/blocks with alternating tones.
   */
  addVoxelWall(
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    voxelSize: number,
    palette: number[],
    jitter = 0.05
  ): void {
    const nx = Math.max(1, Math.round(w / voxelSize));
    const ny = Math.max(1, Math.round(h / voxelSize));
    const nz = Math.max(1, Math.round(d / voxelSize));
    const sx = w / nx;
    const sy = h / ny;
    const sz = d / nz;
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let iz = 0; iz < nz; iz++) {
          // Only emit surface shell if wall is thick
          if (ix > 0 && ix < nx - 1 && iy > 0 && iy < ny - 1 && iz > 0 && iz < nz - 1) continue;
          const col = palette[Math.floor(this.rand() * palette.length)];
          // Slight ground-contact darkening on bottom course
          const ao = iy === 0 ? 0.88 : 1.0;
          this.addPrism(x + ix * sx, y + iy * sy, z + iz * sz, sx, sy, sz, col, jitter, iy === 0, ao);
        }
      }
    }
  }

  /**
   * Draws a stepped microvoxel line segment from (x0,y0,z0) to (x1,y1,z1) — ideal for steel struts,
   * X-bracing, ladders, guy wires, and diagonal trusses!
   */
  addVoxelLine(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    thickness: number,
    colorHex: number,
    stepScale = 0.85,
    jitter = 0.035
  ): void {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const dist = Math.hypot(dx, dy, dz);
    const steps = Math.max(1, Math.ceil(dist / (thickness * stepScale)));
    const half = thickness * 0.5;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      this.addPrism(
        x0 + dx * t - half,
        y0 + dy * t - half,
        z0 + dz * t - half,
        thickness,
        thickness,
        thickness,
        colorHex,
        jitter
      );
    }
  }

  /**
   * Builds a crisp hollow or solid vertical stepped microvoxel cylinder.
   */
  addCylinder(
    cx: number,
    y: number,
    cz: number,
    radius: number,
    height: number,
    voxelSize: number,
    palette: number[],
    hollow = false,
    wallThickness = voxelSize
  ): void {
    const rSteps = Math.max(1, Math.ceil(radius / voxelSize));
    const hSteps = Math.max(1, Math.ceil(height / voxelSize));
    const sy = height / hSteps;
    const r2 = radius * radius;
    const ri2 = hollow ? Math.max(0, radius - wallThickness) ** 2 : -1;

    for (let ix = -rSteps; ix <= rSteps; ix++) {
      for (let iz = -rSteps; iz <= rSteps; iz++) {
        const px = ix * voxelSize;
        const pz = iz * voxelSize;
        const d2 = px * px + pz * pz;
        if (d2 > r2 || d2 < ri2) continue;
        // Skip interior columns when solid
        const isEdge =
          (px + voxelSize) ** 2 + pz * pz > r2 ||
          (px - voxelSize) ** 2 + pz * pz > r2 ||
          px * px + (pz + voxelSize) ** 2 > r2 ||
          px * px + (pz - voxelSize) ** 2 > r2 ||
          (hollow &&
            ((px + voxelSize) ** 2 + pz * pz < ri2 ||
              (px - voxelSize) ** 2 + pz * pz < ri2 ||
              px * px + (pz + voxelSize) ** 2 < ri2 ||
              px * px + (pz - voxelSize) ** 2 < ri2));

        if (!isEdge && !hollow) {
          // Top cap voxel
          const col = palette[Math.floor(this.rand() * palette.length)];
          this.addPrism(
            cx + px - voxelSize * 0.5,
            y + height - sy,
            cz + pz - voxelSize * 0.5,
            voxelSize,
            sy,
            voxelSize,
            col,
            0.04,
            true
          );
          continue;
        }
        for (let iy = 0; iy < hSteps; iy++) {
          const col = palette[Math.floor(this.rand() * palette.length)];
          const ao = iy === 0 ? 0.86 : 1.0;
          this.addPrism(
            cx + px - voxelSize * 0.5,
            y + iy * sy,
            cz + pz - voxelSize * 0.5,
            voxelSize,
            sy,
            voxelSize,
            col,
            0.04,
            iy === 0,
            ao
          );
        }
      }
    }
  }

  /**
   * Builds a stepped voxel dome/sphere centered at (cx, cy, cz).
   */
  addSphere(
    cx: number,
    cy: number,
    cz: number,
    radius: number,
    voxelSize: number,
    palette: number[],
    jitter = 0.05
  ): void {
    const n = Math.max(1, Math.ceil(radius / voxelSize));
    const r2 = radius * radius;
    const rIn2 = Math.max(0, radius - voxelSize * 1.15) ** 2;
    const half = voxelSize * 0.5;
    for (let ix = -n; ix <= n; ix++) {
      for (let iy = -n; iy <= n; iy++) {
        for (let iz = -n; iz <= n; iz++) {
          const px = ix * voxelSize;
          const py = iy * voxelSize;
          const pz = iz * voxelSize;
          const d2 = px * px + py * py + pz * pz;
          if (d2 > r2 || d2 < rIn2) continue;
          const col = palette[Math.floor(this.rand() * palette.length)];
          this.addPrism(cx + px - half, cy + py - half, cz + pz - half, voxelSize, voxelSize, voxelSize, col, jitter);
        }
      }
    }
  }

  build(): THREE.BufferGeometry {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(this.positions, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(this.normals, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(this.colors, 3));
    geo.setIndex(this.indices);
    geo.computeBoundingSphere();
    return geo;
  }

  get triangleCount(): number {
    return this.indices.length / 3;
  }
}
