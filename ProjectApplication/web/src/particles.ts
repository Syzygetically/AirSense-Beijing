import type { Map as MapLibreMap } from "maplibre-gl";

/** Wind at a point: [u east, v north] in m/s, or null where there is no field. */
export type WindSampler = (lon: number, lat: number) => [number, number] | null;
export type Bbox = [number, number, number, number];

export interface ParticleOptions {
  /** particles per CSS pixel of the seeded area */
  perPixel: number;
  minCount: number;
  maxCount: number;
  /** lifetime in frames (each particle draws a random share of it, so births stay desynchronised) */
  maxAge: number;
  /** positions kept per particle (trail length in frames) */
  trail: number;
  /** 1 = 0.8 screen px per frame per m/s, at any zoom */
  speed: number;
  lineWidth: number;
  alpha: number;
}

export const DEFAULT_OPTIONS: ParticleOptions = {
  perPixel: 1 / 300,
  minCount: 200,
  maxCount: 2200,
  maxAge: 110,
  trail: 12,
  speed: 1,
  lineWidth: 1.15,
  alpha: 0.9,
};

export function degreesPerFrame(zoom: number, speed: number): number {
  return (speed * 0.8 * 360) / (512 * Math.pow(2, zoom));
}

/** One advection step: position after moving with wind (u, v) for `k` degrees per (m/s) per frame. */
export function advect(lon: number, lat: number, u: number, v: number, k: number): [number, number] {
  const cosLat = Math.max(0.2, Math.cos((lat * Math.PI) / 180));
  return [lon + (u * k) / cosLat, lat + v * k];
}

export function intersectBbox(a: Bbox, b: Bbox): Bbox | null {
  const minLon = Math.max(a[0], b[0]);
  const minLat = Math.max(a[1], b[1]);
  const maxLon = Math.min(a[2], b[2]);
  const maxLat = Math.min(a[3], b[3]);
  return minLon < maxLon && minLat < maxLat ? [minLon, minLat, maxLon, maxLat] : null;
}

export function particleCount(pixelArea: number, opts: Pick<ParticleOptions, "perPixel" | "minCount" | "maxCount"> = DEFAULT_OPTIONS): number {
  return Math.round(Math.min(opts.maxCount, Math.max(opts.minCount, pixelArea * opts.perPixel)));
}

/** Brightness class 0 (faint) to 2 (full) from the wind speed. */
export function brightnessClass(speed: number): number {
  const factor = Math.min(1, Math.max(0.25, 0.25 + speed / 2)); // full brightness from 1.5 m/s
  return factor < 0.45 ? 0 : factor < 0.75 ? 1 : 2;
}

const CLASS_ALPHA = [0.3, 0.62, 1];

export function randomInBbox(bbox: Bbox, rnd: () => number = Math.random): [number, number] {
  const [minLon, minLat, maxLon, maxLat] = bbox;
  return [minLon + rnd() * (maxLon - minLon), minLat + rnd() * (maxLat - minLat)];
}

export class ParticleLayer {
  readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly opts = DEFAULT_OPTIONS;
  private lon = new Float64Array(0);
  private lat = new Float64Array(0);
  private age = new Uint16Array(0);
  private life = new Uint16Array(0);
  private cls = new Uint8Array(0);
  private tx = new Float32Array(0);
  private ty = new Float32Array(0);
  private sampler: WindSampler | null = null;
  private spawn: Bbox | null = null;
  private raf: number | undefined;
  private moving = false;
  private dpr = 1;
  private colour = "#ffffff";

  constructor(
    private readonly map: MapLibreMap,
    private readonly bbox: Bbox,
  ) {
    this.canvas = document.createElement("canvas");
    this.canvas.className = "particles";
    this.canvas.setAttribute("aria-hidden", "true");
    const container = map.getContainer();
    // below the map controls and popups, above the WebGL canvas
    container.insertBefore(this.canvas, container.querySelector(".maplibregl-control-container"));
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    this.ctx = ctx;
    map.on("resize", () => this.resize());
    map.on("movestart", () => {
      this.moving = true;
      this.clear();
    });
    map.on("moveend", () => {
      this.moving = false;
      this.reseed();
    });
    this.resize();
  }

  setColour(colour: string): void {
    this.colour = colour;
  }

  /** The sampler is read every frame, so a new hour only needs a new field behind it. */
  setWind(sampler: WindSampler | null): void {
    this.sampler = sampler;
  }

  setVisible(visible: boolean): void {
    this.canvas.style.display = visible ? "" : "none";
    if (visible) this.start();
    else this.stop();
  }

  start(): void {
    if (this.raf !== undefined) return;
    const loop = (): void => {
      this.step();
      this.raf = window.requestAnimationFrame(loop);
    };
    this.raf = window.requestAnimationFrame(loop);
  }

  stop(): void {
    if (this.raf !== undefined) window.cancelAnimationFrame(this.raf);
    this.raf = undefined;
    this.clear();
  }

  private resize(): void {
    const rect = this.map.getContainer().getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(1, Math.round(rect.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(rect.height * this.dpr));
    this.canvas.style.width = `${rect.width}px`;
    this.canvas.style.height = `${rect.height}px`;
    this.reseed();
  }

  /** New particles inside the part of the field that is on screen. */
  reseed(): void {
    const b = this.map.getBounds();
    this.spawn = intersectBbox(this.bbox, [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]);
    let n = 0;
    if (this.spawn) {
      const p0 = this.map.project([this.spawn[0], this.spawn[1]]);
      const p1 = this.map.project([this.spawn[2], this.spawn[3]]);
      n = particleCount(Math.abs(p1.x - p0.x) * Math.abs(p1.y - p0.y), this.opts);
    }
    const t = this.opts.trail;
    this.lon = new Float64Array(n);
    this.lat = new Float64Array(n);
    this.age = new Uint16Array(n);
    this.life = new Uint16Array(n);
    this.cls = new Uint8Array(n);
    this.tx = new Float32Array(n * t);
    this.ty = new Float32Array(n * t);
    for (let i = 0; i < n; i++) this.respawn(i);
    this.clear();
  }

  private respawn(i: number): void {
    if (!this.spawn) return;
    const [lon, lat] = randomInBbox(this.spawn);
    this.lon[i] = lon;
    this.lat[i] = lat;
    this.age[i] = 0;
    this.life[i] = Math.round(this.opts.maxAge * (0.35 + 0.65 * Math.random()));
    const p = this.map.project([lon, lat]);
    const slot = i * this.opts.trail;
    this.tx[slot] = p.x * this.dpr;
    this.ty[slot] = p.y * this.dpr;
  }

  private clear(): void {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  private step(): void {
    const { ctx, opts } = this;
    this.clear();
    const n = this.lon.length;
    if (this.moving || !this.sampler || n === 0) return;
    const t = opts.trail;
    const dpr = this.dpr;
    const k = degreesPerFrame(this.map.getZoom(), opts.speed);
    for (let i = 0; i < n; i++) {
      const age = this.age[i]!;
      const wind = this.sampler(this.lon[i]!, this.lat[i]!);
      if (!wind || age >= this.life[i]!) {
        this.respawn(i);
        continue;
      }
      this.cls[i] = brightnessClass(Math.hypot(wind[0], wind[1]));
      const [lon, lat] = advect(this.lon[i]!, this.lat[i]!, wind[0], wind[1], k);
      this.lon[i] = lon;
      this.lat[i] = lat;
      const p = this.map.project([lon, lat]);
      const slot = i * t + ((age + 1) % t);
      this.tx[slot] = p.x * dpr;
      this.ty[slot] = p.y * dpr;
      this.age[i] = age + 1;
    }
    // trails: segment s = 0 is the newest; one stroke per keeps draw calls few
    ctx.lineWidth = opts.lineWidth * dpr;
    ctx.strokeStyle = this.colour;
    ctx.lineCap = "round";
    for (let c = 0; c < CLASS_ALPHA.length; c++) {
      for (let s = 0; s < t - 1; s++) {
        ctx.globalAlpha = opts.alpha * CLASS_ALPHA[c]! * (1 - s / (t - 1));
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const a = this.age[i]!;
          if (a < s + 1 || this.cls[i] !== c) continue;
          const i1 = i * t + ((a - s) % t);
          const i0 = i * t + ((a - s - 1) % t);
          ctx.moveTo(this.tx[i0]!, this.ty[i0]!);
          ctx.lineTo(this.tx[i1]!, this.ty[i1]!);
        }
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }
}
