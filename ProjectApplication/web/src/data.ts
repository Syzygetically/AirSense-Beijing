/** Loading and caching of the static data files. */

import type { DayFile, Meta, StationInfo } from "./types";

export const DATA_BASE = "./data";
/** The test year's meta.json and day files (`airsense backtest`). */
export const TEST_BASE = `${DATA_BASE}/test`;

async function getJson<T>(path: string): Promise<T> {
  // normal HTTP caching: the host's headers decide when to revalidate, so a new export reaches returning visitors
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

export function loadMeta(base = DATA_BASE): Promise<Meta> {
  return getJson<Meta>(`${base}/meta.json`);
}

export function loadStations(): Promise<StationInfo[]> {
  return getJson<StationInfo[]>(`${DATA_BASE}/stations.json`);
}

export function loadBoundary(): Promise<GeoJSON.FeatureCollection> {
  return getJson<GeoJSON.FeatureCollection>(`${DATA_BASE}/beijing_boundary.geojson`);
}

export function loadDistricts(): Promise<GeoJSON.FeatureCollection> {
  return getJson<GeoJSON.FeatureCollection>(`${DATA_BASE}/districts.geojson`);
}


export class DayCache {
  private readonly cache = new Map<string, Promise<DayFile | null>>();
  constructor(
    private readonly base = DATA_BASE,
    private readonly limit = 40,
  ) {}

  get(date: string): Promise<DayFile | null> {
    let entry = this.cache.get(date);
    if (!entry) {
      entry = getJson<DayFile>(`${this.base}/days/${date}.json`).catch(() => null);
      this.cache.set(date, entry);
      if (this.cache.size > this.limit) {
        const oldest = this.cache.keys().next().value;
        if (oldest !== undefined) this.cache.delete(oldest);
      }
    }
    return entry;
  }

  prefetch(date: string): void {
    void this.get(date);
  }
}

export function shiftDate(date: string, days: number): string {
  const d = new Date(`${date}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return date; // a cleared date field: toISOString would throw
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}
