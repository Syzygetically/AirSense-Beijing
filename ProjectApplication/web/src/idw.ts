/** Interpolated field on a lon/lat grid, masked to a polygon. */

import type { Geometry, MultiPolygon, Polygon, Position } from "geojson";

export interface Grid {
  minLon: number;
  minLat: number;
  cell: number;
  cols: number;
  rows: number;
}

export interface StationPoint {
  id: string;
  lon: number;
  lat: number;
}

export function makeGrid(bbox: [number, number, number, number], cell = 0.01): Grid {
  const [minLon, minLat, maxLon, maxLat] = bbox;
  return {
    minLon,
    minLat,
    cell,
    cols: Math.ceil((maxLon - minLon) / cell),
    rows: Math.ceil((maxLat - minLat) / cell),
  };
}

/** Longitude/latitude of a cell centre. Row 0 is the northern edge. */
export function cellCentre(grid: Grid, col: number, row: number): [number, number] {
  const lon = grid.minLon + (col + 0.5) * grid.cell;
  const lat = grid.minLat + (grid.rows - row - 0.5) * grid.cell;
  return [lon, lat];
}

function inRing(lon: number, lat: number, ring: Position[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i] as [number, number];
    const [xj, yj] = ring[j] as [number, number];
    const intersects = yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function inPolygon(lon: number, lat: number, polygon: Position[][]): boolean {
  if (polygon.length === 0 || !inRing(lon, lat, polygon[0]!)) return false;
  for (let k = 1; k < polygon.length; k++) if (inRing(lon, lat, polygon[k]!)) return false;
  return true;
}

export function pointInGeometry(lon: number, lat: number, geometry: Geometry): boolean {
  if (geometry.type === "Polygon") return inPolygon(lon, lat, (geometry as Polygon).coordinates);
  if (geometry.type === "MultiPolygon")
    return (geometry as MultiPolygon).coordinates.some((poly) => inPolygon(lon, lat, poly));
  return false;
}

/** 1 for cells whose centre lies inside the geometry, else 0. Computed once per page load. */
export function buildMask(grid: Grid, geometry: Geometry): Uint8Array {
  const mask = new Uint8Array(grid.cols * grid.rows);
  for (let row = 0; row < grid.rows; row++) {
    for (let col = 0; col < grid.cols; col++) {
      const [lon, lat] = cellCentre(grid, col, row);
      mask[row * grid.cols + col] = pointInGeometry(lon, lat, geometry) ? 1 : 0;
    }
  }
  return mask;
}

/** Great-circle-free planar distance in km (adequate across one municipality). */
export function distanceKm(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const kmPerDegLat = 111.32;
  const kmPerDegLon = 111.32 * Math.cos(((lat1 + lat2) / 2) * (Math.PI / 180));
  const dx = (lon2 - lon1) * kmPerDegLon;
  const dy = (lat2 - lat1) * kmPerDegLat;
  return Math.sqrt(dx * dx + dy * dy);
}

export interface IdwWeights {
  grid: Grid;
  stations: StationPoint[];
  /** weights[cell * nStations + s], normalised per cell. */
  weights: Float32Array;
}

/** Interpolated values per cell; NaN where the cell is masked out or no station has a value. */
export function interpolate(pre: IdwWeights, values: (number | undefined)[], mask: Uint8Array): Float32Array {
  const n = pre.stations.length;
  const out = new Float32Array(pre.grid.cols * pre.grid.rows).fill(NaN);
  const valid = values.map((v) => v !== undefined && Number.isFinite(v));
  if (!valid.some(Boolean)) return out;
  for (let cell = 0; cell < out.length; cell++) {
    if (!mask[cell]) continue;
    let num = 0;
    let den = 0;
    for (let s = 0; s < n; s++) {
      if (!valid[s]) continue;
      const w = pre.weights[cell * n + s]!;
      num += w * (values[s] as number);
      den += w;
    }
    out[cell] = den > 0 ? num / den : NaN;
  }
  return out;
}


export function precomputeSmoothWeights(grid: Grid, stations: StationPoint[], sigmaKm = 18, tail = 0.05): IdwWeights {
  const n = stations.length;
  const weights = new Float32Array(grid.cols * grid.rows * n);
  const twoSigma2 = 2 * sigmaKm * sigmaKm;
  for (let row = 0; row < grid.rows; row++) {
    for (let col = 0; col < grid.cols; col++) {
      const cell = row * grid.cols + col;
      const [lon, lat] = cellCentre(grid, col, row);
      let total = 0;
      for (let s = 0; s < n; s++) {
        const st = stations[s]!;
        const d = distanceKm(lon, lat, st.lon, st.lat);
        const w = Math.exp(-(d * d) / twoSigma2) + tail / (1 + (d / sigmaKm) * (d / sigmaKm));
        weights[cell * n + s] = w;
        total += w;
      }
      for (let s = 0; s < n; s++) weights[cell * n + s]! /= total;
    }
  }
  return { grid, stations, weights };
}

/** Bilinear sample of a cell-centred field at a lon/lat; NaN outside the grid or over NaN cells. */
export function sampleBilinear(grid: Grid, data: Float32Array, lon: number, lat: number): number {
  const fx = (lon - grid.minLon) / grid.cell - 0.5;
  const fy = (grid.minLat + grid.rows * grid.cell - lat) / grid.cell - 0.5; // row 0 is the northern edge
  if (fx < 0 || fy < 0 || fx > grid.cols - 1 || fy > grid.rows - 1) return NaN;
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(grid.cols - 1, x0 + 1);
  const y1 = Math.min(grid.rows - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const v00 = data[y0 * grid.cols + x0]!;
  const v10 = data[y0 * grid.cols + x1]!;
  const v01 = data[y1 * grid.cols + x0]!;
  const v11 = data[y1 * grid.cols + x1]!;
  const top = v00 + tx * (v10 - v00);
  const bottom = v01 + tx * (v11 - v01);
  return top + ty * (bottom - top);
}
