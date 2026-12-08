/** Map sources and layers: boundary, districts, the interpolated
 * colour field, stations, wind arrows, popups. */

import maplibregl from "maplibre-gl";
import type { Map as MapLibreMap, CanvasSource, GeoJSONSource, MapMouseEvent } from "maplibre-gl";
import type { Feature, FeatureCollection, Geometry, Point } from "geojson";

import { categoryForAqi } from "./aqi";
import {
  buildMask,
  interpolate,
  makeGrid,
  precomputeSmoothWeights,
  sampleBilinear,
  type Grid,
  type IdwWeights,
  type StationPoint,
} from "./idw";
import { clockOf, dayOf, num, type Pm25Source } from "./live";
import { colourFor, rgbCss, type Palette } from "./palettes";
import { MODEL_LEADS, type HourRecord, type ModelLayer, type StationHour, type StationInfo, type Variable } from "./types";
import { arrowProps } from "./wind";

export const LAYER_IDS = {
  boundaryLine: "boundary-line",
  districtLine: "district-line",
  districtLabel: "district-label",
  heat: "heat",
  stations: "stations",
  stationLabels: "station-labels",
  arrows: "wind-arrows",
  calm: "wind-calm",
} as const;

export function bboxOf(geometry: Geometry): [number, number, number, number] {
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
  const visit = (coords: unknown): void => {
    if (!Array.isArray(coords)) return;
    if (coords.length >= 2 && typeof coords[0] === "number" && typeof coords[1] === "number") {
      const lon = coords[0] as number;
      const lat = coords[1] as number;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
      return;
    }
    for (const c of coords) visit(c);
  };
  if ("coordinates" in geometry) visit(geometry.coordinates);
  return [minLon, minLat, maxLon, maxLat];
}

/** The value of a variable at one station-hour */
export function valueOf(hour: StationHour | undefined, variable: Variable): number | undefined {
  if (!hour) return undefined;
  if (variable === "wind") {
    const speed = num(hour.wspm);
    if (speed !== undefined) return speed;
    const u = num(hour.u);
    const v = num(hour.v);
    return u !== undefined && v !== undefined ? Math.hypot(u, v) : undefined;
  }
  return num(hour[variable]);
}

/** The colour field, drawn only inside the municipal boundary: the 12
 * stations, all in Beijing, say nothing about the land around it. */
export class HeatLayer {
  readonly grid: Grid;
  /** 1 inside the municipal boundary, 0 outside; the field is defined only where it is 1. */
  readonly inside: Uint8Array;
  private readonly pre: IdwWeights;
  private readonly canvas: HTMLCanvasElement;
  private readonly image: ImageData;
  private uField: Float32Array | null = null;
  private vField: Float32Array | null = null;
  palette: Palette = "smooth";
  opacity = 0.8;

  constructor(
    private readonly map: MapLibreMap,
    boundary: Geometry,
    private readonly stations: StationInfo[],
  ) {
    const points: StationPoint[] = stations.map((s) => ({ id: s.station, lon: s.lon, lat: s.lat }));
    this.grid = makeGrid(bboxOf(boundary), 0.01);
    this.inside = buildMask(this.grid, boundary);
    this.pre = precomputeSmoothWeights(this.grid, points);
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.grid.cols;
    this.canvas.height = this.grid.rows;
    this.image = new ImageData(this.grid.cols, this.grid.rows);
  }

  /** Grid bbox [minLon, minLat, maxLon, maxLat]. */
  get bbox(): [number, number, number, number] {
    const { grid } = this;
    return [grid.minLon, grid.minLat, grid.minLon + grid.cols * grid.cell, grid.minLat + grid.rows * grid.cell];
  }

  /** Add the source and layer below `beforeId` */
  addTo(beforeId?: string): void {
    if (this.map.getSource("heat")) return;
    const [minLon, minLat, maxLon, maxLat] = this.bbox;
    this.map.addSource("heat", {
      type: "canvas",
      canvas: this.canvas,
      animate: true,
      coordinates: [[minLon, maxLat], [maxLon, maxLat], [maxLon, minLat], [minLon, minLat]],
    });
    this.map.addLayer(
      { id: LAYER_IDS.heat, type: "raster", source: "heat", paint: { "raster-opacity": this.opacity, "raster-resampling": "linear", "raster-fade-duration": 0 } },
      beforeId,
    );
  }

  setOpacity(opacity: number): void {
    this.opacity = opacity;
    if (!this.map.getLayer(LAYER_IDS.heat)) return;
    this.map.setPaintProperty(LAYER_IDS.heat, "raster-opacity", opacity);
  }

  update(hour: HourRecord | undefined, variable: Variable): void {
    const values = this.stations.map((s) => valueOf(hour?.stations[s.station], variable));
    const field = interpolate(this.pre, values, this.inside);
    this.uField = interpolate(this.pre, this.stations.map((s) => num(hour?.stations[s.station]?.u)), this.inside);
    this.vField = interpolate(this.pre, this.stations.map((s) => num(hour?.stations[s.station]?.v)), this.inside);
    const px = this.image.data;
    for (let cell = 0; cell < field.length; cell++) {
      const v = field[cell]!;
      const o = cell * 4;
      if (!Number.isFinite(v)) {
        px[o + 3] = 0;
        continue;
      }
      const [r, g, b] = colourFor(variable, v, this.palette);
      px[o] = r;
      px[o + 1] = g;
      px[o + 2] = b;
      px[o + 3] = 255;
    }
    this.canvas.getContext("2d")?.putImageData(this.image, 0, 0);
  }

  /** Interpolated wind  at a point for the particle layer; null where the field is undefined */
  sampleUV(lon: number, lat: number): [number, number] | null {
    if (!this.uField || !this.vField) return null;
    const u = sampleBilinear(this.grid, this.uField, lon, lat);
    const v = sampleBilinear(this.grid, this.vField, lon, lat);
    return Number.isFinite(u) && Number.isFinite(v) ? [u, v] : null;
  }

  /** The canvas source re-reads pixels every frame; pause when the field is hidden. */
  setPlaying(playing: boolean): void {
    const src = this.map.getSource("heat") as CanvasSource | undefined;
    if (src && "play" in src) (playing ? src.play : src.pause).call(src);
  }
}

export function addBoundaryLayers(map: MapLibreMap, boundary: FeatureCollection, districts: FeatureCollection): void {
  if (map.getSource("boundary")) return;
  map.addSource("boundary", { type: "geojson", data: boundary });
  map.addSource("districts", { type: "geojson", data: districts });
  map.addLayer({ id: LAYER_IDS.districtLine, type: "line", source: "districts", paint: { "line-color": "#6b7a86", "line-width": 0.8, "line-dasharray": [2, 2] } });
  map.addLayer({
    id: LAYER_IDS.districtLabel,
    type: "symbol",
    source: "districts",
    layout: { "text-field": ["coalesce", ["get", "name_en"], ["get", "name"]], "text-size": 10, "text-font": ["Noto Sans Regular"] },
    paint: { "text-color": "#4a5560", "text-halo-color": "#ffffff", "text-halo-width": 1 },
    minzoom: 7,
  });
  map.addLayer({ id: LAYER_IDS.boundaryLine, type: "line", source: "boundary", paint: { "line-color": "#1a2530", "line-width": 1.6 } });
}

function arrowImage(size = 56, fill = "#1a2530", stroke = "#ffffff"): ImageData {
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  ctx.translate(size / 2, size / 2);
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2.5;
  ctx.beginPath(); // arrow pointing up (north); icon-rotate turns it to the downwind bearing
  ctx.moveTo(0, -size * 0.42);
  ctx.lineTo(size * 0.22, size * 0.05);
  ctx.lineTo(size * 0.08, size * 0.05);
  ctx.lineTo(size * 0.08, size * 0.42);
  ctx.lineTo(-size * 0.08, size * 0.42);
  ctx.lineTo(-size * 0.08, size * 0.05);
  ctx.lineTo(-size * 0.22, size * 0.05);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  return ctx.getImageData(0, 0, size, size);
}

export function stationFeatures(stations: StationInfo[], hour: HourRecord | undefined, variable: Variable, palette: Palette): FeatureCollection<Point> {
  return {
    type: "FeatureCollection",
    features: stations.map((s) => {
      const value = valueOf(hour?.stations[s.station], variable);
      const colour = value === undefined ? "#bbbbbb" : rgbCss(colourFor(variable, value, palette));
      const label = value === undefined ? "–" : variable === "wind" || variable === "temp" ? value.toFixed(1) : Math.round(value).toString();
      return {
        type: "Feature",
        properties: { station: s.station, name_zh: s.name_zh, value: value ?? null, colour, label },
        geometry: { type: "Point", coordinates: [s.lon, s.lat] },
      };
    }),
  };
}

export function arrowFeatures(stations: StationInfo[], hour: HourRecord | undefined): FeatureCollection<Point> {
  const features: Feature<Point>[] = [];
  for (const s of stations) {
    const h = hour?.stations[s.station];
    const props = arrowProps(s.station, h?.u, h?.v);
    if (!props) continue;
    features.push({ type: "Feature", properties: { ...props }, geometry: { type: "Point", coordinates: [s.lon, s.lat] } });
  }
  return { type: "FeatureCollection", features };
}

const ARROW_IMAGE = "airsense-arrow"; 
const ARROW_IMAGE_LIGHT = "airsense-arrow-light";

export function addStationLayers(map: MapLibreMap): void {
  if (map.getSource("stations")) return; 
  if (!map.hasImage(ARROW_IMAGE)) map.addImage(ARROW_IMAGE, arrowImage(), { pixelRatio: 2 });
  if (!map.hasImage(ARROW_IMAGE_LIGHT)) map.addImage(ARROW_IMAGE_LIGHT, arrowImage(56, "#f2f5f7", "#101418"), { pixelRatio: 2 });
  map.addSource("stations", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addSource("arrows", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addLayer({
    id: LAYER_IDS.arrows,
    type: "symbol",
    source: "arrows",
    filter: ["==", ["get", "calm"], false],
    layout: {
      "icon-image": ARROW_IMAGE,
      "icon-rotate": ["get", "bearing"],
      "icon-rotation-alignment": "map",
      "icon-size": ["interpolate", ["linear"], ["get", "speed"], 0.5, 0.7, 4, 1.2, 10, 1.7],
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      "icon-anchor": "bottom",
      "icon-offset": [0, -16],
    },
  });
  map.addLayer({
    id: LAYER_IDS.calm,
    type: "circle",
    source: "arrows",
    filter: ["==", ["get", "calm"], true],
    paint: { "circle-radius": 3, "circle-color": "#1a2530", "circle-opacity": 0.6, "circle-translate": [0, -14] },
  });
  map.addLayer({
    id: LAYER_IDS.stations,
    type: "circle",
    source: "stations",
    paint: { "circle-radius": 7, "circle-color": ["get", "colour"], "circle-stroke-color": "#1a2530", "circle-stroke-width": 1.2 },
  });
  map.addLayer({
    id: LAYER_IDS.stationLabels,
    type: "symbol",
    source: "stations",
    layout: { "text-field": ["get", "label"], "text-size": 10, "text-offset": [0, 1.2], "text-font": ["Noto Sans Regular"], "text-allow-overlap": true },
    paint: { "text-color": "#1a2530", "text-halo-color": "#ffffff", "text-halo-width": 1 },
  });
}

/** Recolour outlines, labels and arrows for a dark or a light basemap. */
export function applyMapTheme(map: MapLibreMap, dark: boolean): void {
  const ink = dark ? "#eef2f5" : "#1a2530";
  const halo = dark ? "#0f1419" : "#ffffff";
  const set = (layer: string, prop: string, value: unknown): void => {
    if (map.getLayer(layer)) map.setPaintProperty(layer, prop, value);
  };
  set(LAYER_IDS.boundaryLine, "line-color", ink);
  set(LAYER_IDS.districtLine, "line-color", dark ? "#aab6c0" : "#6b7a86");
  set(LAYER_IDS.districtLabel, "text-color", dark ? "#d7dee5" : "#4a5560");
  set(LAYER_IDS.districtLabel, "text-halo-color", halo);
  set(LAYER_IDS.stations, "circle-stroke-color", ink);
  set(LAYER_IDS.stationLabels, "text-color", ink);
  set(LAYER_IDS.stationLabels, "text-halo-color", halo);
  set(LAYER_IDS.calm, "circle-color", ink);
  if (map.getLayer(LAYER_IDS.arrows)) map.setLayoutProperty(LAYER_IDS.arrows, "icon-image", dark ? ARROW_IMAGE_LIGHT : ARROW_IMAGE);
}

export function updateStationLayers(map: MapLibreMap, stations: StationInfo[], hour: HourRecord | undefined, variable: Variable, palette: Palette): void {
  (map.getSource("stations") as GeoJSONSource | undefined)?.setData(stationFeatures(stations, hour, variable, palette));
  (map.getSource("arrows") as GeoJSONSource | undefined)?.setData(arrowFeatures(stations, hour));
}

function fmt(v: number | null | undefined, digits = 0): string {
  return typeof v !== "number" || !Number.isFinite(v) ? "–" : v.toFixed(digits);
}

/** Row label of a day-file forecast layer (History only): the forecast
 * for the displayed hour made that many hours earlier. */
function modelRow(key: ModelLayer): string {
  return `Forecast from ${MODEL_LEADS[key]} h earlier`;
}

/** What a popup shows besides the station: the hour's values and how to label them. */
export interface PopupContext {
  hour: HourRecord | undefined;
  /** the hour as the reader should see it (for example "Thu 3 Dec 14:00 Beijing") */
  time: string;
  live?: boolean;
  inSample?: boolean;
  /** live mode: hours after now (0 is the current hour) */
  lead?: number;
  /** live mode: what the PM2.5 slot of the hour holds */
  pm25Source?: Pm25Source;
  /** live mode: true when the current values are the stations' measurements, not the CAMS field */
  measured?: boolean;
  /** live mode: warnings for one station (from live.ts) */
  notesFor?: (hour: StationHour | undefined) => string[];
  /** notes for every station outside live mode */
  notes?: string[];
}

export function popupHtml(info: StationInfo, hour: StationHour | undefined, ctx: Omit<PopupContext, "hour">): string {
  const live = ctx.live === true;
  const lead = live ? (ctx.lead ?? 0) : 0;
  const ahead = live && lead > 0;
  const cat = typeof hour?.aqi === "number" ? categoryForAqi(hour.aqi) : undefined;
  const pill = cat ? `<span class="cat-pill" style="background:${cat.colour};color:${cat.level <= 2 ? "#1a2530" : "#fff"}">${cat.zh} · ${cat.en}</span>` : "no AQI";
  const wind = typeof hour?.u === "number" && typeof hour?.v === "number" ? `${fmt(Math.sqrt(hour.u * hour.u + hour.v * hour.v), 1)} m/s${hour.calm ? " (calm)" : ""}` : "–";
  let pm25Rows: string;
  if (live && !ahead) {
    pm25Rows = `
      <tr><td>${ctx.measured ? "PM2.5 measured" : "PM2.5 (CAMS model field)"}</td><td><b>${fmt(hour?.pm25)}</b> µg/m³</td></tr>`;
  } else if (!ahead) {
    pm25Rows = `
      <tr><td>PM2.5 measured</td><td><b>${fmt(hour?.pm25)}</b> µg/m³</td></tr>
      <tr><td>${modelRow("est_a")}</td><td>${fmt(hour?.est_a)} µg/m³</td></tr>
      <tr><td>${modelRow("est_b")}</td><td>${fmt(hour?.est_b)} µg/m³</td></tr>`;
  } else if (ctx.pm25Source === "model") {
    pm25Rows = `
      <tr><td>PM2.5 forecast</td><td><b>${fmt(hour?.pm25)}</b> µg/m³</td></tr>
      <tr><td>PM2.5 · CAMS forecast</td><td>${fmt(hour?.pm25_cams)} µg/m³</td></tr>`;
  } else {
    pm25Rows = `<tr><td>PM2.5 · CAMS forecast</td><td><b>${fmt(hour?.pm25)}</b> µg/m³</td></tr>`;
  }
  const notes = live ? (ctx.notesFor?.(hour) ?? []) : [...(ctx.notes ?? [])];
  if (ctx.inSample) notes.push("training period: the model saw this hour, so its forecasts look better than in use");
  if (hour?.imputed) notes.push("station weather partly imputed this hour");
  if (!info.verified) notes.push("coordinates unverified");
  // a measured value carries the time of its reading, which can be an hour or two before the hour shown
  const read = live && !ahead && ctx.measured && hour?.measured_at;
  const time = read ? `${dayOf(read)} ${clockOf(read)} Beijing, measured` : ctx.time;
  return `
    <h3>${info.station} <span class="zh">${info.name_zh}</span></h3>
    <div>${time}${ahead ? ` · +${lead} h` : ""} · AQI ${fmt(hour?.aqi)} ${pill}${hour?.primary ? ` · primary ${hour.primary}` : ""}</div>
    <table>${pm25Rows}
      <tr><td>PM10 / O₃ / NO₂</td><td>${fmt(hour?.pm10)} / ${fmt(hour?.o3)} / ${fmt(hour?.no2)}</td></tr>
      <tr><td>SO₂ / CO</td><td>${fmt(hour?.so2)} / ${fmt(hour?.co)} µg/m³</td></tr>
      <tr><td>Temperature</td><td>${fmt(hour?.temp, 1)} °C</td></tr>
      <tr><td>Wind</td><td>${wind}</td></tr>
    </table>
    ${notes.map((n) => `<div class="note">${n}</div>`).join("")}`;
}

/** Redraws the open popup from the current hour, so it never shows the values of an hour or mode left behind. */
export interface PopupControl {
  refresh(): void;
}


export function installPopups(map: MapLibreMap, stations: StationInfo[], current: () => PopupContext): PopupControl {
  const body = document.createElement("div");
  const popup = new maplibregl.Popup({ closeButton: true, closeOnClick: false, focusAfterOpen: false, maxWidth: "300px" }).setDOMContent(body);
  let open: StationInfo | undefined;
  let shown = "";
  const draw = (info: StationInfo): void => {
    const { hour, ...ctx } = current();
    const html = popupHtml(info, hour?.stations[info.station], ctx);
    if (html === shown) return;
    shown = html;
    body.innerHTML = html;
    if (popup.isOpen()) popup.setLngLat(popup.getLngLat()); // the size may have changed
  };
  map.on("click", LAYER_IDS.stations, (e: MapMouseEvent) => {
    const f = map.queryRenderedFeatures(e.point, { layers: [LAYER_IDS.stations] })[0];
    const id = f?.properties?.station as string | undefined;
    const info = stations.find((s) => s.station === id);
    if (!info) return;
    popup.setLngLat([info.lon, info.lat]);
    if (!popup.isOpen()) popup.addTo(map);
    open = info;
    shown = "";
    draw(info);
  });
  map.on("click", (e: MapMouseEvent) => {
    if (!popup.isOpen()) return;
    const onStation = map.getLayer(LAYER_IDS.stations) && map.queryRenderedFeatures(e.point, { layers: [LAYER_IDS.stations] }).length > 0;
    if (!onStation) popup.remove();
  });
  popup.on("close", () => {
    open = undefined;
    shown = "";
  });
  map.on("mouseenter", LAYER_IDS.stations, () => (map.getCanvas().style.cursor = "pointer"));
  map.on("mouseleave", LAYER_IDS.stations, () => (map.getCanvas().style.cursor = ""));
  return {
    refresh: () => {
      if (open && popup.isOpen()) draw(open);
    },
  };
}
