/** Live mode: /now and /forecast as positions of the time bar, their
 * playback, and the texts saying where each value comes from. */

import { categoryForAqi, iaqiPm25 } from "./aqi";
import type { ForecastHour, ForecastResponse, ForecastStation, HourRecord, NowRecord, StationHour } from "./types";

/** Longest lead time of the stacked models, in hours. */
export const MAX_LEAD_H = 24;


export type Pm25Source = "now" | "model" | "cams_forecast";

export interface LiveFrame {
  /** whole hours after now; 0 is the /now record */
  lead: number;
  /** the hour in the day-file shape, so the map draws it like any other hour */
  record: HourRecord;
  pm25Source: Pm25Source;
}

const HOUR_MS = 3_600_000;

/** `x` if it is a finite number, else undefined. */
export function num(x: unknown): number | undefined {
  return typeof x === "number" && Number.isFinite(x) ? x : undefined;
}


export function forecastStation(item: ForecastStation, model: boolean): StationHour {
  const f = model ? (item.forecast ?? undefined) : undefined;
  return {
    pm25: model ? num(f?.pm25) : num(item.pm25_cams),
    pm10: num(f?.pm10),
    so2: num(f?.so2),
    no2: num(f?.no2),
    co: num(f?.co),
    o3: num(f?.o3),
    aqi: num(f?.aqi),
    cat: num(f?.cat),
    primary: typeof f?.primary === "string" && f.primary ? f.primary : undefined,
    u: num(item.u),
    v: num(item.v),
    wspm: num(item.wspm),
    calm: typeof item.calm === "boolean" ? item.calm : undefined,
    temp: num(item.temp),
    pm25_cams: model ? num(item.pm25_cams) : undefined,
  };
}

/** True when at least one station of the response carries a forecast from the stacked models. */
export function hasModelForecast(forecast: ForecastResponse | null | undefined): boolean {
  return !!forecast?.hours.some((hour) => Object.values(hour.stations).some((s) => num(s.forecast?.pm25) !== undefined));
}

/** The live bar's frames: now, then each consecutive forecast hour to
 * 24 h; only now if the forecast answers for another hour. */
export function liveFrames(now: NowRecord, forecast?: ForecastResponse | null): LiveFrame[] {
  const frames: LiveFrame[] = [{ lead: 0, record: now, pm25Source: "now" }];
  const start = Date.parse(now.t);
  if (!forecast || !Number.isFinite(start) || Date.parse(forecast.now) !== start) return frames;
  const model = hasModelForecast(forecast);
  const byLead = new Map<number, ForecastHour>();
  for (const hour of forecast.hours) {
    const lead = (Date.parse(hour.t) - start) / HOUR_MS;
    if (Number.isInteger(lead) && lead >= 1 && lead <= MAX_LEAD_H && !byLead.has(lead)) byLead.set(lead, hour);
  }
  for (let lead = 1; lead <= MAX_LEAD_H; lead++) {
    const hour = byLead.get(lead);
    if (!hour) break;
    const stations: Record<string, StationHour> = {};
    for (const [name, item] of Object.entries(hour.stations)) stations[name] = forecastStation(item, model);
    frames.push({ lead, record: { t: hour.t, stations }, pm25Source: model ? "model" : "cams_forecast" });
  }
  return frames;
}

const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] as const;


export function clockOf(t: string): string {
  return t.slice(11, 16);
}

function dateParts(t: string): { weekday: string; day: number; month: string; year: number } | undefined {
  const year = Number(t.slice(0, 4));
  const month = Number(t.slice(5, 7));
  const day = Number(t.slice(8, 10));
  const stamp = Date.UTC(year, month - 1, day);
  const name = MONTHS[month - 1];
  if (!Number.isFinite(stamp) || !name || !day) return undefined;
  return { weekday: WEEKDAYS[new Date(stamp).getUTCDay()] ?? "", day, month: name, year };
}

/** "Thu 3 Dec" from the date part of the time string (Beijing date). */
export function dayOf(t: string): string {
  const p = dateParts(t);
  return p ? `${p.weekday} ${p.day} ${p.month}` : t.slice(0, 10);
}

export function longDayOf(t: string): string {
  const p = dateParts(t);
  return p ? `${p.weekday} ${p.day} ${p.month} ${p.year}` : t.slice(0, 10);
}

/** "06:41:13": Beijing time (UTC+8, no daylight saving) at an instant, for the clock of the live badge. */
export function beijingClock(nowMs: number): string {
  return new Date(nowMs + 8 * HOUR_MS).toISOString().slice(11, 19);
}

/** Fresh live data, data the backend could not refresh (or that has grown old in an open tab), or the frozen
 * capture of the demo server. Only fresh data is called "now". */
export type DataState = "fresh" | "stale" | "frozen";

/** Live data older than this is labelled stale: the backend moves to the next hour within minutes. */
export const STALE_AFTER_MS = 2 * HOUR_MS;

export function dataState(now: NowRecord, nowMs: number): DataState {
  if (now.provenance?.fixture) return "frozen";
  if (now.provenance?.stale) return "stale";
  const start = Date.parse(now.t);
  return Number.isFinite(start) && nowMs - start > STALE_AFTER_MS ? "stale" : "fresh";
}

/** True when the current values are the stations' measurements, false when the CAMS field stands in for them. */
export function isMeasured(now: NowRecord): boolean {
  return !!now.provenance?.measurements;
}

export function readingClock(now: NowRecord): string {
  const stamps = Object.values(now.stations).flatMap((s) => (s.measured_at ? [s.measured_at] : []));
  const clocks = [...new Set(stamps)].sort((a, b) => Date.parse(a) - Date.parse(b)).map(clockOf);
  const first = clocks[0];
  const last = clocks[clocks.length - 1];
  if (first === undefined || last === undefined) return clockOf(now.t);
  return first === last ? first : `${first}–${last}`;
}

/** The name of the first position: "Now" for fresh data, "Start" for stale data or the frozen capture. */
export function startWord(state: DataState): "Now" | "Start" {
  return state === "fresh" ? "Now" : "Start";
}

export function leadLabel(frame: LiveFrame, state: DataState = "fresh"): string {
  const clock = clockOf(frame.record.t);
  if (frame.lead > 0) return `+${frame.lead} h · ${clock}`;
  return `${startWord(state)} ${clock}`;
}

/** What a screen reader says for the position of the live bar. */
export function spokenPosition(frame: LiveFrame, state: DataState = "fresh"): string {
  const when = `${clockOf(frame.record.t)} Beijing time, ${dayOf(frame.record.t)}`;
  if (frame.lead === 0) return `${state === "fresh" ? "now" : "start"}, ${when}`;
  return `${frame.lead} ${frame.lead === 1 ? "hour" : "hours"} ahead, ${when}`;
}

/** Tick marks under the live bar, every three hours up to the last position. */
export function leadTicks(last: number, state: DataState = "fresh"): { lead: number; text: string }[] {
  const ticks: { lead: number; text: string }[] = [];
  for (let lead = 0; lead <= last; lead += 3) ticks.push({ lead, text: lead === 0 ? startWord(state) : `+${lead}` });
  return ticks;
}

/** Everything the live texts depend on, for the position on screen. */
export interface LiveFacts {
  now: NowRecord;
  frame: LiveFrame;
  /** index of the last position of the bar (0 when only the current hour is loaded) */
  last: number;
  /** true when the /forecast request failed or answered for another hour */
  forecastMissing: boolean;
  state: DataState;
}

function airSource(f: LiveFacts): string {
  return f.now.provenance?.air_quality?.source?.split(" ")[0] || "the air-quality model";
}

/** "GFS" from "gfs_seamless via the Open-Meteo Forecast API"; other models keep their name. */
export function weatherName(source: string | undefined): string {
  if (!source) return "weather model";
  return /^gfs/i.test(source) ? "GFS" : (source.split(" via ")[0] ?? source);
}

/** Main and sub label of a layer button in live mode, for the position of the bar. Sub-labels stay short: long ones
 * are cut with an ellipsis. */
export function liveLayerLabel(name: "pm25" | "aqi" | "temp" | "wind", frame: LiveFrame | undefined, now: NowRecord | undefined): [string, string] {
  const lead = frame?.lead ?? 0;
  const model = frame?.pm25Source === "model";
  const measured = now !== undefined && isMeasured(now);
  const wx = weatherName(now?.provenance?.weather?.source);
  switch (name) {
    case "pm25":
      if (lead === 0) return measured ? ["PM2.5", "measured"] : ["PM2.5 · CAMS", "not measured"];
      return model ? ["PM2.5 · forecast", `+${lead} h`] : ["PM2.5 · CAMS", `forecast, +${lead} h`];
    case "aqi":
      if (lead === 0) return measured ? ["AQI", "from measurements"] : ["AQI", "from CAMS"];
      return model ? ["AQI", "from forecast"] : ["AQI", "no model"];
    case "temp":
      return ["Temperature", `${wx} forecast, °C`];
    case "wind":
      return ["Wind speed", `${wx} forecast, m/s`];
  }
}

function hasValues(frame: LiveFrame): boolean {
  return Object.values(frame.record.stations).some((s) => num(s.pm25) !== undefined);
}

/** The banner of live mode: warnings only (stale data, the frozen capture, an hour the model left empty). Where the
 * values come from is said by the card, the table, the strip's note and the popups. */
export function liveBanner(f: LiveFacts): string {
  const since = `${dayOf(f.now.t)} ${clockOf(f.now.t)} Beijing time`;
  const parts: string[] = [];
  if (f.state === "frozen") parts.push(`Frozen capture of ${since} (demo data, not live).`);
  else if (f.state === "stale") parts.push(`Stale: the live data could not be refreshed; these values are from ${since}.`);
  if (f.frame.lead > 0 && f.frame.pm25Source === "model" && !hasValues(f.frame)) parts.push("The model gave no forecast for this hour.");
  return parts.join(" ");
}

/** The notes under a station popup in live mode: a warning for stale data or the frozen capture, and why a value is
 * missing; `s` is the station's slot of the hour shown. */
export function popupNotes(f: LiveFacts, s?: StationHour): string[] {
  const notes: string[] = [];
  if (f.state === "frozen") notes.push(`frozen capture of ${dayOf(f.now.t)} ${clockOf(f.now.t)} (demo data, not live)`);
  else if (f.state === "stale") notes.push(`stale data of ${dayOf(f.now.t)} ${clockOf(f.now.t)}: the live data could not be refreshed`);
  const measured = isMeasured(f.now);
  if (f.frame.lead === 0) {
    if (measured && s && !s.measured_at) notes.push("no recent measurement at this station");
  } else if (f.frame.pm25Source === "model" && s && num(s.pm25) === undefined) {
    notes.push(measured ? "no forecast at this station: it has no recent measurement" : "the model gave no forecast for this station");
  }
  return notes;
}

/** The city at one hour: the stations' median AQI and PM2.5, the worst
 * station, and the AQI category (else that of the PM2.5 sub-index). */
export interface CityValues {
  aqi?: number;
  pm25?: number;
  level?: number;
  /** a station with the highest AQI, and how many share it (at Now the CAMS field gives one value per grid cell of
   * about 45 km, so the urban stations often tie) */
  worst?: { station: string; aqi: number; count: number };
}

function median(values: number[]): number | undefined {
  if (values.length === 0) return undefined;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export function cityValues(record: HourRecord): CityValues {
  const rows = Object.entries(record.stations);
  const aqiRows = rows.flatMap(([station, s]) => {
    const aqi = num(s.aqi);
    return aqi === undefined ? [] : [{ station, aqi }];
  });
  const middleAqi = median(aqiRows.map((r) => r.aqi));
  const middlePm25 = median(rows.flatMap(([, s]) => (num(s.pm25) === undefined ? [] : [s.pm25 as number])));
  const aqi = middleAqi === undefined ? undefined : Math.round(middleAqi);
  const pm25 = middlePm25 === undefined ? undefined : Math.round(middlePm25);
  const level = aqi !== undefined ? categoryForAqi(aqi)?.level : pm25 !== undefined ? categoryForAqi(iaqiPm25(pm25))?.level : undefined;
  const top = aqiRows.reduce<{ station: string; aqi: number } | undefined>((best, r) => (!best || r.aqi > best.aqi ? r : best), undefined);
  const count = top ? aqiRows.filter((r) => r.aqi === top.aqi).length : 0;
  return { aqi, pm25, level, worst: top ? { station: top.station, aqi: Math.round(top.aqi), count } : undefined };
}

/** The six pollutants of the live table, in order, with their names. */
export const POLLUTANTS = [
  ["pm25", "PM2.5"],
  ["pm10", "PM10"],
  ["so2", "SO₂"],
  ["no2", "NO₂"],
  ["co", "CO"],
  ["o3", "O₃"],
] as const;
export type Pollutant = (typeof POLLUTANTS)[number][0];
export type PollutantValues = Partial<Record<Pollutant, number>>;

export function cityPollutants(record: HourRecord): PollutantValues {
  const out: PollutantValues = {};
  for (const [key] of POLLUTANTS) {
    const middle = median(Object.values(record.stations).flatMap((s) => (num(s[key]) === undefined ? [] : [s[key] as number])));
    if (middle !== undefined) out[key] = middle;
  }
  return out;
}

/** One forecast hour of the Next 24 hours strip. */
export interface OutlookCell extends CityValues {
  lead: number;
  t: string;
  source: Pm25Source;
}

/** The forecast positions of the bar (after now) as city values, in order. */
export function outlookCells(frames: LiveFrame[]): OutlookCell[] {
  return frames.filter((f) => f.lead > 0).map((f) => ({ lead: f.lead, t: f.record.t, source: f.pm25Source, ...cityValues(f.record) }));
}

/** The forecast hour with the highest city AQI, or with the highest PM2.5 when the hours carry no AQI. */
export function worstHour(cells: OutlookCell[]): OutlookCell | undefined {
  const key = cells.some((c) => c.aqi !== undefined) ? "aqi" : "pm25";
  return cells.reduce<OutlookCell | undefined>((best, c) => {
    const v = c[key];
    return v !== undefined && (best === undefined || v > (best[key] as number)) ? c : best;
  }, undefined);
}

/** The line under the strip: only when the forecast of the next hours could not be loaded. */
export function outlookNote(f: LiveFacts): string {
  return f.last === 0 && f.forecastMissing ? "The forecast of the next hours could not be loaded." : "";
}

/** The mode badge at the top of the map. It changes with the mode and the kind of hour on screen, not with every
 * step of the bar, so a screen reader announces it only when that changes. */
export interface BadgeContent {
  title: string;
  detail: string;
  pulse: boolean;
  /** show the ticking Beijing clock: live data, fresh or stale, never the frozen capture */
  clock: boolean;
}

export function badgeContent(f: LiveFacts | null): BadgeContent {
  if (!f) return { title: "History", detail: "2013–2017 record", pulse: false, clock: false };
  const since = `${dayOf(f.now.t)} ${clockOf(f.now.t)}`;
  if (f.state === "frozen") return { title: "Snapshot", detail: `frozen capture · ${since}`, pulse: false, clock: false };
  if (f.state === "stale") return { title: "Live", detail: `stale · data of ${since}`, pulse: false, clock: true };
  if (f.frame.lead === 0) {
    const what = isMeasured(f.now) ? "measured at the stations" : f.last > 0 ? "model data, not measured" : "not measured";
    return { title: "Live", detail: `${f.last > 0 ? "now" : "this hour only"} · ${what}`, pulse: true, clock: true };
  }
  return { title: "Live", detail: f.frame.pm25Source === "model" ? "model forecast" : `${airSource(f)} forecast`, pulse: true, clock: true };
}

/** A failed request: the status and the server's explanation when it gave one. */
export class HttpError extends Error {
  constructor(
    readonly status: number,
    readonly detail: string,
    readonly path: string,
  ) {
    super(`${path}: HTTP ${status}${detail ? `: ${detail}` : ""}`);
    this.name = "HttpError";
  }
}

export type GetJson = <T>(path: string) => Promise<T>;

/** GET a JSON document from the backend, with a time limit; errors carry the server's `detail`. */
export function makeGetJson(base: string, timeoutMs = 45_000, fetchImpl: typeof fetch = (input, init) => fetch(input, init)): GetJson {
  return async <T>(path: string): Promise<T> => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetchImpl(`${base}${path}`, { signal: controller.signal });
      if (!res.ok) {
        let detail = "";
        try {
          const body = (await res.json()) as { detail?: unknown };
          if (typeof body.detail === "string") detail = body.detail;
        } catch {
          /* no JSON body */
        }
        throw new HttpError(res.status, detail, path.split("?")[0] ?? path);
      }
      return (await res.json()) as T;
    } finally {
      clearTimeout(timer);
    }
  };
}

export function describeLiveError(err: unknown, showingSince: string | null): string {
  let reason: string;
  if (err instanceof HttpError) {
    const detail = err.detail.length > 140 ? `${err.detail.slice(0, 137)}…` : err.detail;
    reason = err.status === 503 ? `the server could not reach its live data sources${detail ? ` (${detail})` : ""}` : `the server answered with an error (HTTP ${err.status})`;
  } else if ((err as { name?: unknown } | null)?.name === "AbortError") reason = "the AirSense server took too long to answer";
  else if (err instanceof TypeError) reason = "the AirSense server did not answer";
  else reason = "its answer could not be read";
  return showingSince
    ? `Refresh failed: ${reason}; still showing the data of ${dayOf(showingSince)} ${clockOf(showingSince)} Beijing time.`
    : `Live data could not be loaded: ${reason}.`;
}

/** /now and /forecast from one backend snapshot, both asked again once
 * when they differ; a missing or mismatched forecast gives null. */
export async function fetchLive(get: GetJson): Promise<[NowRecord, ForecastResponse | null]> {
  const forecast = (): Promise<ForecastResponse | null> => get<ForecastResponse>("/forecast?hours=24").catch(() => null);
  const matches = (now: NowRecord, next: ForecastResponse | null): boolean => {
    if (!next || next.now !== now.t) return false;
    const a = now.provenance?.fetched_at;
    const b = next.provenance?.fetched_at;
    return !a || !b || a === b;
  };
  const [now, next] = await Promise.all([get<NowRecord>("/now"), forecast()]);
  if (!next || matches(now, next)) return [now, next];
  const [now2, next2] = await Promise.all([get<NowRecord>("/now"), forecast()]);
  return [now2, matches(now2, next2) ? next2 : null];
}

/** Position and playback over the live frames: the counterpart of TimeController for live mode. */
export class LivePlayer {
  index = 0;
  speed = 6; // hours per second, as on the history bar
  playing = false;
  private frames: LiveFrame[] = [];
  private timer: ReturnType<typeof setInterval> | undefined;

  constructor(
    private readonly onFrame: (frame: LiveFrame, index: number) => void,
    private readonly onEnd: () => void = () => {},
  ) {}

  /** Index of the last position (0 when only the current hour is loaded). */
  get last(): number {
    return Math.max(0, this.frames.length - 1);
  }

  frameAt(index: number): LiveFrame | undefined {
    return this.frames[index];
  }

  /** Replace the frames (a first load or a refresh) and show the one at `index`, clamped to what exists. */
  load(frames: LiveFrame[], index = 0): void {
    this.pause();
    this.frames = frames;
    this.goTo(index);
  }

  goTo(index: number): void {
    const target = Math.min(Math.max(Math.round(index), 0), this.last);
    const frame = this.frames[target];
    if (!frame) return;
    this.index = target;
    this.onFrame(frame, target);
  }

  /** Move by whole hours; a step past either end does nothing. Playback stops once the last position is shown,
   * however it got there (a step, the slider or a key). */
  step(delta: number): void {
    const next = this.index + delta;
    if (next >= 0 && next <= this.last) this.goTo(next);
    if (this.playing && this.index >= this.last) {
      this.pause();
      this.onEnd();
    }
  }

  play(): void {
    if (this.playing || this.frames.length < 2) return;
    if (this.index >= this.last) this.goTo(0); // at the end of the forecast: start again from now
    this.playing = true;
    this.timer = setInterval(() => this.step(1), 1000 / this.speed);
  }

  pause(): void {
    this.playing = false;
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = undefined;
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  setSpeed(speed: number): void {
    this.speed = speed;
    if (!this.playing) return;
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = setInterval(() => this.step(1), 1000 / this.speed);
  }
}
