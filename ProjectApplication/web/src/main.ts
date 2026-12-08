import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";

import { dayChartHtml, daySeries, scoresHtml, testBadge, testValuesView } from "./backtest";
import { installChat } from "./chat";
import { TEST_BASE, loadBoundary, loadDistricts, loadMeta, loadStations, shiftDate } from "./data";
import {
  HeatLayer,
  LAYER_IDS,
  addBoundaryLayers,
  addStationLayers,
  applyMapTheme,
  installPopups,
  updateStationLayers,
  type PopupControl,
} from "./layers";
import {
  LivePlayer,
  badgeContent,
  beijingClock,
  cityValues,
  clockOf,
  dataState,
  dayOf,
  describeLiveError,
  fetchLive,
  isMeasured,
  leadLabel,
  leadTicks,
  liveBanner,
  liveFrames,
  liveLayerLabel,
  longDayOf,
  makeGetJson,
  outlookCells,
  outlookNote,
  popupNotes,
  readingClock,
  spokenPosition,
  worstHour,
  type DataState,
  type LiveFacts,
  type LiveFrame,
} from "./live";
import { nowCardHtml, stripHtml, valuesTableHtml, valuesView } from "./outlook";
import { isPollution, legendHtml, type Palette } from "./palettes";
import { ParticleLayer } from "./particles";
import { TimeController, type Frame } from "./time";
import { MODEL_LEADS, type HourRecord, type NowRecord, type Variable } from "./types";
import { el, installChrome } from "./ui";

/** Token-free OpenFreeMap styles. */
const BASEMAPS = {
  dark: "https://tiles.openfreemap.org/styles/dark",
  light: "https://tiles.openfreemap.org/styles/positron",
} as const;
type Basemap = keyof typeof BASEMAPS | "osm";

/** Raster fallback when OpenFreeMap is unreachable: OpenStreetMap standard tiles need no key . Low-traffic use only, per the OSM tile usage policy; attribution is mandatory. */
const FALLBACK_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    },
  },
  layers: [{ id: "osm", type: "raster", source: "osm" }],
};

/** CC BY 4.0 credits for the UCI and Open-Meteo data (ERA5, CAMS, GFS), and the station measurements of live mode
 * (World Air Quality Index Project) and of the test year (quotsoft.net archive), both from the Beijing Municipal
 * Environmental Monitoring Center; each basemap credits OpenStreetMap itself. */
const DATA_CREDITS =
  'Data: <a href="https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data" target="_blank" rel="noopener">UCI Beijing air quality</a>, ' +
  '<a href="https://open-meteo.com/" target="_blank" rel="noopener">Open-Meteo</a> (Copernicus ERA5 and CAMS, NOAA GFS), ' +
  '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>; ' +
  'live stations: <a href="https://aqicn.org/city/beijing/" target="_blank" rel="noopener">World Air Quality Index Project</a>, ' +
  'test year: <a href="https://quotsoft.net/air/" target="_blank" rel="noopener">quotsoft.net</a> ' +
  "(Beijing Municipal Environmental Monitoring Center)";

const PLAY_ICON = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z"/></svg>';
const PAUSE_ICON = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M6.5 5h4v14h-4zM13.5 5h4v14h-4z"/></svg>';
const HISTORY_ICON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 2.64-6.36L3 8.27"/><path d="M3 3.5v4.77h4.77"/><path d="M12 7.5V12l3 2"/></svg>';
const TEST_ICON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 3h6"/><path d="M10 3v6.5L4.6 18.6A1.6 1.6 0 0 0 6 21h12a1.6 1.6 0 0 0 1.4-2.4L14 9.5V3"/><path d="M7.2 15h9.6"/></svg>';
const TEMP_GAP = "No station measured the temperature at this hour.";
const IN_SAMPLE = "Training period: the model saw these hours while it was trained, so this forecast looks better than it would in use. Dates from 1 September 2016 are the fair test.";
const LIVE_TITLE =
  "Live: the current hour as measured at the stations (the CAMS model field when the backend has no measurements) and the " +
  "model's forecast for the next 24 hours, with GFS weather (needs the AirSense backend)";
const LIVE_REFRESH_TITLE = "Refresh the live data";
const TEST_TITLE =
  "Test: the model's forecasts of March 2017 – February 2018, a year it never saw, made from the stations' " +
  "readings and the weather later observed, beside what the stations measured";
const TEST_MISSING = "Test: run `airsense backtest` to build the test year";
const ERA5_NOTE = "temperature and wind: ERA5 reanalysis, not the station's instruments";
const NO_READINGS = "No station readings at this hour in the archive.";

type Mode = "history" | "live" | "test";
type DayMode = Exclude<Mode, "live">;
const HISTORY_TICKS = [0, 3, 6, 9, 12, 15, 18, 21].map((h) => ({ pos: h, text: String(h).padStart(2, "0") }));
const HISTORY_LABELS: Record<"aqi" | "temp" | "wind", [string, string]> = {
  aqi: ["AQI", "HJ 633-2026"],
  temp: ["Temperature", "2 m, °C"],
  wind: ["Wind speed", "10 m, m/s"],
};
const TEST_LABELS: Record<"temp" | "wind", [string, string]> = {
  temp: ["Temperature", "ERA5, °C"],
  wind: ["Wind speed", "ERA5, m/s"],
};
/** Live data is asked for again a few minutes after the next hour has begun (backend snapshots last 10 minutes),
 * at most every 10 minutes while the backend still answers for the old hour. */
const REFRESH_AFTER_MS = 65 * 60_000;
const REFRESH_RETRY_MS = 10 * 60_000;

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");
const getJson = makeGetJson(API_BASE);

async function reachable(url: string): Promise<boolean> {
  try {
    return (await fetch(url, { method: "HEAD" })).ok;
  } catch {
    return false;
  }
}

function styleFor(basemap: Basemap): string | maplibregl.StyleSpecification {
  return basemap === "osm" ? FALLBACK_STYLE : BASEMAPS[basemap];
}

/** Beijing clock time of an ISO string `hours` earlier, with the day when it falls on another day. */
function earlier(t: string, hours: number): string {
  const ms = Date.parse(t);
  if (!Number.isFinite(ms)) return `${hours} h earlier`;
  const local = new Date(ms - hours * 3_600_000 + 8 * 3_600_000).toISOString();
  return local.slice(0, 10) === t.slice(0, 10) ? clockOf(local) : `${dayOf(local)} ${clockOf(local)}`;
}

async function main(): Promise<void> {
  installChrome();
  const [meta, testMeta, stations, boundary, districts, openFreeMapOk] = await Promise.all([
    loadMeta(),
    loadMeta(TEST_BASE).catch(() => null),
    loadStations(),
    loadBoundary(),
    loadDistricts().catch((): GeoJSON.FeatureCollection => ({ type: "FeatureCollection", features: [] })),
    reachable(BASEMAPS.dark),
  ]);
  const boundaryGeometry = boundary.features[0]?.geometry;
  if (!boundaryGeometry) throw new Error("boundary file has no feature");
  if (!openFreeMapOk) console.warn("OpenFreeMap unreachable; using the OpenStreetMap raster fallback");

  const basemapSelect = el<HTMLSelectElement>("basemap");
  let basemap: Basemap = openFreeMapOk ? "dark" : "osm";
  basemapSelect.value = basemap;

  const map = new maplibregl.Map({
    container: "map",
    style: styleFor(basemap),
    center: [116.4, 40.0],
    zoom: 7.2,
    minZoom: 1,
    // the full wording is in meta.json and in the live provenance
    attributionControl: { compact: false, customAttribution: DATA_CREDITS },
  });
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
  map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-right");

  const panel = el<HTMLElement>("panel");
  const status = el<HTMLParagraphElement>("status");
  const statusSay = el<HTMLParagraphElement>("status-say");
  const legend = el<HTMLElement>("legend");
  const paletteSelect = el<HTMLSelectElement>("palette");
  const opacityInput = el<HTMLInputElement>("opacity");
  const opacityLabel = el<HTMLOutputElement>("opacity-label");
  const timeline = el<HTMLDivElement>("timeline");
  const hourInput = el<HTMLInputElement>("hour");
  const hourLabel = el<HTMLOutputElement>("hour-label");
  const tickBox = el<HTMLDivElement>("hour-ticks");
  const dateInput = el<HTMLInputElement>("date");
  const liveDay = el<HTMLElement>("live-day-date");
  const playButton = el<HTMLButtonElement>("play");
  const speedSelect = el<HTMLSelectElement>("speed");
  const historyButton = el<HTMLButtonElement>("mode-history");
  const liveButton = el<HTMLButtonElement>("mode-live");
  const testButton = el<HTMLButtonElement>("mode-test");
  const badge = el<HTMLDivElement>("mode-badge");
  const badgeSay = el<HTMLSpanElement>("mode-badge-say");
  const clockBox = el<HTMLSpanElement>("mode-clock");
  const clockTime = el<HTMLSpanElement>("mode-clock-time");
  const outlook = el<HTMLElement>("outlook");
  const nowHeading = el<HTMLElement>("h-now");
  const nowBox = el<HTMLDivElement>("now-card");
  const nextHeading = el<HTMLElement>("h-next");
  const stripBox = el<HTMLDivElement>("next-strip");
  const valuesBox = el<HTMLDivElement>("values-table");
  const nextNote = el<HTMLParagraphElement>("next-note");
  const testCard = el<HTMLElement>("test-card");
  const testChart = el<HTMLDivElement>("test-chart");
  const testValues = el<HTMLDivElement>("test-values");
  const layerButtons = Array.from(document.querySelectorAll<HTMLButtonElement>("#layer-list button[data-var]"));
  const periodStart = meta.period_start.slice(0, 10);
  const periodEnd = meta.period_end.slice(0, 10);

  let mode: Mode = "history";
  let variable: Variable = "pm25";
  let palette: Palette = paletteSelect.value as Palette;
  let projection: "globe" | "mercator" = "globe";
  let current: HourRecord | undefined;
  let currentTime = "";
  let initialised = false;
  let popups: PopupControl | undefined;
  /** History or Test: the last hour loaded, kept during live mode so
   * the way back shows it at once. */
  let dayFrame: { record: HourRecord | undefined; hours: HourRecord[]; time: string; date: string; hour: number } | undefined;
  let timeNote = "";
  /** Live: the /now record, the position on the live bar, the test errors, and the state of the requests. */
  let liveNow: NowRecord | undefined;
  let liveFrame: LiveFrame | undefined;
  let liveForecastMissing = false;
  let liveToken = 0;
  let liveLoading = false;
  let liveError = "";
  let lastRefreshAttempt = 0;
  let shownState: DataState = "fresh";

  const liveFacts = (): LiveFacts | null => {
    if (mode !== "live" || !liveNow || !liveFrame) return null;
    return {
      now: liveNow,
      frame: liveFrame,
      last: livePlayer.last,
      forecastMissing: liveForecastMissing,
      state: dataState(liveNow, Date.now()),
    };
  };

  /** Main and sub label of each layer button. */
  const labelFor = (name: Variable): [string, string] => {
    if (mode === "live" && name !== "est_a" && name !== "est_b") return liveLayerLabel(name, liveFrame, liveNow);
    if (mode === "test" && (name === "temp" || name === "wind")) return TEST_LABELS[name];
    if (name === "pm25") return ["PM2.5", "measured"];
    if (name === "est_a" || name === "est_b") {
      const hours = MODEL_LEADS[name];
      return [`Forecast · ${hours} h`, `from ${hours} h earlier`];
    }
    return HISTORY_LABELS[name];
  };
  /** Layers that hold nothing at the position on screen: the AQI on forecast hours without the forecast (one
   * pollutant does not make an AQI). */
  const isDisabled = (name: Variable): boolean => {
    if (mode !== "live" || (liveFrame?.lead ?? 0) === 0) return false;
    return name === "aqi" && liveFrame?.pm25Source !== "model";
  };
  /** The two Forecast layers of the day files, which live mode does not show. */
  const isHidden = (name: Variable): boolean => mode === "live" && (name === "est_a" || name === "est_b");
  const refreshLayerButtons = (): void => {
    for (const button of layerButtons) {
      const name = button.dataset.var as Variable;
      button.hidden = isHidden(name);
      const holder = button.querySelector<HTMLElement>(":scope > span:last-child");
      const sub = holder?.querySelector("small");
      if (holder?.firstChild && sub) {
        const [main, detail] = labelFor(name);
        if (holder.firstChild.nodeValue !== main) holder.firstChild.nodeValue = main;
        if (sub.textContent !== detail) sub.textContent = detail;
      }
      const off = isDisabled(name);
      button.disabled = off;
      if (off) button.title = "No AQI on these hours: the model gave no forecast of the six pollutants";
      else button.removeAttribute("title");
    }
  };
  /** True when the displayed hour of the day files lies in the period the model was trained or tuned on. */
  const inTrainingPeriod = (): boolean =>
    mode === "history" && current !== undefined && !!meta.in_sample_before && currentTime.slice(0, 10) < meta.in_sample_before;
  Object.assign(MODEL_LEADS, meta.model_leads);
  refreshLayerButtons();

  const heat = new HeatLayer(map, boundaryGeometry, stations);
  heat.palette = palette;
  heat.opacity = Number(opacityInput.value) / 100;
  const particles = new ParticleLayer(map, heat.bbox);
  particles.setWind((lon, lat) => heat.sampleUV(lon, lat));

  /** History notices that do not depend on the hour shown: a missing
   * day file, the end of the record, the training period. */
  const historyNotice = (): string => {
    if (timeNote) return timeNote;
    return (variable === "est_a" || variable === "est_b") && inTrainingPeriod() ? IN_SAMPLE : "";
  };
  /** History banner: the notices, or what the selected layer shows for the displayed hour. */
  const historyNote = (): string => {
    if (timeNote) return timeNote;
    const noTemp = variable === "temp" && current !== undefined && !Object.values(current.stations).some((s) => typeof s.temp === "number");
    if (noTemp) return TEMP_GAP;
    if ((variable === "est_a" || variable === "est_b") && current) {
      const hours = MODEL_LEADS[variable];
      const key = variable;
      if (!Object.values(current.stations).some((s) => typeof s[key] === "number")) return `Forecast · ${hours} h: the model gave no forecast for this hour.`;
      const explain =
        `Forecast · ${hours} h: the model's PM2.5 for ${longDayOf(currentTime)} ${clockOf(currentTime)}, started from the station values of ` +
        `${earlier(currentTime, hours)} with the weather later observed. The bar picks the hour being forecast.`;
      return inTrainingPeriod() ? `${IN_SAMPLE} ${explain}` : explain;
    }
    if (mode === "test" && current && !Object.values(current.stations).some((s) => typeof s.pm25 === "number")) return NO_READINGS;
    return "";
  };
  let statusText = "";
  let spoken = "";
  /** The banner (#status) follows the hour, which the slider speaks;
   * loading, errors and notices are announced via #status-say. */
  const updateStatus = (): void => {
    const loading = liveLoading ? (mode === "live" ? "Refreshing live data…" : "Loading live data…") : "";
    const facts = liveFacts();
    const text = [loading, liveError, facts ? liveBanner(facts) : historyNote()].filter(Boolean).join(" ");
    if (text !== statusText) {
      statusText = text;
      status.textContent = text;
    }
    const message = [loading, liveError, facts ? "" : historyNotice()].filter(Boolean).join(" ");
    if (message !== spoken) {
      spoken = message;
      statusSay.textContent = message;
    }
  };
  let badgeKey = "";
  const updateBadge = (): void => {
    const facts = liveFacts();
    const content = mode === "test" && testMeta ? testBadge(testMeta) : badgeContent(facts);
    const state = facts ? facts.state : mode;
    const key = `${content.title}|${content.detail}|${content.pulse}|${content.clock}|${state}`;
    if (key === badgeKey) return;
    badgeKey = key;
    badge.dataset.mode = mode;
    badge.dataset.state = state;
    badge.dataset.pulse = String(content.pulse);
    const icon = mode === "history" ? HISTORY_ICON : mode === "test" ? TEST_ICON : '<span class="dot"></span>';
    badgeSay.innerHTML = `<span class="mb-icon" aria-hidden="true">${icon}</span><span class="mb-text"><b>${content.title}</b> <small>${content.detail}</small></span>`;
    clockBox.hidden = !content.clock;
    if (content.clock) clockTime.textContent = beijingClock(Date.now());
  };
  /** The badge clock moves on each new second while it is shown. */
  const tickClock = (): void => {
    if (!clockBox.hidden) clockTime.textContent = beijingClock(Date.now());
    window.setTimeout(tickClock, 1000 - (Date.now() % 1000));
  };
  tickClock();

  /** Live: the Right now card and the Next 24 hours strip. They are rebuilt when the data, the palette or the state of
   * the data change; a step of the bar only moves the outline, so a focused cell keeps its focus. */
  let outlookKey = "";
  let valuesKey = "";
  const markOutlook = (lead: number): void => {
    for (const node of outlook.querySelectorAll<HTMLElement>("[data-lead]")) node.setAttribute("aria-pressed", String(Number(node.dataset.lead) === lead));
  };
  const renderOutlook = (): void => {
    const facts = liveFacts();
    if (!facts) return;
    const frames: LiveFrame[] = [];
    for (let i = 0; i <= livePlayer.last; i++) {
      const frame = livePlayer.frameAt(i);
      if (frame) frames.push(frame);
    }
    const key = [facts.now.t, facts.now.provenance?.fetched_at ?? "", frames.length, palette, facts.state, facts.forecastMissing].join("|");
    if (key !== outlookKey) {
      outlookKey = key;
      const cells = outlookCells(frames);
      const at = isMeasured(facts.now) ? `measured ${readingClock(facts.now)}` : clockOf(facts.now.t);
      nowHeading.textContent = `${facts.state === "fresh" ? "Right now" : "Start"} · ${at}`;
      nextHeading.textContent = cells.length > 0 ? `Next ${cells.length} ${cells.length === 1 ? "hour" : "hours"}` : "Next hours";
      const measured = isMeasured(facts.now) ? (facts.now.provenance.measurements?.stations ?? 0) : undefined;
      nowBox.innerHTML = nowCardHtml(cityValues(facts.now), facts.frame.lead === 0, palette, facts.state, measured);
      stripBox.innerHTML = stripHtml(cells, facts.frame.lead, palette, worstHour(cells));
      nextNote.textContent = outlookNote(facts);
    }
    markOutlook(facts.frame.lead);
    // the six pollutants follow every step of the bar
    const values = valuesTableHtml(valuesView(facts));
    if (values !== valuesKey) {
      valuesKey = values;
      valuesBox.innerHTML = values;
    }
  };

  /** Test: the day's chart and the six pollutants of the hour on the bar. */
  let chartKey = "";
  let testValuesKey = "";
  const renderTest = (): void => {
    if (mode !== "test") return;
    const chart = dayChartHtml(daySeries(dayFrame?.hours ?? []), time.hour, time.date);
    if (chart !== chartKey) {
      chartKey = chart;
      testChart.innerHTML = chart;
    }
    const values = valuesTableHtml(testValuesView(current, variable));
    if (values !== testValuesKey) {
      testValuesKey = values;
      testValues.innerHTML = values;
    }
  };

  let legendKey = "";
  const refreshLegend = (): void => {
    const html = legendHtml(variable, palette);
    if (html !== legendKey) {
      legendKey = html;
      legend.innerHTML = html;
    }
    paletteSelect.disabled = !isPollution(variable);
  };

  const render = (): void => {
    renderTest();
    heat.update(current, variable);
    updateStationLayers(map, stations, current, variable, palette);
    updateStatus();
    updateBadge();
    popups?.refresh();
  };

  const selectVariable = (next: Variable): void => {
    variable = next;
    for (const b of layerButtons) b.setAttribute("aria-checked", String(b.dataset.var === next));
    refreshLegend();
  };

  /** Tick marks under the bar; rebuilt only when they change. */
  const setTicks = (items: { pos: number; text: string }[], steps: number): void => {
    const key = `${steps}:${items.map((t) => t.text).join(",")}`;
    if (tickBox.dataset.key === key) return;
    tickBox.dataset.key = key;
    tickBox.style.setProperty("--n", String(Math.max(steps, 1)));
    tickBox.innerHTML = items.map((t) => `<span style="--i: ${t.pos}">${t.text}</span>`).join("");
  };
  /** Position of the bar (0..max), the text beside it and what a screen reader says for it. */
  const setPosition = (value: number, max: number, label: string, spoken: string): void => {
    hourInput.max = String(max); // before the value, which the browser clamps to the old maximum
    hourInput.value = String(value);
    hourInput.disabled = max === 0;
    hourInput.style.setProperty("--p", `${max > 0 ? (value / max) * 100 : 0}%`);
    hourInput.setAttribute("aria-valuetext", spoken);
    hourLabel.value = label;
  };

  const playing = (): boolean => (mode === "live" ? livePlayer.playing : time.playing);
  const updatePlay = (): void => {
    const icon = playing() ? PAUSE_ICON : PLAY_ICON;
    if (playButton.innerHTML !== icon) playButton.innerHTML = icon;
    playButton.setAttribute("aria-label", playing() ? "Pause" : "Play");
    playButton.disabled = mode === "live" && livePlayer.last === 0;
   
    playButton.classList.toggle("busy", liveLoading);
    playButton.setAttribute("aria-disabled", String(liveLoading || playButton.disabled));
  };

  /** The mode switch and the parts of the bar that differ between the modes. */
  const showMode = (): void => {
    timeline.dataset.mode = mode;
    outlook.hidden = mode !== "live";
    testCard.hidden = mode !== "test";
    historyButton.setAttribute("aria-pressed", String(mode === "history"));
    liveButton.setAttribute("aria-pressed", String(mode === "live"));
    testButton.setAttribute("aria-pressed", String(mode === "test"));
    liveButton.title = mode === "live" ? LIVE_REFRESH_TITLE : LIVE_TITLE;
    hourInput.setAttribute("aria-label", mode === "live" ? "Hours ahead of now" : "Hour of day");
    hourInput.title =
      mode === "live"
        ? "Hours ahead (← →; Space plays unless a button, a field or the map has focus)"
        : "Hour (← →; Space plays unless a button, a field or the map has focus)";
    if (mode !== "live") {
      setTicks(HISTORY_TICKS, 23);
      delete liveButton.dataset.state;
      dateInput.min = time.periodStart;
      dateInput.max = time.periodEnd;
    }
    refreshLegend();
  };

  const showDayFrame = (): void => {
    current = dayFrame?.record;
    currentTime = dayFrame?.time ?? "";
    const date = dayFrame?.date ?? time.date;
    const hour = dayFrame?.hour ?? time.hour;
    const clock = `${String(hour).padStart(2, "0")}:00`;
    dateInput.value = date;
    setPosition(hour, 23, clock, `${date} ${clock}`);
    refreshLayerButtons();
    render();
    updatePlay();
  };

  const showLiveFrame = (): void => {
    if (!liveFrame || !liveNow) return;
    current = liveFrame.record;
    currentTime = liveFrame.record.t;
    if (isHidden(variable) || isDisabled(variable)) selectVariable("pm25");
    const last = livePlayer.last;
    shownState = dataState(liveNow, Date.now());
    setTicks(
      leadTicks(last, shownState).map((t) => ({ pos: t.lead, text: t.text })),
      last,
    );
    liveButton.dataset.state = shownState;
    liveDay.textContent = dayOf(liveFrame.record.t);
    setPosition(liveFrame.lead, last, leadLabel(liveFrame, shownState), spokenPosition(liveFrame, shownState));
    refreshLayerButtons();
    renderOutlook();
    render();
    updatePlay();
  };

  /** One controller per day-file mode, each keeping its own date and hour; `time` is the one on screen (in live mode,
   * the one last shown). A controller that is not `time` is ignored when its day file arrives. */
  const dayController = (start: string, end: string, date: string, base?: string, command?: string): TimeController => {
    const controller: TimeController = new TimeController(
      start,
      end,
      date,
      Number(hourInput.value),
      (frame: Frame) => {
        if (controller !== time) return;
        const stamp = frame.record?.t ?? `${frame.date} ${String(frame.hour).padStart(2, "0")}:00`;
        dayFrame = { record: frame.record, hours: frame.hours, time: stamp, date: frame.date, hour: frame.hour };
        if (mode !== "live") showDayFrame(); // a day file that finished loading in live mode waits for the way back
      },
      (text: string) => {
        if (controller !== time) return;
        timeNote = text;
        if (mode !== "live") updateStatus();
        updatePlay();
      },
      base,
      command,
    );
    return controller;
  };
  const historyDays = dayController(periodStart, periodEnd, dateInput.value);
  const testStart = testMeta?.period_start.slice(0, 10) ?? "";
  const testDays = testMeta
    ? dayController(testStart, testMeta.period_end.slice(0, 10), testStart, TEST_BASE, "airsense backtest")
    : undefined;
  let time = historyDays;

  const livePlayer = new LivePlayer(
    (frame: LiveFrame) => {
      liveFrame = frame;
      if (mode === "live") showLiveFrame();
    },
    () => updatePlay(),
  );

  /** Errors are kept until the user acts again; a collapsed panel is opened so the message is seen. */
  const revealStatus = (): void => {
    if (panel.classList.contains("collapsed")) el<HTMLButtonElement>("panel-toggle").click();
  };

  /** Switch to History or Test, or stay there. The other day-file mode's controller pauses and keeps its hour. */
  const enterDays = (next: DayMode): void => {
    liveToken++; // a live request still on its way is ignored when it answers
    liveLoading = false;
    liveError = "";
    liveButton.removeAttribute("aria-busy");
    livePlayer.pause();
    if (mode === next) {
      updateStatus();
      updatePlay();
      return;
    }
    const target = next === "test" && testDays ? testDays : historyDays;
    if (target !== time) {
      time.pause();
      time = target;
      dayFrame = undefined;
      timeNote = "";
      void time.goTo(time.date, time.hour);
    }
    mode = next;
    showMode();
    showDayFrame();
  };

  /** Switch to live mode, or refresh it. The map keeps what it shows until the new data has arrived and been read;
   * a refresh keeps the hour on screen when it is still on the bar. */
  const loadLive = async (auto = false): Promise<void> => {
    const token = ++liveToken;
    if (mode !== "live") time.pause();
    else if (!auto) livePlayer.pause();
    liveLoading = true;
    if (!auto) liveError = "";
    lastRefreshAttempt = Date.now();
    liveButton.setAttribute("aria-busy", "true");
    updatePlay();
    updateStatus();
    try {
      const [now, forecast] = await fetchLive(getJson);
      if (token !== liveToken) return;
      const frames = liveFrames(now, forecast); 
      let index = 0;
      if (mode === "live" && liveFrame) {
        const shown = liveFrame.record.t;
        const same = frames.findIndex((f) => f.record.t === shown);
        index = same >= 0 ? same : livePlayer.index;
      }
      time.pause();
      if (mode !== "live" && (variable === "est_a" || variable === "est_b")) selectVariable("pm25"); // Live opens on the current hour
      liveNow = now;
      liveForecastMissing = forecast === null;
      liveError = "";
      mode = "live";
      showMode();
      livePlayer.load(frames, index);
    } catch (err) {
      if (token !== liveToken) return;
      console.warn("Live data could not be loaded (is the backend running? `make api`):", err);
      liveError = describeLiveError(err, mode === "live" && liveNow ? liveNow.t : null);
      if (!auto) revealStatus();
    } finally {
      if (token === liveToken) {
        liveLoading = false;
        liveButton.removeAttribute("aria-busy");
        updateStatus();
        updatePlay();
      }
    }
  };


  const checkLive = (): void => {
    if (mode !== "live" || !liveNow || liveLoading) return;
    const state = dataState(liveNow, Date.now());
    if (state !== shownState) showLiveFrame();
    if (state === "frozen" || livePlayer.playing || document.visibilityState !== "visible") return;
    const now = Date.now();
    if (now - Date.parse(liveNow.t) < REFRESH_AFTER_MS || now - lastRefreshAttempt < REFRESH_RETRY_MS) return;
    void loadLive(true);
  };
  window.setInterval(checkLive, 60_000);
  document.addEventListener("visibilitychange", checkLive);

  const toggles: [string, string[]][] = [
    ["toggle-heat", [LAYER_IDS.heat]],
    ["toggle-arrows", [LAYER_IDS.arrows, LAYER_IDS.calm]],
    ["toggle-stations", [LAYER_IDS.stations, LAYER_IDS.stationLabels]],
    ["toggle-districts", [LAYER_IDS.districtLine, LAYER_IDS.districtLabel]],
  ];
  const applyToggles = (): void => {
    for (const [id, layers] of toggles) {
      const visible = el<HTMLInputElement>(id).checked ? "visible" : "none";
      for (const layer of layers) if (map.getLayer(layer)) map.setLayoutProperty(layer, "visibility", visible);
    }
    heat.setPlaying(el<HTMLInputElement>("toggle-heat").checked);
    particles.setVisible(el<HTMLInputElement>("toggle-particles").checked);
  };

  map.on("style.load", () => {
    map.setProjection({ type: projection });

    const styleLayers = map.getStyle().layers;
    let lastShape = -1;
    styleLayers.forEach((layer, i) => {
      if (layer.type !== "symbol") lastShape = i;
    });
    heat.addTo(styleLayers[lastShape + 1]?.id);
    addBoundaryLayers(map, boundary, districts);
    addStationLayers(map);
    applyMapTheme(map, basemap === "dark");
    particles.setColour(basemap === "dark" ? "#ffffff" : "#1d2a36");
    applyToggles();
    if (!initialised) {
      initialised = true;
      popups = installPopups(map, stations, () => {
        const facts = liveFacts();
        return {
          hour: current,
          time: facts ? `${dayOf(currentTime)} ${clockOf(currentTime)} Beijing` : `${longDayOf(currentTime)} ${clockOf(currentTime)}`,
          live: facts !== null,
          inSample: inTrainingPeriod(),
          notes: mode === "test" ? [ERA5_NOTE] : undefined,
          lead: facts?.frame.lead,
          pm25Source: facts?.frame.pm25Source,
          measured: facts ? isMeasured(facts.now) : undefined,
          notesFor: facts ? (station) => popupNotes(facts, station) : undefined,
        };
      });
      refreshLegend();
      void time.goTo(time.date, time.hour);
    }
    render();
  });

  el<HTMLSelectElement>("projection").addEventListener("change", (e) => {
    projection = (e.target as HTMLSelectElement).value as "globe" | "mercator";
    map.setProjection({ type: projection });
  });
  basemapSelect.addEventListener("change", () => {
    basemap = basemapSelect.value as Basemap;
    map.setStyle(styleFor(basemap));
  });

  for (const button of layerButtons) {
    button.addEventListener("click", () => {
      if (button.disabled) return;
      selectVariable(button.dataset.var as Variable);
      render();
    });
  }
  paletteSelect.addEventListener("change", () => {
    palette = paletteSelect.value as Palette;
    heat.palette = palette;
    refreshLegend();
    renderOutlook();
    render();
  });
  // an hour of the Test chart moves the bar there
  testChart.addEventListener("click", (e) => {
    const target = (e.target as Element).closest("[data-hour]");
    if (target && mode === "test") historyGoTo(time.date, Number(target.getAttribute("data-hour")));
  });

  outlook.addEventListener("click", (e) => {
    const target = (e.target as HTMLElement).closest<HTMLElement>("[data-lead], [data-go]");
    if (!target || mode !== "live") return;
    if (e.detail) target.blur();
    livePlayer.pause();
    livePlayer.goTo(Number(target.dataset.lead ?? target.dataset.go));
    updatePlay();
  });
  opacityInput.addEventListener("input", () => {
    const value = Number(opacityInput.value);
    opacityLabel.value = `${value} %`;
    heat.setOpacity(value / 100);
  });
  for (const [id] of toggles) el<HTMLInputElement>(id).addEventListener("change", applyToggles);
  el<HTMLInputElement>("toggle-particles").addEventListener("change", applyToggles);

  /** History and Test controls: a new hour or day chosen by the user clears an old live error. */
  const historyGoTo = (date: string, hour: number): void => {
    if (mode === "live") return;
    liveError = "";
    void time.goTo(date, hour);
  };
  const goDay = (delta: number): void => {
    const next = shiftDate(time.date, delta);
    if (next < time.periodStart || next > time.periodEnd) return;
    historyGoTo(next, time.hour);
  };
  el<HTMLButtonElement>("day-prev").addEventListener("click", () => goDay(-1));
  el<HTMLButtonElement>("day-next").addEventListener("click", () => goDay(1));
  dateInput.addEventListener("change", () => historyGoTo(dateInput.value, Number(hourInput.value)));
  hourInput.addEventListener("input", () => {
    if (mode === "live") livePlayer.goTo(Number(hourInput.value));
    else historyGoTo(dateInput.value, Number(hourInput.value));
  });
  const togglePlay = (): void => {
    if (liveLoading) return; // the data is about to change: play once it is there
    if (mode === "live") livePlayer.toggle();
    else {
      liveError = "";
      time.toggle();
    }
    updatePlay();
    updateStatus();
  };
  const stepHour = (delta: number): void => {
    if (mode === "live") livePlayer.step(delta);
    else {
      liveError = "";
      time.step(delta);
    }
  };
  playButton.addEventListener("click", togglePlay);
  speedSelect.addEventListener("change", () => {
    const speed = Number(speedSelect.value);
    historyDays.setSpeed(speed);
    testDays?.setSpeed(speed);
    livePlayer.setSpeed(speed);
  });

  historyButton.addEventListener("click", (e) => {
    if (e.detail) historyButton.blur();
    enterDays("history");
  });
  testButton.disabled = !testDays;
  testButton.title = testDays ? TEST_TITLE : TEST_MISSING;
  testButton.addEventListener("click", (e) => {
    if (e.detail) testButton.blur();
    enterDays("test");
  });
  liveButton.addEventListener("click", (e) => {
    if (e.detail) liveButton.blur();
    void loadLive();
  });


  document.addEventListener("keydown", (e) => {
    const target = e.target as HTMLElement | null;
    if (target?.closest("input, textarea, select, .maplibregl-canvas")) return;
    const button = target?.closest("button");
    if (button && (e.key === " " || e.key === "Enter" || !button.closest("#timeline"))) return;
    if (e.key === " ") {
      e.preventDefault();
      togglePlay();
    } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const delta = e.key === "ArrowRight" ? 1 : -1;
      if (!e.shiftKey) stepHour(delta);
      else if (mode !== "live") goDay(delta);
    }
  });

  if (testMeta) el<HTMLDivElement>("test-scores").innerHTML = scoresHtml(testMeta);
  showMode();
  showDayFrame();
  installChat(API_BASE);
  document.title = `AirSense Beijing · ${meta.target} ${meta.period_start.slice(0, 7)} – ${meta.period_end.slice(0, 7)}`;
}

main().catch((err: unknown) => {
  const text = `Failed to start: ${(err as Error).message}`;
  for (const id of ["status", "status-say"]) {
    const node = document.getElementById(id);
    if (node) node.textContent = text;
  }
  console.error(err);
});
