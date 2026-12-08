/** Test mode */

import { POLLUTANTS, cityPollutants, clockOf, longDayOf, type BadgeContent } from "./live";
import type { ValuesColumn, ValuesView } from "./outlook";
import { MODEL_LEADS, type HourRecord, type Meta, type ModelLayer, type StationHour, type Variable } from "./types";

const LAYERS: readonly ModelLayer[] = ["est_a", "est_b"];
const FORECASTS = { est_a: "fc_a", est_b: "fc_b" } as const;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "Mar 2017" from "2017-03-01 00:00". */
function monthOf(stamp: string): string {
  const month = MONTHS[Number(stamp.slice(5, 7)) - 1];
  return month ? `${month} ${stamp.slice(0, 4)}` : stamp.slice(0, 7);
}

export function testBadge(meta: Meta): BadgeContent {
  const period = `${monthOf(meta.period_start)} – ${monthOf(meta.period_end)}`;
  return { title: "Test", detail: `${period} · forecast vs measured`, pulse: false, clock: false };
}

/** One forecast layer's six pollutants in the shape of an hour record. */
function forecastRecord(record: HourRecord, layer: ModelLayer): HourRecord {
  const stations: Record<string, StationHour> = {};
  for (const [name, s] of Object.entries(record.stations)) stations[name] = s[FORECASTS[layer]] ?? {};
  return { t: record.t, stations };
}

/** The six pollutants of the hour on screen, median of the stations: measured, and forecast at the two lead times.
 * The column of the layer on the map is marked; the measured one for every other layer. */
export function testValuesView(record: HourRecord | undefined, variable: Variable): ValuesView {
  const columns: ValuesColumn[] = [
    { title: "Measured", detail: record ? clockOf(record.t) : "–", values: record ? cityPollutants(record) : {} },
    ...LAYERS.map((layer) => ({
      title: "Forecast",
      detail: `${MODEL_LEADS[layer]} h ahead`,
      values: record ? cityPollutants(forecastRecord(record, layer)) : {},
    })),
  ];
  return { columns, shown: LAYERS.indexOf(variable as ModelLayer) + 1 };
}


export interface DaySeries {
  measured: (number | undefined)[];
  est_a: (number | undefined)[];
  est_b: (number | undefined)[];
}

export function daySeries(hours: HourRecord[]): DaySeries {
  const byHour = Array.from({ length: 24 }, (_, h) => hours.find((r) => Number(r.t.slice(11, 13)) === h));
  const medians = (pick: (r: HourRecord) => HourRecord): (number | undefined)[] =>
    byHour.map((r) => (r ? cityPollutants(pick(r)).pm25 : undefined));
  return {
    measured: medians((r) => r),
    est_a: medians((r) => forecastRecord(r, "est_a")),
    est_b: medians((r) => forecastRecord(r, "est_b")),
  };
}

const SERIES: readonly (keyof DaySeries)[] = ["measured", "est_a", "est_b"];
const W = 320;
const H = 140;
const LEFT = 28;
const RIGHT = 6;
const TOP = 16; // room for the unit above the vertical axis
const BOTTOM = 16;

function seriesName(key: keyof DaySeries): string {
  return key === "measured" ? "Measured" : `Forecast ${MODEL_LEADS[key]} h`;
}

const f1 = (v: number): string => v.toFixed(1);

/** A round top for the y axis and the step of its gridlines, about four of them. */
function yScale(top: number): { max: number; step: number } {
  const step = [10, 20, 25, 50, 100, 200, 250, 500].find((s) => s * 4 >= top) ?? 1000;
  return { max: Math.max(step, Math.ceil(top / step) * step), step };
}

/** An SVG path through the values, broken where one is missing. */
function pathOf(values: (number | undefined)[], x: (h: number) => number, y: (v: number) => number): string {
  let d = "";
  let open = false;
  values.forEach((v, h) => {
    if (v === undefined) {
      open = false;
      return;
    }
    d += `${open ? "L" : "M"}${f1(x(h))} ${f1(y(v))}`;
    open = true;
  });
  return d;
}


function hourTitle(series: DaySeries, h: number): string {
  const round = (v: number | undefined): string => (v === undefined ? "–" : String(Math.round(v)));
  const values = SERIES.map((k) => `${round(series[k][h])} ${seriesName(k).toLowerCase()}`).join(" · ");
  return `${String(h).padStart(2, "0")}:00 — ${values} (µg/m³)`;
}

export function dayChartHtml(series: DaySeries, hour: number, date: string): string {
  const all = SERIES.flatMap((k) => series[k].filter((v): v is number => v !== undefined));
  const { max, step } = yScale(Math.max(0, ...all));
  const plotW = W - LEFT - RIGHT;
  const plotH = H - TOP - BOTTOM;
  const x = (h: number): number => LEFT + (h / 23) * plotW;
  const y = (v: number): number => TOP + plotH - (v / max) * plotH;
  let grid = '<text x="0" y="9">µg/m³</text>';
  for (let v = 0; v <= max; v += step) {
    grid += `<line class="grid" x1="${LEFT}" x2="${W - RIGHT}" y1="${f1(y(v))}" y2="${f1(y(v))}"/>`;
    grid += `<text x="${LEFT - 4}" y="${f1(y(v) + 3)}" text-anchor="end">${v}</text>`;
  }
  const ticks = [0, 6, 12, 18]
    .map((h) => `<text x="${f1(x(h))}" y="${H - 3}" text-anchor="middle">${String(h).padStart(2, "0")}:00</text>`)
    .join("");
  const lines = SERIES.map((k, i) => `<path class="line s${i + 1}" d="${pathOf(series[k], x, y)}"/>`).join("");
  const cursor = `<line class="cursor" x1="${f1(x(hour))}" x2="${f1(x(hour))}" y1="${TOP}" y2="${TOP + plotH}"/>`;
  const dots = SERIES.map((k, i) => {
    const v = series[k][hour];
    return v === undefined ? "" : `<circle class="dot s${i + 1}" cx="${f1(x(hour))}" cy="${f1(y(v))}" r="4"/>`;
  }).join("");
  const width = plotW / 23;
  const hits = series.measured
    .map((_, h) => {
      const left = f1(Math.max(LEFT, x(h) - width / 2));
      return `<rect class="hit" data-hour="${h}" x="${left}" y="${TOP}" width="${f1(width)}" height="${plotH}"><title>${hourTitle(series, h)}</title></rect>`;
    })
    .join("");
  const legend = SERIES.map((k, i) => `<span><i class="key s${i + 1}"></i>${seriesName(k)}</span>`).join("");
  return (
    `<p class="chart-cap">PM2.5 hour by hour, median of the stations · ${longDayOf(date)}</p>` +
    `<div class="chart-legend">${legend}</div>` +
    `<svg class="day-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="PM2.5 through ${longDayOf(date)}, ` +
    `measured and forecast; the table below gives the hour on the bar">${grid}${ticks}${lines}${cursor}${dots}${hits}</svg>`
  );
}

/** The test year's errors: the mean absolute error of the model and of persistence at the two lead times. The smaller
 * of each pair is in bold. */
export function scoresHtml(meta: Meta): string {
  const leads = LAYERS.map((layer) => String(meta.model_leads[layer]));
  const cell = (value: number | undefined, other: number | undefined): string => {
    if (value === undefined) return "<td>–</td>";
    const [a, b] = [Math.round(value), other === undefined ? undefined : Math.round(other)];
    return `<td>${b !== undefined && a < b ? `<b>${a}</b>` : a}</td>`;
  };
  const rows = POLLUTANTS.map(([key, name]) => {
    const cells = leads.map((h) => {
      const s = meta.scores?.[key]?.[h];
      return cell(s?.mae, s?.persistence_mae) + cell(s?.persistence_mae, s?.mae);
    });
    return `<tr><th scope="row">${name}</th>${cells.join("")}</tr>`;
  }).join("");
  const groups = leads.map((h) => `<th scope="colgroup" colspan="2">${h} h ahead</th>`).join("");
  const kinds = leads.map(() => '<th scope="col">model</th><th scope="col">persist.</th>').join("");
  return (
    '<table class="values scores"><caption class="sr-only">Mean absolute error over the test year, µg/m³</caption>' +
    `<thead><tr><td class="unit" rowspan="2">µg/m³</td>${groups}</tr><tr>${kinds}</tr></thead><tbody>${rows}</tbody></table>`
  );
}
