/** Live mode's Right now card and Next 24 hours strip. Clicking an
 * item with `data-lead` or `data-go` moves the bar there. */

import { CATEGORIES } from "./aqi";
import {
  POLLUTANTS,
  cityPollutants,
  clockOf,
  dayOf,
  isMeasured,
  readingClock,
  startWord,
  type CityValues,
  type DataState,
  type LiveFacts,
  type OutlookCell,
  type PollutantValues,
} from "./live";
import { categoryColour, colourFor, rgbCss, type Palette } from "./palettes";

function round(v: number | undefined): string {
  return v === undefined ? "–" : String(Math.round(v));
}


function textOn(css: string): string {
  const rgb = css.startsWith("#") ? [1, 3, 5].map((i) => parseInt(css.slice(i, i + 2), 16)) : (css.match(/\d+/g) ?? []).map(Number);
  const [r = 0, g = 0, b = 0] = rgb.map((c) => (c / 255 <= 0.03928 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.216 ? "#1a2530" : "#fff";
}

function categoryName(level: number | undefined): string {
  return level === undefined ? "" : (CATEGORIES[level - 1]?.en ?? "");
}

function pill(level: number | undefined, palette: Palette): string {
  const cat = level === undefined ? undefined : CATEGORIES[level - 1];
  if (!cat) return "";
  const bg = categoryColour(cat.level, palette);
  return `<span class="cat-pill" style="background:${bg};color:${textOn(bg)}">${cat.zh} · ${cat.en}</span>`;
}


export function nowCardHtml(v: CityValues, selected: boolean, palette: Palette, state: DataState = "fresh", measured?: number): string {
  const who = v.worst && v.worst.count > 1 ? `${v.worst.count} stations` : v.worst?.station;
  const worst = v.worst ? ` · highest: ${who} (AQI ${v.worst.aqi})` : "";
  const category = v.level !== undefined ? `, ${categoryName(v.level)}` : "";
  const title = state === "fresh" ? "Right now" : "Start";
  const stations = measured === 1 ? "the 1 station" : `the ${measured} stations`;
  const note =
    measured !== undefined
      ? `median of ${stations} with a recent reading · measured`
      : "median of the 12 stations · CAMS model field, not measured";
  const spoken = `${title}: AQI ${round(v.aqi)}${category}; PM2.5 ${round(v.pm25)} µg/m³${worst}; ${note}. Shows this hour on the map`;
  return (
    `<button type="button" class="now-card" data-lead="0" aria-pressed="${selected}" aria-label="${spoken}">` +
    `<span class="now-main"><b>AQI ${round(v.aqi)}</b>${pill(v.level, palette)}</span>` +
    `<span class="now-sub">PM2.5 ${round(v.pm25)} µg/m³${worst}</span>` +
    `<span class="now-note">${note}</span>` +
    `</button>`
  );
}


function cellColour(c: OutlookCell, palette: Palette): string | undefined {
  if (c.aqi !== undefined) return rgbCss(colourFor("aqi", c.aqi, palette));
  if (c.pm25 !== undefined) return rgbCss(colourFor("pm25", c.pm25, palette));
  return undefined;
}

function cellLabel(c: OutlookCell): string {
  const when = `${dayOf(c.t)} ${clockOf(c.t)} (+${c.lead} h)`;
  if (c.aqi !== undefined) return `${when}: AQI ${c.aqi}, ${categoryName(c.level)}; PM2.5 ${round(c.pm25)} µg/m³`;
  if (c.pm25 !== undefined) return `${when}: PM2.5 ${c.pm25} µg/m³ (CAMS forecast, no AQI)`;
  return `${when}: no forecast`;
}

/** The worst forecast hour, as a line that moves the bar there. */
function peakHtml(worst: OutlookCell | undefined, palette: Palette): string {
  if (!worst || (worst.aqi === undefined && worst.pm25 === undefined)) return "";
  const value = worst.aqi !== undefined ? `<b>AQI ${worst.aqi}</b>${pill(worst.level, palette)}` : `<b>PM2.5 ${worst.pm25} µg/m³</b>`;
  const spoken = `Highest: ${worst.aqi !== undefined ? `AQI ${worst.aqi}, ${categoryName(worst.level)}` : `PM2.5 ${worst.pm25} µg/m³`}, at ${clockOf(worst.t)} (+${worst.lead} h). Shows this hour on the map`;
  return `<button type="button" class="next-peak" data-go="${worst.lead}" aria-label="${spoken}">Highest: ${value} at ${clockOf(worst.t)} (+${worst.lead} h)</button>`;
}

/** The Next 24 hours strip: one button per forecast hour, the clock hour under every third, and the worst hour. */
export function stripHtml(cells: OutlookCell[], selected: number, palette: Palette, worst?: OutlookCell): string {
  if (cells.length === 0) return "";
  const n = cells.length;
  const buttons = cells
    .map((c) => {
      const colour = cellColour(c, palette);
      const label = cellLabel(c);
      const look = colour ? ` style="--c:${colour}"` : ' class="empty"';
      return `<button type="button" data-lead="${c.lead}"${look} aria-pressed="${c.lead === selected}" aria-label="${label}" title="${label}"></button>`;
    })
    .join("");
  const ticks = cells.map((c) => `<span>${c.lead % 3 === 0 ? clockOf(c.t).slice(0, 2) : ""}</span>`).join("");
  return (
    `<div class="next-strip" role="group" aria-label="Forecast hours" style="--n:${n}">${buttons}</div>` +
    `<div class="next-ticks" aria-hidden="true" style="--n:${n}">${ticks}</div>` +
    peakHtml(worst, palette)
  );
}

export interface ValuesColumn {
  title: string;
  detail: string;
  values: PollutantValues;
}

/** What the pollutant table shows: its columns, and which of them the map shows. */
export interface ValuesView {
  columns: ValuesColumn[];
  shown: number;
}

/** The six pollutants for the position of the live bar: the city medians of now and, on a forecast hour, of it. */
export function valuesView(f: LiveFacts): ValuesView {
  const now = {
    title: startWord(f.state),
    detail: isMeasured(f.now) ? `${readingClock(f.now)} · measured` : `${clockOf(f.now.t)} · CAMS model`,
    values: cityPollutants(f.now),
  };
  if (f.frame.lead === 0) return { columns: [now], shown: 0 };
  const title = f.frame.pm25Source === "model" ? "Forecast" : "CAMS forecast";
  const detail = `${clockOf(f.frame.record.t)} · +${f.frame.lead} h`;
  return { columns: [now, { title, detail, values: cityPollutants(f.frame.record) }], shown: 1 };
}

/** The table: a row per pollutant, a column per hour or forecast; the column the map shows is marked. */
export function valuesTableHtml(view: ValuesView): string {
  const { columns, shown } = view;
  const mark = (i: number): string => (i === shown ? ' class="shown"' : "");
  const head = columns.map((c, i) => `<th scope="col"${mark(i)}>${c.title}<small>${c.detail}</small></th>`).join("");
  const rows = POLLUTANTS.map(
    ([key, name]) => `<tr><th scope="row">${name}</th>${columns.map((c, i) => `<td${mark(i)}>${round(c.values[key])}</td>`).join("")}</tr>`,
  ).join("");
  return (
    '<table class="values"><caption class="sr-only">Six pollutants in µg/m³, median of the stations</caption>' +
    `<thead><tr><td class="unit">µg/m³</td>${head}</tr></thead><tbody>${rows}</tbody></table>`
  );
}
