/** Colour scales for the field and the station markers: HJ 633 category stops for PM2.5/AQI, a smooth
 * multi-hue ramp as an alternative, and meteorological ramps for temperature and wind speed. */

import { CATEGORIES, colourForIaqi, iaqiPm25, rampColour, type Rgb } from "./aqi";
import type { Variable } from "./types";

export type Palette = "hj633" | "smooth";

interface Ramp {
  stops: [number, Rgb][];
  unit: string;
  ticks: number[];
  title: string;
}

const SMOOTH_IAQI: Ramp = {
  stops: [
    [0, [38, 84, 200]],
    [50, [52, 170, 230]],
    [100, [90, 205, 120]],
    [150, [232, 218, 60]],
    [200, [248, 140, 36]],
    [300, [222, 44, 44]],
    [400, [206, 36, 118]],
    [500, [176, 52, 168]],
  ],
  unit: "µg/m³",
  ticks: [0, 35, 60, 115, 150, 250, 500],
  title: "PM2.5",
};

export const TEMPERATURE: Ramp = {
  stops: [
    [-25, [70, 20, 130]],
    [-15, [50, 60, 190]],
    [-5, [60, 140, 220]],
    [0, [90, 190, 220]],
    [5, [100, 205, 150]],
    [12, [160, 215, 80]],
    [20, [240, 220, 60]],
    [28, [245, 140, 40]],
    [34, [220, 50, 40]],
    [40, [150, 10, 60]],
  ],
  unit: "°C",
  ticks: [-20, -10, 0, 10, 20, 30, 40],
  title: "Temperature",
};

/** Wind speed at the station anemometer (m/s). */
export const WIND_SPEED: Ramp = {
  stops: [
    [0, [36, 50, 110]],
    [1.5, [50, 110, 190]],
    [3, [70, 180, 200]],
    [5, [120, 210, 120]],
    [7, [230, 220, 70]],
    [10, [245, 140, 40]],
    [14, [210, 40, 60]],
  ],
  unit: "m/s",
  ticks: [0, 2, 4, 6, 8, 10, 14],
  title: "Wind speed",
};

export function isPollution(variable: Variable): boolean {
  return variable === "pm25" || variable === "est_a" || variable === "est_b" || variable === "aqi";
}

/** Colour of one value of a variable. Pollution values go through the PM2.5 sub-index so the
 * category boundaries stay where the standard puts them; AQI values are used as they are. */
export function colourFor(variable: Variable, value: number, palette: Palette): Rgb {
  if (!Number.isFinite(value)) return [0, 0, 0];
  if (variable === "temp") return rampColour(TEMPERATURE.stops, value);
  if (variable === "wind") return rampColour(WIND_SPEED.stops, value);
  const iaqi = variable === "aqi" ? value : iaqiPm25(value);
  return palette === "hj633" ? colourForIaqi(iaqi) : rampColour(SMOOTH_IAQI.stops, iaqi);
}

export function rgbCss(rgb: Rgb): string {
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

export interface LegendSpec {
  title: string;
  unit: string;
  note: string;
  gradient: string;
  ticks: string[];
  categories: boolean;
}

/** Everything the legend needs: a CSS gradient along the variable's scale and the tick labels. */
export function legendSpec(variable: Variable, palette: Palette): LegendSpec {
  if (variable === "temp" || variable === "wind") {
    const ramp = variable === "temp" ? TEMPERATURE : WIND_SPEED;
    const lo = ramp.ticks[0]!;
    const hi = ramp.ticks[ramp.ticks.length - 1]!;
    const gradient = ramp.stops
      .filter(([x]) => x >= lo && x <= hi)
      .map(([x, c]) => `${rgbCss(c)} ${((x - lo) / (hi - lo)) * 100}%`)
      .join(", ");
    return {
      title: ramp.title,
      unit: ramp.unit,
      note: variable === "temp" ? "station thermometer (history) or GFS 2 m forecast (live)" : "station anemometer (history) or GFS 10 m forecast (live)",
      gradient: `linear-gradient(90deg, ${gradient})`,
      ticks: ramp.ticks.map((t) => `${t}`),
      categories: false,
    };
  }
  const iaqiStops = [0, 50, 100, 150, 200, 300, 500];
  const gradient = iaqiStops.map((s) => `${rgbCss(colourFor("aqi", s, palette))} ${(s / 500) * 100}%`).join(", ");
  const ticks = variable === "aqi" ? iaqiStops.map(String) : ["0", "35", "60", "115", "150", "250", "500"];
  return {
    title: variable === "aqi" ? "AQI" : "PM2.5",
    unit: variable === "aqi" ? "" : "µg/m³",
    note: palette === "hj633" ? "official HJ 633-2026 category colours" : "smooth ramp on the HJ 633-2026 category limits",
    gradient: `linear-gradient(90deg, ${gradient})`,
    ticks,
    categories: true,
  };
}

/** IAQI at the middle of each category, used to colour the category chips with the active palette. */
const CATEGORY_MIDPOINTS = [25, 75, 125, 175, 250, 400];

export function categoryColour(level: number, palette: Palette): string {
  const cat = CATEGORIES[level - 1];
  if (!cat) return "#bbbbbb";
  return palette === "hj633" ? cat.colour : rgbCss(colourFor("aqi", CATEGORY_MIDPOINTS[level - 1]!, palette));
}

export function legendHtml(variable: Variable, palette: Palette): string {
  const spec = legendSpec(variable, palette);
  const cats = spec.categories
    ? `<div class="cats">${CATEGORIES.map((c) => `<span style="--c:${categoryColour(c.level, palette)}">${c.en}</span>`).join("")}</div>`
    : "";
  return `
    <div><b>${spec.title}${spec.unit ? ` ${spec.unit}` : ""}</b> · ${spec.note}</div>
    <div class="bar" style="background: ${spec.gradient}"></div>
    <div class="ticks">${spec.ticks.map((t) => `<span>${t}</span>`).join("")}</div>${cats}`;
}
