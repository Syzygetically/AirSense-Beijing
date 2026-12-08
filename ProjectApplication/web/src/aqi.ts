/** HJ 633-2026 hourly PM2.5 sub-index and its category colours. */

export const PM25_BREAKPOINTS = [0, 35, 60, 115, 150, 250, 350, 500];
export const IAQI_LEVELS = [0, 50, 100, 150, 200, 300, 400, 500];

export interface Category {
  level: number;
  max: number;
  zh: string;
  en: string;
  colour: string;
}

export const CATEGORIES: Category[] = [
  { level: 1, max: 50, zh: "优", en: "Excellent", colour: "#00E400" },
  { level: 2, max: 100, zh: "良", en: "Good", colour: "#FFFF00" },
  { level: 3, max: 150, zh: "轻度污染", en: "Lightly polluted", colour: "#FF7E00" },
  { level: 4, max: 200, zh: "中度污染", en: "Moderately polluted", colour: "#FF0000" },
  { level: 5, max: 300, zh: "重度污染", en: "Heavily polluted", colour: "#99004C" },
  { level: 6, max: 500, zh: "严重污染", en: "Severely polluted", colour: "#7E0023" },
];

/** Piecewise-linear IAQI for a 1-h PM2.5 concentration (daily breakpoints, rounded up). */
export function iaqiPm25(conc: number): number {
  if (!Number.isFinite(conc) || conc < 0) return NaN;
  if (conc >= 500) return 500;
  let i = 0;
  while (i < PM25_BREAKPOINTS.length - 2 && conc > PM25_BREAKPOINTS[i + 1]!) i++;
  const lo = PM25_BREAKPOINTS[i]!;
  const hi = PM25_BREAKPOINTS[i + 1]!;
  const ilo = IAQI_LEVELS[i]!;
  const ihi = IAQI_LEVELS[i + 1]!;
  return Math.max(0, Math.ceil(((ihi - ilo) / (hi - lo)) * (conc - lo) + ilo - 1e-9));
}

export function categoryForAqi(aqi: number): Category | undefined {
  if (!Number.isFinite(aqi)) return undefined;
  return CATEGORIES.find((c) => aqi <= c.max) ?? CATEGORIES[CATEGORIES.length - 1];
}

export type Rgb = [number, number, number];

function hexToRgb(hex: string): Rgb {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** RGB interpolated between colour stops; the end colours outside. */
export function rampColour(stops: [number, Rgb][], x: number): Rgb {
  if (x <= stops[0]![0]) return stops[0]![1];
  for (let i = 1; i < stops.length; i++) {
    const [x1, c1] = stops[i]!;
    if (x <= x1) {
      const [x0, c0] = stops[i - 1]!;
      const t = (x - x0) / (x1 - x0);
      return [
        Math.round(c0[0] + t * (c1[0] - c0[0])),
        Math.round(c0[1] + t * (c1[1] - c0[1])),
        Math.round(c0[2] + t * (c1[2] - c0[2])),
      ];
    }
  }
  return stops[stops.length - 1]![1];
}

/** Colour stops on the category thresholds (IAQI). */
const OFFICIAL_STOPS: [number, Rgb][] = [
  [0, hexToRgb(CATEGORIES[0]!.colour)],
  ...CATEGORIES.map((c): [number, Rgb] => [c.max, hexToRgb(c.colour)]),
];

export function colourForIaqi(iaqi: number): Rgb {
  if (!Number.isFinite(iaqi)) return [0, 0, 0];
  return rampColour(OFFICIAL_STOPS, iaqi);
}
