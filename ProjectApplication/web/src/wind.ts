/** Wind arrows point DOWNWIND. u east, v north in m/s. */

export const CALM_THRESHOLD_MS = 0.5;

/** Bearing (degrees clockwise from north) in which the air moves. */
export function downwindBearing(u: number, v: number): number {
  return (Math.atan2(u, v) * (180 / Math.PI) + 360) % 360;
}

export function speedFromUv(u: number, v: number): number {
  return Math.sqrt(u * u + v * v);
}

export interface ArrowProps {
  station: string;
  bearing: number;
  speed: number;
  calm: boolean;
}

export function arrowProps(station: string, u?: number | null, v?: number | null): ArrowProps | undefined {
  if (typeof u !== "number" || typeof v !== "number" || !Number.isFinite(u) || !Number.isFinite(v)) return undefined;
  const speed = speedFromUv(u, v);
  return { station, bearing: downwindBearing(u, v), speed, calm: speed < CALM_THRESHOLD_MS };
}
