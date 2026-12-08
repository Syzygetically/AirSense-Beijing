/** Mirrors airsense/app/schemas.py . Concentrations in ug/m3, wind in m/s, temperature in degC.
 * Day files leave a missing value out; the live record of /now sends it as null. */

export interface StationHour {
  pm25?: number | null;
  pm10?: number | null;
  so2?: number | null;
  no2?: number | null;
  co?: number | null;
  o3?: number | null;
  aqi?: number | null;
  cat?: number | null;
  primary?: string | null;
  /** model layers (schema 1.2): PM2.5 forecast for this hour from the values Meta.model_leads hours earlier */
  est_a?: number | null;
  est_b?: number | null;
  /** test-year day files (schema 1.3): the six pollutants forecast for this hour from est_a's and est_b's lead times */
  fc_a?: PollutantSet | null;
  fc_b?: PollutantSet | null;
  u?: number | null;
  v?: number | null;
  wspm?: number | null;
  calm?: boolean | null;
  temp?: number | null;
  imputed?: boolean;
  /** forecast hours of live mode only: the CAMS PM2.5 forecast for the same hour, shown next to the forecast */
  pm25_cams?: number | null;
  /** live record with station measurements: when this station's reading was taken, null when it has no recent one */
  measured_at?: string | null;
}

export interface PollutantSet {
  pm25?: number;
  pm10?: number;
  so2?: number;
  no2?: number;
  co?: number;
  o3?: number;
}

export interface HourRecord {
  t: string;
  stations: Record<string, StationHour>;
}

export interface DayFile {
  schema_version: string;
  date: string;
  tz: string;
  target: string;
  standard: string;
  hours: HourRecord[];
}

export interface StationInfo {
  station: string;
  name_zh: string;
  lat: number;
  lon: number;
  source: string;
  verified: boolean;
}

export interface Meta {
  schema_version: string;
  generated_at: string;
  period_start: string;
  period_end: string;
  standard: string;
  target: string;
  model_runs: Record<string, string>;
  model_metrics: Record<string, Record<string, number>>;
  
  model_leads: Record<ModelLayer, number>;
  /** date before which the forecast layers are in-sample  */
  in_sample_before?: string | null;
  attributions: string[];
  notes: string[];
  /** test year: pollutant key  lead time in hours   the errors on the measured values */
  scores?: Record<string, Record<string, LeadScore>>;
}

export interface LeadScore {
  mae: number;
  persistence_mae: number;
  n: number;
}

/** Backend: /health, the /chat/stream "done" payload, chat history. */
export interface HealthInfo {
  status: string;
  version: string;
  model_run: string | null;
  chat_backend: string;
  chat_available: boolean;
  claude_model: string;
  snapshot_now: string | null;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatDone {
  answer: string;
  data_used: { source: string; time: string }[];
  tool_calls: { name: string; input: Record<string, unknown> }[];
  usage: Record<string, number>;
  cost_usd: number | null;
  model: string;
  served_by: string | null;
  calls: number;
  latency_s: number;
  stop_reason: string | null;
  refused: boolean;
  truncated: boolean;
  backend: string;
}

/** Where the live values come from. */
export interface LiveProvenance {
  air_quality: { source: string; resolution: string };
  weather: { source: string };
  now: string;
  /** when the backend fetched the snapshot (UTC); /now and /forecast of one snapshot carry the same value */
  fetched_at?: string;
  timezone?: string;
  /** set when the backend could not refresh and serves its last snapshot */
  stale?: boolean;
  /** set when the backend serves a frozen capture (the demo server) */
  fixture?: string;
  /** set when the current values are the stations' measurements (WAQI) instead of the CAMS field; `stations` counts
   * the stations with a recent reading */
  measurements?: { source: string; conversion?: string; url?: string; stations?: number };
}

/** The `model` block of /now and /forecast: which forecast model answered and its test errors by lead time. */
export interface LiveModel {
  available: boolean;
  version?: string;
  leads_h?: Record<string, number>;
  max_lead_h?: number;
  test_mae_pm25_ugm3?: Record<string, number | null>;
  /** test MAE of carrying the starting value forward (persistence), same keys */
  test_persistence_mae_pm25_ugm3?: Record<string, number | null>;
}

/** A /now record: one hour in the day-file shape plus provenance. */
export interface NowRecord extends HourRecord {
  provenance: LiveProvenance;
  model_run: string | null;
  model?: LiveModel;
}

/** The stacked models' forecast for one station and hour: the six pollutants and the AQI computed from them. */
export interface ForecastValues {
  pm25?: number | null;
  pm10?: number | null;
  so2?: number | null;
  no2?: number | null;
  co?: number | null;
  o3?: number | null;
  aqi?: number | null;
  cat?: number | null;
  cat_zh?: string | null;
  cat_en?: string | null;
  primary?: string | null;
}

/** One station in a /forecast hour: forecast wind and temperature, the forecast (null when it gave none)
 * and the CAMS PM2.5 forecast for the same hour. */
export interface ForecastStation {
  u?: number | null;
  v?: number | null;
  wspm?: number | null;
  wd_deg?: number | null;
  calm?: boolean | null;
  temp?: number | null;
  blh?: number | null;
  forecast?: ForecastValues | null;
  pm25_cams?: number | null;
}

export interface ForecastHour {
  t: string;
  lead_h: number;
  stations: Record<string, ForecastStation>;
}

/** GET /forecast: the hours after `now` as forecast now (airsense/app/today.py, forecast_records). */
export interface ForecastResponse {
  schema_version: string;
  now: string;
  hours: ForecastHour[];
  uncertainty?: { test_mae_pm25_ugm3_by_lead_h?: Record<string, number | null> | null; note?: string };
  provenance: LiveProvenance;
  model_run: string | null;
  model?: LiveModel;
}

/** Values that can drive the colour field and the station markers. */
export type Variable = "pm25" | "est_a" | "est_b" | "aqi" | "temp" | "wind";

/** The two model layers and their lead times in hours, from meta.json:
 * each forecasts the displayed hour from that many hours earlier. */
export type ModelLayer = "est_a" | "est_b";
export const MODEL_LEADS: Record<ModelLayer, number> = { est_a: 3, est_b: 24 };
