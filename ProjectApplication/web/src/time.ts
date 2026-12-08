/** Date/hour state, playback and day-file loading for the explorer. */

import { DATA_BASE, DayCache, shiftDate } from "./data";
import type { HourRecord } from "./types";

export interface Frame {
  date: string;
  hour: number;
  record: HourRecord | undefined;
  /** every hour of the day file, empty without one */
  hours: HourRecord[];
}

export class TimeController {
  date: string;
  hour: number;
  speed = 6; // hours per second
  playing = false;
  private timer: number | undefined;
  private readonly cache: DayCache;

  /** The day files are read from `base`; `command` writes them. */
  constructor(
    readonly periodStart: string,
    readonly periodEnd: string,
    date: string,
    hour: number,
    private readonly onFrame: (frame: Frame) => void,
    private readonly onStatus: (text: string) => void,
    base = DATA_BASE,
    private readonly command = "airsense export",
  ) {
    this.date = date;
    this.hour = hour;
    this.cache = new DayCache(base);
  }

  async goTo(date: string, hour: number): Promise<void> {
    this.date = date;
    this.hour = hour;
    const day = await this.cache.get(date);
    this.cache.prefetch(shiftDate(date, 1));
    this.cache.prefetch(shiftDate(date, -1));
    if (date !== this.date || hour !== this.hour) return; // superseded while loading
    if (!day) {
      this.onStatus(`No data file for ${date}. Run \`${this.command}\` for this period.`);
      this.onFrame({ date, hour, record: undefined, hours: [] });
      return;
    }
    const record = day.hours.find((h) => Number(h.t.slice(11, 13)) === hour) ?? day.hours[hour];
    this.onStatus("");
    this.onFrame({ date, hour, record, hours: day.hours });
  }

  step(hours: number): void {
    let h = this.hour + hours;
    let d = this.date;
    while (h > 23) {
      h -= 24;
      d = shiftDate(d, 1);
    }
    while (h < 0) {
      h += 24;
      d = shiftDate(d, -1);
    }
    if (d > this.periodEnd || d < this.periodStart) {
      this.pause();
      this.onStatus("End of the dataset period.");
      return;
    }
    void this.goTo(d, h);
  }

  play(): void {
    if (this.playing) return;
    this.playing = true;
    const interval = 1000 / this.speed;
    this.timer = window.setInterval(() => this.step(1), interval);
  }

  pause(): void {
    this.playing = false;
    if (this.timer !== undefined) window.clearInterval(this.timer);
    this.timer = undefined;
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  setSpeed(speed: number): void {
    this.speed = speed;
    if (this.playing) {
      this.pause();
      this.play();
    }
  }
}
