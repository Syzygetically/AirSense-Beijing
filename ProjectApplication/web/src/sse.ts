/** Minimal server-sent-events parser for a fetch() body. */

export interface SseEvent {
  event: string;
  data: string;
}

/** Split a buffer on blank lines into complete events; the unfinished tail is returned as `rest`. */
export function parseSseChunk(buffer: string): { events: SseEvent[]; rest: string } {
  const normalised = buffer.replace(/\r\n/g, "\n");
  const parts = normalised.split("\n\n");
  const rest = parts.pop() ?? "";
  const events: SseEvent[] = [];
  for (const block of parts) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (data.length > 0) events.push({ event, data: data.join("\n") });
  }
  return { events, rest };
}

/** Read a streaming response and call `onEvent` for every complete event. */
export async function readSse(
  response: Response,
  onEvent: (event: SseEvent) => void,
): Promise<void> {
  if (!response.body) throw new Error("response has no body");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSseChunk(buffer);
    buffer = parsed.rest;
    for (const ev of parsed.events) onEvent(ev);
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    const parsed = parseSseChunk(buffer + "\n\n");
    for (const ev of parsed.events) onEvent(ev);
  }
}
