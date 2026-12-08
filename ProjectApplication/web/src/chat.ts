

import { readSse } from "./sse";
import type { ChatDone, ChatTurn, HealthInfo } from "./types";
import { el } from "./ui";

const MAX_HISTORY = 10;
/** The backend rejects history turns above 2,000 characters; long answers are resent shortened. */
const MAX_TURN_CHARS = 2000;

function bubble(role: "user" | "assistant", text = ""): HTMLDivElement {
  const log = el<HTMLDivElement>("chat-log");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  div.appendChild(body);
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function renderDone(container: HTMLDivElement, done: ChatDone): void {
  const foot = document.createElement("div");
  foot.className = "foot";
  const sources = done.data_used.map((d) => `${d.source} (${d.time})`);
  if (sources.length > 0) {
    const ul = document.createElement("ul");
    ul.className = "data-used";
    for (const s of sources) {
      const li = document.createElement("li");
      li.textContent = s;
      ul.appendChild(li);
    }
    foot.appendChild(ul);
  }
  const meta = document.createElement("span");
  meta.className = "meta";
  const cost = done.cost_usd === null ? "" : ` · $${done.cost_usd.toFixed(4)}`;
  const tools = done.tool_calls.map((t) => t.name).join(", ");
  meta.textContent = `${done.backend === "mock" ? "mock backend" : done.model}${cost} · ${done.latency_s.toFixed(1)} s${tools ? ` · tools: ${tools}` : ""}${done.refused ? " · declined" : ""}${done.truncated ? " · truncated" : ""}`;
  foot.appendChild(meta);
  container.appendChild(foot);
}

export async function probeBackend(apiBase: string): Promise<HealthInfo | null> {
  try {
    const res = await fetch(`${apiBase}/health`);
    if (!res.ok) return null;
    return (await res.json()) as HealthInfo;
  } catch {
    return null;
  }
}

/** What a /health answer (null: no answer) means for the chat: whether questions can be sent, and the line under the form. */
export function chatHealth(health: HealthInfo | null, apiBase: string): { available: boolean; status: string } {
  if (!health) {
    return { available: false, status: `Chat needs the AirSense backend (${apiBase || "same origin"}/health unreachable). Run "airsense serve".` };
  }
  if (!health.chat_available) {
    return { available: false, status: "Backend reachable, chat disabled: set ANTHROPIC_API_KEY on the server." };
  }
  return {
    available: true,
    status: health.chat_backend === "mock" ? "Mock backend (tool output only, no model)." : `Answers by ${health.claude_model} with tools over live data.`,
  };
}

export function installChat(apiBase: string): void {
  const form = el<HTMLFormElement>("chat-form");
  const input = el<HTMLTextAreaElement>("chat-input");
  const send = el<HTMLButtonElement>("chat-send");
  const status = el<HTMLParagraphElement>("chat-status");
  const history: ChatTurn[] = [];
  let busy = false;
  /** null until /health answers; false while the backend or the chat is down, and Send then stays off */
  let available: boolean | null = null;
  /** numbers the /health checks: only the latest one is applied, so a slow answer cannot undo a newer one */
  let checks = 0;


  const setStatus = (text: string): void => {
    if (status.textContent !== text) status.textContent = text;
  };

  /** Asks /health and applies the answer; false when a newer check started meanwhile and this answer was dropped. */
  const checkHealth = async (): Promise<boolean> => {
    const mine = ++checks;
    const state = chatHealth(await probeBackend(apiBase), apiBase);
    if (mine !== checks) return false;
    available = state.available;
    setStatus(state.status);
    send.disabled = busy || !available;
    return true;
  };
  void checkHealth();

  const ask = async (question: string): Promise<void> => {
    busy = true;
    send.disabled = true;
    bubble("user", question);
    const reply = bubble("assistant");
    const body = reply.querySelector<HTMLDivElement>(".body");
    if (!body) return;
    const tools = document.createElement("div");
    tools.className = "tools";
    reply.insertBefore(tools, body);
    let text = "";
    let failed = false;
    try {
      const res = await fetch(`${apiBase}/chat/stream`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          question,
          // whole characters  and no empty turns
          history: history
            .filter((turn) => turn.content.trim() !== "")
            .slice(-MAX_HISTORY)
            .map((turn) => ({ ...turn, content: Array.from(turn.content).slice(0, MAX_TURN_CHARS).join("") })),
        }),
      });
      if (!res.ok) {
        
        const payload = (await res.json().catch(() => ({ detail: res.statusText }))) as { detail?: unknown };
        const detail = Array.isArray(payload.detail)
          ? payload.detail.map((item) => (item as { msg?: string }).msg ?? "invalid request").join("; ")
          : typeof payload.detail === "string"
            ? payload.detail
            : `HTTP ${res.status}`;
        throw new Error(detail);
      }
      await readSse(res, (ev) => {
        if (ev.event === "text") {
          text += (JSON.parse(ev.data) as { text: string }).text;
          body.textContent = text;
        } else if (ev.event === "tool") {
          const call = JSON.parse(ev.data) as { name: string; input: Record<string, unknown> };
          const chip = document.createElement("span");
          chip.className = "chip";
          chip.textContent = `⚙ ${call.name}${Object.keys(call.input).length ? ` ${JSON.stringify(call.input)}` : ""}`;
          tools.appendChild(chip);
        } else if (ev.event === "done") {
          const done = JSON.parse(ev.data) as ChatDone;
          body.textContent = done.answer || text;
          renderDone(reply, done);
          history.push({ role: "user", content: question }, { role: "assistant", content: done.answer || text });
        } else if (ev.event === "error") {
          const err = JSON.parse(ev.data) as { detail?: string } | string;
          body.textContent = `Error: ${typeof err === "string" ? err : (err.detail ?? "unknown")}`;
          reply.classList.add("error");
          failed = true;
        }
      });
    } catch (err) {
      body.textContent = `Error: ${(err as Error).message}`;
      reply.classList.add("error");
      failed = true;
    } finally {
      busy = false;
      send.disabled = available === false;
      el<HTMLDivElement>("chat-log").scrollTop = el<HTMLDivElement>("chat-log").scrollHeight;
    }
    
    if (failed || available !== true) await checkHealth();
  };

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const question = input.value.trim();
    if (!question || busy) return;
    if (available === false) {
     
      setStatus("Checking the AirSense backend again…");
      void checkHealth().then((applied) => {
        if (applied && available && input.value.trim() === question) form.requestSubmit();
      });
      return;
    }
    input.value = "";
    void ask(question);
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  for (const button of document.querySelectorAll<HTMLButtonElement>("#chat-examples button")) {
    button.addEventListener("click", () => {
      input.value = button.textContent ?? "";
      form.requestSubmit();
    });
  }
}
