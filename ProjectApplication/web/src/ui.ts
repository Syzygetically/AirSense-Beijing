/** Panel chrome: theme switch (persisted per browser), panel collapse and the logo fallback. */

const THEME_KEY = "airsense-theme";

/** The element with this id; throws when the page lacks it. */
export function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing element #${id}`);
  return node as T;
}

function readTheme(): "light" | "dark" | null {
  try {
    const value = localStorage.getItem(THEME_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

export function applyTheme(theme: "light" | "dark" | null): void {
  const root = document.documentElement;
  if (theme) root.setAttribute("data-theme", theme);
  else root.removeAttribute("data-theme");
  try {
    if (theme) localStorage.setItem(THEME_KEY, theme);
    else localStorage.removeItem(THEME_KEY);
  } catch {
   
  }
}

export function currentTheme(): "light" | "dark" {
  const forced = document.documentElement.getAttribute("data-theme");
  if (forced === "light" || forced === "dark") return forced;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function installChrome(): void {
  applyTheme(readTheme());
  document.getElementById("theme")?.addEventListener("click", () => {
    applyTheme(currentTheme() === "dark" ? "light" : "dark");
  });
  const panel = document.getElementById("panel");
  const toggle = document.getElementById("panel-toggle");
  if (panel && toggle) {
    toggle.addEventListener("click", () => {
      const collapsed = panel.classList.toggle("collapsed");
      toggle.setAttribute("aria-expanded", String(!collapsed));
      toggle.setAttribute("aria-label", collapsed ? "Expand panel" : "Collapse panel");
    });
  }

  const logo = document.getElementById("logo") as HTMLImageElement | null;
  if (logo) {
    logo.addEventListener("error", () => (logo.hidden = true));
    if (logo.complete && logo.naturalWidth === 0) logo.hidden = true;
  }
}
