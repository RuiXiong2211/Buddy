export type ThemeMode = "auto" | "light" | "dark";

const THEMES: ThemeMode[] = ["auto", "light", "dark"];
const STORAGE_KEY = "va-theme";

export function loadTheme(): ThemeMode {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === "auto" || raw === "light" || raw === "dark") return raw;
  } catch {
    return "auto";
  }
  return "auto";
}

export function applyTheme(theme: ThemeMode): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {
    root.setAttribute("data-theme", theme);
  } else {
    root.removeAttribute("data-theme");
  }
}

export function saveTheme(theme: ThemeMode): void {
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    return;
  }
}

export function nextTheme(current: ThemeMode): ThemeMode {
  return THEMES[(THEMES.indexOf(current) + 1) % THEMES.length];
}
