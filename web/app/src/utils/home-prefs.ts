import type { ToastmastersPreset } from "../api";
import type { SessionMode } from "../protocol/messages";

const STORAGE_KEY = "va.home.prefs";

export interface HomePrefs {
  mode: SessionMode;
  preset: ToastmastersPreset;
  headphones: boolean;
  timingChimes: boolean;
  deviceId?: string;
}

function readRaw(): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

export function loadHomePrefs(): HomePrefs {
  const raw = readRaw();
  return {
    mode: raw.mode === "toastmasters" ? "toastmasters" : "system_design",
    preset: raw.preset === "tm_topics" ? "tm_topics" : "tm_standard",
    headphones: raw.headphones === true,
    timingChimes: raw.timingChimes === true,
    ...(typeof raw.deviceId === "string" && raw.deviceId ? { deviceId: raw.deviceId } : {}),
  };
}

export function saveHomePrefs(prefs: HomePrefs): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    return;
  }
}

export function savedAudioSetup(): Pick<HomePrefs, "headphones" | "deviceId"> {
  const { headphones, deviceId } = loadHomePrefs();
  return deviceId ? { headphones, deviceId } : { headphones };
}
