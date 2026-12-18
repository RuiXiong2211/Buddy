import { createContext, useContext } from "react";
import { HttpApi } from "./http-api";
import { createMockApi } from "./mock-api";
import type { VoiceAgentApi } from "./types";

export * from "./types";
export * from "./personas";
export * from "./topic-repeat";
export * from "./mock-data";
export { createMockApi } from "./mock-api";
export { HttpApi, formatSessionTimestamp } from "./http-api";
export { parseSseStream } from "./sse";

export const MOCK_API_STORAGE_KEY = "va.api";

export function isMockApiEnabled(): boolean {
  try {
    return typeof localStorage !== "undefined" && localStorage.getItem(MOCK_API_STORAGE_KEY) === "mock";
  } catch {
    return false;
  }
}

export function createDefaultApi(): VoiceAgentApi {
  return isMockApiEnabled() ? createMockApi() : new HttpApi();
}

export const defaultApi: VoiceAgentApi = new HttpApi();

export const ApiContext = createContext<VoiceAgentApi>(defaultApi);

export function useApi(): VoiceAgentApi {
  return useContext(ApiContext);
}
