export type PersonaId = "neutral" | "strict" | "encouraging";

export interface PersonaOption {
  id: PersonaId;
  label: string;
  description: string;
}

export const DEFAULT_PERSONA_ID: PersonaId = "neutral";
export const PERSONA_STORAGE_KEY = "va.persona";

export const PERSONAS: readonly PersonaOption[] = [
  {
    id: "neutral",
    label: "Neutral",
    description: "Even, matter-of-fact interviewer with clear follow-up questions.",
  },
  {
    id: "strict",
    label: "Strict",
    description: "Terse and demanding; presses for numbers, specifics, and trade-offs.",
  },
  {
    id: "encouraging",
    label: "Encouraging",
    description: "Warm and supportive; builds on your points and frames gaps constructively.",
  },
] as const;

export function isPersonaId(value: unknown): value is PersonaId {
  return value === "neutral" || value === "strict" || value === "encouraging";
}

export function personaLabel(id: string | null | undefined): string | null {
  if (!id) return null;
  const found = PERSONAS.find((item) => item.id === id);
  if (found) return found.label;
  return id.charAt(0).toUpperCase() + id.slice(1);
}

export function loadStoredPersona(): PersonaId {
  try {
    const raw = window.localStorage.getItem(PERSONA_STORAGE_KEY);
    if (isPersonaId(raw)) return raw;
  } catch {
    undefined;
  }
  return DEFAULT_PERSONA_ID;
}

export function saveStoredPersona(id: PersonaId): void {
  try {
    window.localStorage.setItem(PERSONA_STORAGE_KEY, id);
  } catch {
    undefined;
  }
}
