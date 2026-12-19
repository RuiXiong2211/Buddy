import type { SystemHealth } from "../../api";
import type { MicPermissionState } from "../../audio/capture";
import type { MicCheck } from "../../hooks/useMicCheck";
import type { ModelsContextValue } from "../../hooks/useModelsStatus";
import { Select } from "../Select";

const IDLE_UNLOAD_OPTIONS = [
  { value: "0", label: "Never" },
  { value: "300", label: "5 min" },
  { value: "900", label: "15 min" },
  { value: "1800", label: "30 min" },
  { value: "3600", label: "60 min" },
];

const MIC_PILLS: Record<MicPermissionState, { cls: string; label: string }> = {
  granted: { cls: "pill ok plain", label: "Allowed" },
  denied: { cls: "pill bad plain", label: "Blocked" },
  prompt: { cls: "pill plain", label: "Not checked" },
  unavailable: { cls: "pill plain", label: "Not checked" },
};

const METER_BARS = 14;

function meterBars(level: number) {
  return Array.from({ length: METER_BARS }, (_, idx) => {
    const weight = 1 - Math.abs(idx - METER_BARS / 2) / 10;
    const heightPct = level > 0 ? Math.max(20, Math.round(18 + level * 75 * weight)) : 20;
    return { heightPct, on: heightPct > 40 };
  });
}

interface ReadinessDetailsProps {
  health: SystemHealth;
  modelsReady: boolean;
  models: ModelsContextValue;
  mic: MicCheck;
  headphones: boolean;
  onHeadphonesChange: (value: boolean) => void;
}

export function ReadinessDetails({
  health,
  modelsReady,
  models,
  mic,
  headphones,
  onHeadphonesChange,
}: ReadinessDetailsProps) {
  return (
    <section className="card home-ready-details" id="readiness-details" aria-label="Before you start">
      <div className="home-ready-cols">
        <div className="stack gap-10">
          <h2>Before you start</h2>
          <SystemChecks health={health} modelsReady={modelsReady} />
          <ModelsControls models={models} />
        </div>
        <MicPanel mic={mic} headphones={headphones} onHeadphonesChange={onHeadphonesChange} />
      </div>
    </section>
  );
}

function SystemChecks({ health, modelsReady }: { health: SystemHealth; modelsReady: boolean }) {
  const checks: Array<[boolean, string, string]> = [
    [
      !health.lowPowerMode,
      "Power",
      health.lowPowerMode ? "Low Power Mode on" : "AC power, Low Power Mode off",
    ],
    [health.databaseRunning, "Local server", health.databaseRunning ? "Running" : "Not reachable"],
    [modelsReady, "Speech models", health.modelsLoaded],
    [true, "Memory", health.memoryFree],
    [true, "Disk", health.diskFree],
  ];
  return (
    <ul className="checks">
      {checks.map(([ok, label, value]) => (
        <li key={label} className={ok ? "" : "bad"}>
          <span className="ic" aria-hidden="true">
            {ok ? "✓" : "!"}
          </span>
          <span>{label}</span>
          <span className="val">{value}</span>
        </li>
      ))}
    </ul>
  );
}

function ModelsControls({ models }: { models: ModelsContextValue }) {
  const status = models.status;
  if (!status) return null;
  return (
    <>
      <label className="idle-setting-row">
        <span>Unload after idle</span>
        <Select
          label="Unload after idle"
          value={String(status.idle_unload_s)}
          disabled={models.busy}
          options={IDLE_UNLOAD_OPTIONS}
          onChange={(next) => void models.updateIdleUnload(Number(next))}
        />
      </label>
      {status.state === "loaded" && (
        <button
          className="btn align-start"
          type="button"
          disabled={models.busy || Boolean(status.busy_reason)}
          onClick={() => void models.unloadModels()}
        >
          Unload models now
        </button>
      )}
    </>
  );
}

interface MicPanelProps {
  mic: MicCheck;
  headphones: boolean;
  onHeadphonesChange: (value: boolean) => void;
}

function MicPanel({ mic, headphones, onHeadphonesChange }: MicPanelProps) {
  const pill = MIC_PILLS[mic.permission];
  return (
    <div className="stack gap-10">
      <div className="row">
        <h3>Microphone</h3>
        <span className={`${pill.cls} push-right`}>{pill.label}</span>
      </div>
      <Select
        label="Microphone"
        value={mic.selectedMic}
        options={mic.mics.map((device) => ({ value: device.deviceId, label: device.label }))}
        onChange={mic.setSelectedMic}
      />
      <div className="row">
        <div className="meter grow" aria-hidden="true">
          {meterBars(mic.level).map((bar, index) => (
            <i key={index} className={bar.on ? "on" : ""} style={{ height: `${bar.heightPct}%` }} />
          ))}
        </div>
        <button className="btn" type="button" onClick={() => void mic.toggleCheck()}>
          {mic.checking ? "Stop check" : "Check mic"}
        </button>
      </div>
      <span className="dim small">{mic.message}</span>
      <label className="switch">
        <input
          type="checkbox"
          checked={headphones}
          onChange={(event) => onHeadphonesChange(event.target.checked)}
        />
        I&apos;m wearing headphones
      </label>
    </div>
  );
}
