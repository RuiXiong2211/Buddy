import { useEffect, useRef } from "react";
import type { MicDeviceInfo } from "../../audio/capture";
import { useTheme } from "../../hooks/useTheme";
import type { ThemeMode } from "../../utils/theme";
import { Select } from "../Select";

const THEME_OPTIONS = [
  { value: "auto", label: "Match the Mac" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

interface LiveSettingsProps {
  mics: MicDeviceInfo[];
  selectedMic: string;
  onMicChange: (deviceId: string) => void;
  headphones: boolean;
  headphonesLocked: boolean;
  onHeadphonesChange: (value: boolean) => void;
  startedAt: string;
  connection: string;
  onClose: () => void;
}

export function LiveSettings({
  mics,
  selectedMic,
  onMicChange,
  headphones,
  headphonesLocked,
  onHeadphonesChange,
  startedAt,
  connection,
  onClose,
}: LiveSettingsProps) {
  const [theme, changeTheme] = useTheme();
  const closeRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    closeRef.current?.focus();
  }, []);

  return (
    <aside
      className="live-settings"
      id="live-settings"
      role="dialog"
      aria-label="Session settings"
      onKeyDown={(event) => {
        if (event.key === "Escape" && !event.defaultPrevented) onClose();
      }}
    >
      <div className="row">
        <h2 className="grow">Settings</h2>
        <button className="btn" type="button" ref={closeRef} onClick={onClose}>
          Close
        </button>
      </div>
      <div className="stack gap-6">
        <span className="dim small">Microphone</span>
        <Select
          label="Microphone"
          value={selectedMic}
          options={mics.map((device) => ({ value: device.deviceId, label: device.label }))}
          onChange={onMicChange}
        />
      </div>
      <div className="stack gap-6">
        <label className="switch">
          <input
            type="checkbox"
            checked={headphones}
            disabled={headphonesLocked}
            onChange={(event) => onHeadphonesChange(event.target.checked)}
          />
          {headphonesLocked ? "Headphones mode (applies on reconnect)" : "Headphones mode"}
        </label>
        <p className="faint small">
          Off: the agent filters its own voice, so interrupting takes about 200 ms of speech. On:
          interrupts in about 100 ms. Use it only with headphones.
        </p>
      </div>
      <div className="stack gap-6">
        <span className="dim small">Theme</span>
        <Select
          label="Theme"
          value={theme}
          options={THEME_OPTIONS}
          onChange={(next) => changeTheme(next as ThemeMode)}
        />
      </div>
      <dl className="kv">
        <dt>Started</dt>
        <dd>{startedAt}</dd>
        <dt>Connection</dt>
        <dd>{connection}</dd>
        <dt>Echo guard</dt>
        <dd>{headphones ? "Headphones, 100 ms" : "Speakers, 200 ms"}</dd>
      </dl>
    </aside>
  );
}
