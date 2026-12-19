import { copyText } from "../utils/format";

const LOW_POWER_COMMAND = "sudo pmset -c lowpowermode 0";

export function LowPowerBanner({ onToast }: { onToast: (message: string) => void }) {
  return (
    <div className="banner bad" role="alert">
      <div className="grow">
        <b>Low Power Mode is on.</b> Replies will be too slow for a conversation. Turn it off while
        plugged in: <code>{LOW_POWER_COMMAND}</code>
      </div>
      <button
        className="btn"
        type="button"
        onClick={() => {
          void copyText(LOW_POWER_COMMAND).then((ok) =>
            onToast(ok ? "Copied" : "Select the text and copy it"),
          );
        }}
      >
        Copy command
      </button>
    </div>
  );
}
