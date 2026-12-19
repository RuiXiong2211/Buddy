import { useRef, useState } from "react";
import { useApi } from "../api";
import { errorMessage } from "../utils/errors";

export interface ImportSessionButtonProps {
  onImported?: (result: { id: string; created: boolean }) => void;
}

export function ImportSessionButton({ onImported }: ImportSessionButtonProps) {
  const api = useApi();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [pendingCopyJson, setPendingCopyJson] = useState<string | null>(null);
  const [message, setMessage] = useState<{ tone: "ok" | "bad"; text: string } | null>(null);

  if (!api.importSession) {
    return null;
  }

  async function handleFileChange(file: File | undefined) {
    if (!file || !api.importSession) return;
    setBusy(true);
    setMessage(null);
    setPendingCopyJson(null);
    let rawText: string | null = null;
    try {
      rawText = await file.text();
      const result = await api.importSession(rawText);
      if (result.created) {
        setMessage({
          tone: "ok",
          text: `Imported session ${result.id}.`,
        });
        onImported?.(result);
      } else {
        setPendingCopyJson(rawText);
        setMessage({
          tone: "ok",
          text: `Session ${result.id} already exists (no changes).`,
        });
      }
    } catch (err) {
      const msg = errorMessage(err, "Could not import session.");
      if (rawText !== null && /already exists/i.test(msg)) {
        setPendingCopyJson(rawText);
      }
      setMessage({
        tone: "bad",
        text: msg,
      });
    } finally {
      setBusy(false);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  async function handleImportAsCopy() {
    if (!pendingCopyJson || !api.importSession) return;
    setBusy(true);
    setMessage(null);
    try {
      const result = await api.importSession(pendingCopyJson, { asCopy: true });
      setPendingCopyJson(null);
      setMessage({
        tone: "ok",
        text: `Imported copy as ${result.id}.`,
      });
      onImported?.(result);
    } catch (err) {
      setMessage({
        tone: "bad",
        text: errorMessage(err, "Could not import copy."),
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
      <input
        ref={inputRef}
        type="file"
        accept=".json,application/json"
        aria-label="Import session JSON"
        hidden
        onChange={(event) => void handleFileChange(event.target.files?.[0])}
      />
      <button
        className="btn"
        type="button"
        disabled={busy}
        onClick={() => inputRef.current?.click()}
      >
        {busy ? "Importing…" : "Import session"}
      </button>
      {pendingCopyJson !== null && (
        <button
          className="btn primary"
          type="button"
          disabled={busy}
          onClick={() => void handleImportAsCopy()}
        >
          Import as copy
        </button>
      )}
      {message && (
        <span
          role={message.tone === "bad" ? "alert" : "status"}
          className={`pill ${message.tone} plain`}
        >
          {message.text}
        </span>
      )}
    </div>
  );
}
