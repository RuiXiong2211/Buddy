import {
  Suspense,
  forwardRef,
  lazy,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import { useApi } from "../api";
import { ServerWorkspaceStore, type WorkspaceStore } from "../store/workspace-store";
import type { TldrawCanvasHandle } from "./TldrawCanvas";

const LazyTldrawCanvas = lazy(() => import("./TldrawCanvas"));

const NOTE_SECTIONS = [
  { label: "Functional", heading: "FUNCTIONAL REQUIREMENTS" },
  { label: "Non-functional", heading: "NON-FUNCTIONAL REQUIREMENTS" },
  { label: "API and entities", heading: "API AND ENTITIES" },
  { label: "High level design", heading: "HIGH LEVEL DESIGN" },
  { label: "Deep dives", heading: "DEEP DIVES" },
];

const DEFAULT_NOTES = NOTE_SECTIONS.map(({ heading }) => `${heading}\n- `).join("\n\n");

function sectionEnd(notes: string, heading: string): number | null {
  const lines = notes.split("\n");
  const start = lines.findIndex((line) => line.trim().toUpperCase() === heading);
  if (start === -1) return null;
  const next = lines.findIndex(
    (line, idx) =>
      idx > start && NOTE_SECTIONS.some((item) => item.heading === line.trim().toUpperCase()),
  );
  const section = lines.slice(0, next === -1 ? lines.length : next).join("\n");
  return section.replace(/\n+$/, "").length;
}

export interface WorkspacePanelHandle {
  getSnapshot: () => unknown | null;
  getNotes: () => string;
  exportDiagramPng: () => Promise<string | null>;
  flushSave: (diagramPng?: string | null) => Promise<boolean>;
}

export interface WorkspacePanelProps {
  sessionId: string | null;
  store?: WorkspaceStore;
  initialNotes?: string;
}

export const WorkspacePanel = forwardRef<WorkspacePanelHandle, WorkspacePanelProps>(
  function WorkspacePanel({ sessionId, store, initialNotes = DEFAULT_NOTES }, ref) {
    const api = useApi();
    const effectiveStore = useMemo(
      () => store ?? new ServerWorkspaceStore(api),
      [store, api],
    );

    const [tab, setTab] = useState<"notes" | "diagram">("notes");
    const [diagramMounted, setDiagramMounted] = useState(false);
    const [notes, setNotes] = useState<string>(initialNotes);
    const [diagram, setDiagram] = useState<unknown | null>(null);
    const [saveStatus, setSaveStatus] = useState<"Saved" | "Saving…" | "Not saved">("Saved");
    const canvasRef = useRef<TldrawCanvasHandle | null>(null);
    const textareaRef = useRef<HTMLTextAreaElement | null>(null);
    const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const dirtyRef = useRef(false);
    const latestNotesRef = useRef(notes);
    const latestDiagramRef = useRef<unknown | null>(diagram);
    const latestSessionIdRef = useRef(sessionId);
    latestNotesRef.current = notes;
    latestDiagramRef.current = diagram;
    latestSessionIdRef.current = sessionId;

    async function performSave(
      targetSessionId: string,
      nextNotes: string,
      nextDiagram: unknown | null,
      diagramPng?: string | null,
    ): Promise<boolean> {
      setSaveStatus("Saving…");
      try {
        await effectiveStore.save(targetSessionId, {
          notes: nextNotes,
          diagram: nextDiagram,
          diagramPng,
          updatedAt: Date.now(),
        });
        dirtyRef.current = false;
        setSaveStatus("Saved");
        return true;
      } catch {
        setSaveStatus("Not saved");
        return false;
      }
    }

    function scheduleSave(nextNotes: string, nextDiagram: unknown | null) {
      dirtyRef.current = true;
      const targetId = latestSessionIdRef.current;
      if (!targetId) return;
      setSaveStatus("Saving…");
      if (saveTimerRef.current !== null) {
        clearTimeout(saveTimerRef.current);
      }
      saveTimerRef.current = setTimeout(() => {
        saveTimerRef.current = null;
        void performSave(targetId, nextNotes, nextDiagram);
      }, 600);
    }

    useImperativeHandle(ref, () => ({
      getSnapshot() {
        return canvasRef.current?.getSnapshot() ?? latestDiagramRef.current;
      },
      getNotes() {
        return latestNotesRef.current;
      },
      async exportDiagramPng() {
        if (!canvasRef.current) return null;
        return canvasRef.current.exportPng();
      },
      async flushSave(diagramPng?: string | null) {
        if (saveTimerRef.current !== null) {
          clearTimeout(saveTimerRef.current);
          saveTimerRef.current = null;
        }
        const targetId = latestSessionIdRef.current;
        if (!targetId) return false;
        const snapshot = canvasRef.current?.getSnapshot() ?? latestDiagramRef.current;
        latestDiagramRef.current = snapshot;
        return performSave(targetId, latestNotesRef.current, snapshot, diagramPng);
      },
    }));

    useEffect(() => {
      if (!sessionId) return;
      let cancelled = false;
      if (dirtyRef.current) {
        void performSave(sessionId, latestNotesRef.current, latestDiagramRef.current);
      } else {
        void effectiveStore
          .load(sessionId)
          .then((loaded) => {
            if (cancelled || !loaded || dirtyRef.current) return;
            setNotes(loaded.notes);
            setDiagram(loaded.diagram);
          })
          .catch(() => undefined);
      }
      return () => {
        cancelled = true;
        if (saveTimerRef.current !== null) {
          clearTimeout(saveTimerRef.current);
          saveTimerRef.current = null;
        }
      };
    }, [sessionId, effectiveStore]);

    function handleNotesChange(value: string) {
      setNotes(value);
      scheduleSave(value, latestDiagramRef.current);
    }

    function goToSection(heading: string) {
      const end = sectionEnd(notes, heading);
      if (end !== null) {
        placeCaret(end);
        return;
      }
      const kept = notes.replace(/\n+$/, "");
      const next = `${kept}${kept ? "\n\n" : ""}${heading}\n- `;
      flushSync(() => setNotes(next));
      scheduleSave(next, latestDiagramRef.current);
      placeCaret(next.length);
    }

    function placeCaret(position: number) {
      const editor = textareaRef.current;
      if (!editor) return;
      editor.setSelectionRange(position, position);
      editor.blur();
      editor.focus();
    }

    function handleDiagramChange(snapshot: unknown) {
      setDiagram(snapshot);
      scheduleSave(latestNotesRef.current, snapshot);
    }

    function selectDiagramTab() {
      setDiagramMounted(true);
      setTab("diagram");
    }

    return (
      <section className="card ws" aria-label="Notes and diagram">
        <div className="row">
          <div className="seg" role="group" aria-label="Workspace">
            <button
              type="button"
              aria-pressed={tab === "notes"}
              onClick={() => setTab("notes")}
            >
              Notes
            </button>
            <button
              type="button"
              aria-pressed={tab === "diagram"}
              onClick={selectDiagramTab}
            >
              Diagram
            </button>
          </div>
          <span className="faint grow" style={{ textAlign: "right", fontSize: "0.8125rem" }}>
            {saveStatus}
          </span>
        </div>

        <div
          className="stack"
          style={{ gap: 10, display: tab === "notes" ? undefined : "none" }}
        >
          <div className="chips" role="group" aria-label="Go to a section">
            {NOTE_SECTIONS.map(({ label, heading }) => (
              <button key={heading} type="button" onClick={() => goToSection(heading)}>
                {label}
              </button>
            ))}
          </div>
          <textarea
            ref={textareaRef}
            className="notes-editor"
            aria-label="Notes"
            spellCheck={false}
            value={notes}
            onChange={(event) => handleNotesChange(event.target.value)}
          />
          <p className="faint" style={{ fontSize: "0.8125rem" }}>
            Plain text. Saved with the session as you type, and shown in the review.
          </p>
        </div>

        {diagramMounted && (
          <div
            className="stack"
            style={{ gap: 10, display: tab === "diagram" ? undefined : "none" }}
          >
            <Suspense
              fallback={
                <div className="whiteboard-shell" style={{ display: "grid", placeItems: "center" }}>
                  <span className="dim">Loading whiteboard…</span>
                </div>
              }
            >
              <LazyTldrawCanvas
                ref={canvasRef}
                initialSnapshot={diagram}
                onChange={handleDiagramChange}
              />
            </Suspense>
            <p className="faint" style={{ fontSize: "0.8125rem" }}>
              Saved with the session on this computer. Diagram PNG is exported when you end the
              session.
            </p>
          </div>
        )}
      </section>
    );
  },
);
