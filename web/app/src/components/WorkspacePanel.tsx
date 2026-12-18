import {
  type CSSProperties,
  Suspense,
  forwardRef,
  lazy,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import { useApi } from "../api";
import { ServerWorkspaceStore, type WorkspaceStore } from "../store/workspace-store";
import { HeightHandle, usePersistedNumber } from "./resize";
import type { TldrawCanvasHandle } from "./TldrawCanvas";

const LazyTldrawCanvas = lazy(() => import("./TldrawCanvas"));

const HEIGHT_MIN = 240;
const HEIGHT_MAX = 1400;
const HEIGHT_DEFAULT = 560;

const HEADING_CHIPS = [
  "API and entities",
  "Functional",
  "Non-functional",
  "High level design",
  "Deep dives",
];

const DEFAULT_NOTES = [
  "API AND ENTITIES",
  "- ",
  "",
  "FUNCTIONAL REQUIREMENTS",
  "- ",
  "",
  "NON-FUNCTIONAL REQUIREMENTS",
  "- ",
  "",
  "HIGH LEVEL DESIGN",
  "- ",
  "",
  "DEEP DIVES",
  "- ",
].join("\n");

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
    const [height, setHeight] = usePersistedNumber(
      "va.workspace.height",
      HEIGHT_DEFAULT,
      HEIGHT_MIN,
      HEIGHT_MAX,
    );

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

    function handleInsertHeading(heading: string) {
      const pre =
        notes && !/\n\n$/.test(notes) ? (/\n$/.test(notes) ? "\n" : "\n\n") : "";
      const next = `${notes}${pre}${heading.toUpperCase()}\n- `;
      setNotes(next);
      scheduleSave(next, latestDiagramRef.current);
      const ta = textareaRef.current;
      if (ta) {
        ta.focus();
      }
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
      <section
        className="card ws"
        aria-label="Notes and diagram"
        style={{ "--ws-height": `${height}px` } as CSSProperties}
      >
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
          <div className="chips" aria-label="Insert a heading">
            {HEADING_CHIPS.map((heading) => (
              <button
                key={heading}
                type="button"
                onClick={() => handleInsertHeading(heading)}
              >
                {heading}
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
        <HeightHandle
          value={height}
          min={HEIGHT_MIN}
          max={HEIGHT_MAX}
          defaultValue={HEIGHT_DEFAULT}
          onChange={setHeight}
        />
      </section>
    );
  },
);
