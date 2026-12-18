import { getAssetUrlsByImport } from "@tldraw/assets/imports.vite";
import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
} from "react";
import {
  Tldraw,
  getSnapshot,
  loadSnapshot,
  type Editor,
  type TLEditorSnapshot,
} from "tldraw";
import "tldraw/tldraw.css";
import { exportEditorToPngBase64 } from "./diagram-export";

const LOCAL_ASSET_URLS = getAssetUrlsByImport();

export interface TldrawCanvasHandle {
  getSnapshot: () => TLEditorSnapshot | null;
  exportPng: () => Promise<string | null>;
}

export interface TldrawCanvasProps {
  initialSnapshot?: unknown | null;
  readOnly?: boolean;
  onChange?: (snapshot: TLEditorSnapshot) => void;
}

export const TldrawCanvas = forwardRef<TldrawCanvasHandle, TldrawCanvasProps>(
  function TldrawCanvas({ initialSnapshot, readOnly = false, onChange }, ref) {
    const editorRef = useRef<Editor | null>(null);
    const cleanupRef = useRef<(() => void) | null>(null);
    const onChangeRef = useRef(onChange);
    onChangeRef.current = onChange;

    useImperativeHandle(ref, () => ({
      getSnapshot() {
        const editor = editorRef.current;
        if (!editor) return null;
        return getSnapshot(editor.store);
      },
      async exportPng() {
        const editor = editorRef.current;
        if (!editor) return null;
        try {
          return await exportEditorToPngBase64(editor);
        } catch {
          return null;
        }
      },
    }));

    useEffect(() => {
      return () => {
        cleanupRef.current?.();
        cleanupRef.current = null;
        editorRef.current = null;
      };
    }, []);

    function handleMount(editor: Editor) {
      cleanupRef.current?.();
      editorRef.current = editor;
      if (initialSnapshot && typeof initialSnapshot === "object") {
        try {
          loadSnapshot(editor.store, initialSnapshot as Partial<TLEditorSnapshot>);
        } catch {
          undefined;
        }
      }
      if (readOnly) {
        editor.updateInstanceState({ isReadonly: true });
        editor.zoomToFit({ animation: { duration: 0 } });
        return;
      }
      cleanupRef.current = editor.store.listen(
        () => {
          onChangeRef.current?.(getSnapshot(editor.store));
        },
        { source: "user", scope: "document" },
      );
    }

    return (
      <div className={readOnly ? "whiteboard-shell readonly" : "whiteboard-shell"}>
        <Tldraw
          assetUrls={LOCAL_ASSET_URLS}
          locale="en"
          hideUi={readOnly}
          onMount={handleMount}
        />
      </div>
    );
  },
);

export default TldrawCanvas;
