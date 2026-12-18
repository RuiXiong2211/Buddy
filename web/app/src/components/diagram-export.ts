export const MAX_DIAGRAM_PNG_LONG_SIDE = 1568;
const DIAGRAM_EXPORT_PADDING = 32;
const PNG_DATA_URL_PREFIX = "data:image/png;base64,";

export interface ExportableEditor {
  getCurrentPageShapeIds(): Iterable<unknown>;
  getCurrentPageBounds(): { width: number; height: number } | undefined;
  toImageDataUrl(
    shapes: unknown[],
    opts?: {
      format?: "png" | "jpeg" | "webp" | "svg";
      background?: boolean;
      darkMode?: boolean;
      padding?: "auto" | number;
      pixelRatio?: number;
      scale?: number;
    },
  ): Promise<{ url: string; width: number; height: number }>;
}

export async function exportEditorToPngBase64(
  editor: ExportableEditor,
  maxLongSide = MAX_DIAGRAM_PNG_LONG_SIDE,
): Promise<string | null> {
  const shapeIds = Array.from(editor.getCurrentPageShapeIds());
  if (shapeIds.length === 0) return null;

  const bounds = editor.getCurrentPageBounds();
  let scale = 1;
  if (bounds) {
    const estimatedLongSide = Math.max(bounds.width, bounds.height) + DIAGRAM_EXPORT_PADDING * 2;
    if (estimatedLongSide > maxLongSide) {
      scale = maxLongSide / estimatedLongSide;
    }
  }

  const opts = {
    format: "png" as const,
    background: true,
    darkMode: false,
    padding: DIAGRAM_EXPORT_PADDING,
    pixelRatio: 1,
    scale,
  };
  let result = await editor.toImageDataUrl(shapeIds, opts);
  const actualLongSide = Math.max(result.width, result.height);
  if (actualLongSide > maxLongSide && actualLongSide > 0) {
    result = await editor.toImageDataUrl(shapeIds, {
      ...opts,
      scale: scale * (maxLongSide / actualLongSide),
    });
  }

  if (!result.url.startsWith(PNG_DATA_URL_PREFIX)) return null;
  return result.url.slice(PNG_DATA_URL_PREFIX.length);
}
